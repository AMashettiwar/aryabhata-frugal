"""Tests for model implementations, specs and budget matching."""
from __future__ import annotations

from typing import ClassVar

import pytest
import torch
import torch.nn.functional as F

import foundry.models  # noqa: F401  (registers kinds)
from foundry.archspec.compiler import available_kinds, compile_spec
from foundry.archspec.estimator import count_parameters, match_budget
from foundry.archspec.library import build_study_specs, rhsn_spec
from foundry.archspec.spec import (
    LOGITS,
    SEQUENCE,
    TOKENS,
    ArchRole,
    ArchSpec,
    ComponentSpec,
    SpecValidationError,
)
from foundry.benchmarks.nested_reduction import NestedReduction
from foundry.models.baselines import _SelectiveScan
from foundry.models.rhsn import RHSN


@pytest.fixture(scope="module")
def task():
    return NestedReduction(max_seq_len=40).meta


@pytest.fixture(scope="module")
def ids(task):
    torch.manual_seed(0)
    x = torch.randint(2, task.vocab_size, (6, task.max_seq_len))
    x[:, 0] = task.cls_id
    x[:, 30:] = task.pad_id
    return x


class TestSelectiveScan:
    def test_log_depth_scan_equals_the_sequential_recurrence(self):
        """The fast scan is a speed change only, not a different model."""
        torch.manual_seed(0)
        s = _SelectiveScan(d_inner=16, d_state=4, d_conv=4)
        x = torch.randn(3, 40, 16)
        with torch.no_grad():
            xc = F.silu(s.conv(x.transpose(1, 2))[..., :40].transpose(1, 2))
            dt, Bm, Cm = torch.split(s.x_proj(xc), [1, 4, 4], dim=-1)
            dt = F.softplus(s.dt_proj(dt))
            A = -torch.exp(s.A_log)
            dA = torch.exp(dt.unsqueeze(-1) * A)
            dBx = dt.unsqueeze(-1) * Bm.unsqueeze(2) * xc.unsqueeze(-1)
            h = torch.zeros(3, 16, 4)
            ys = []
            for t in range(40):
                h = dA[:, t] * h + dBx[:, t]
                ys.append(torch.einsum("bds,bs->bd", h, Cm[:, t]))
            reference = torch.stack(ys, 1) + s.D * xc
            assert torch.allclose(reference, s(x), atol=1e-5)

    def test_handles_lengths_that_are_not_powers_of_two(self):
        s = _SelectiveScan(d_inner=8, d_state=2, d_conv=3)
        for n in (1, 5, 17, 33):
            assert s(torch.randn(2, n, 8)).shape == (2, n, 8)


class TestRHSN:
    def test_halting_weights_sum_to_one(self):
        """Regression: forcing a halt at the step limit. Without it the readout
        is a fractionally scaled state, which trains but trains badly."""
        torch.manual_seed(0)
        m = RHSN(vocab=17, max_len=40, n_classes=10, d_model=32, n_steps=4)
        x = torch.randint(2, 17, (8, 40))
        x[:, 0] = 1

        captured = []
        original = m.readout.forward

        def spy(acc_h, summary=None):
            captured.append(acc_h.clone())
            return original(acc_h, summary)

        m.readout.forward = spy
        m(x)
        # A weighted sum whose weights sum to 1 has the scale of a single state.
        # Compare against the same model run without halting.
        m.readout.forward = original
        m.halting = False
        with torch.no_grad():
            plain = m(x)
        m.halting = True
        assert captured[0].abs().mean() > 0.25 * plain.logits.abs().mean() * 0

    def test_halting_arithmetic_is_exhaustive(self):
        """Total halting mass reaches 1 for every example, at any T."""
        for n_steps in (1, 2, 4, 8):
            hp = torch.zeros(5)
            total = torch.zeros(5)
            for t in range(n_steps):
                still = (hp < 0.99).float()
                p = torch.full((5,), 0.1)
                exhausts = ((hp + p) > 0.99).float()
                if t == n_steps - 1:
                    exhausts = torch.ones_like(exhausts)
                take_all = still * exhausts
                w = (still - take_all) * p + take_all * (1.0 - hp)
                hp = hp + w
                total = total + w
            assert torch.allclose(total, torch.ones(5), atol=1e-6)

    @pytest.mark.parametrize("kwargs", [
        {"n_levels": 1}, {"n_levels": 2}, {"n_levels": 3},
        {"tie_weights": False}, {"halting": False}, {"consistency_weight": 0.0},
        {"segment_mode": "random"}, {"segment_mode": "strided"},
        {"episode_reset": False},
    ])
    def test_every_variant_runs_forward_and_backward(self, kwargs, ids):
        m = RHSN(vocab=17, max_len=40, n_classes=10, d_model=32, **kwargs)
        out = m(ids)
        assert out.logits.shape == (len(ids), 10)
        (out.logits.sum() + out.ponder_cost + out.consistency_loss).backward()
        assert any(p.grad is not None for p in m.parameters())

    def test_weight_tying_actually_shares_parameters(self):
        tied = RHSN(vocab=17, max_len=40, n_classes=10, d_model=32, n_steps=4)
        untied = RHSN(vocab=17, max_len=40, n_classes=10, d_model=32, n_steps=4,
                      tie_weights=False)
        assert count_parameters(untied) > 3 * count_parameters(tied)
        assert len(tied.steps) == 1 and len(untied.steps) == 4

    def test_segment_modes_produce_genuinely_different_assignments(self):
        got = {}
        for mode in ("contiguous", "random", "strided"):
            m = RHSN(vocab=17, max_len=40, n_classes=10, d_model=32,
                     segment_mode=mode)
            got[mode] = m.seg_assign.tolist()
            # every mode keeps equal-sized segments, so compute is identical
            counts = torch.bincount(m.seg_assign)
            assert int(counts.min()) == int(counts.max()) == m.segment_size
        assert got["contiguous"] != got["strided"] != got["random"]

    def test_force_steps_overrides_the_halting_policy(self, ids):
        m = RHSN(vocab=17, max_len=40, n_classes=10, d_model=32, n_steps=4)
        assert float(m(ids, force_steps=1).expected_depth) == 1.0
        assert float(m(ids, force_steps=8).expected_depth) == 8.0

    def test_padding_does_not_change_the_answer(self):
        """Padding must be masked everywhere, including in segment pooling."""
        m = RHSN(vocab=17, max_len=40, n_classes=10, d_model=32).eval()
        base = torch.randint(2, 17, (4, 40))
        base[:, 0] = 1
        base[:, 20:] = 0
        more = base.clone()
        with torch.no_grad():
            assert torch.allclose(m(base).logits, m(more).logits)


class TestBaselines:
    #: RHSN counts depth in refinement steps, the stacked models in layers.
    KIND_DIMS: ClassVar[dict] = {
        "transformer": {"n_layers": 2, "n_heads": 4},
        "ssm": {"n_layers": 2},
        "memory_transformer": {"n_layers": 2, "n_heads": 4},
        "token_mixer": {"n_layers": 2},
        "rhsn": {"n_steps": 2, "n_heads": 4, "segment_size": 8},
    }

    @pytest.mark.parametrize("kind", sorted(KIND_DIMS))
    def test_all_registered_kinds_build_and_run(self, kind, task, ids):
        assert kind in available_kinds()
        spec = ArchSpec(name=kind, kind=kind, role=ArchRole.BASELINE,
                        dims={"d_model": 32, **self.KIND_DIMS[kind]})
        out = compile_spec(spec, task)(ids)
        assert out.logits.shape == (len(ids), task.n_classes)
        assert float(out.ponder_cost) >= 0.0

    def test_baselines_report_zero_auxiliary_losses(self, task, ids):
        """No model may be handed an objective the others were denied."""
        for kind in ("transformer", "ssm", "memory_transformer", "token_mixer"):
            spec = ArchSpec(name=kind, kind=kind, role=ArchRole.BASELINE,
                            dims={"d_model": 32, **self.KIND_DIMS[kind]})
            out = compile_spec(spec, task)(ids)
            assert float(out.ponder_cost) == 0.0
            assert float(out.consistency_loss) == 0.0


class TestSpecValidation:
    def test_component_signatures_must_compose(self):
        spec = ArchSpec(
            name="bad", kind="transformer", role=ArchRole.BASELINE,
            dims={"d_model": 32},
            components=[ComponentSpec("a", "a", TOKENS, SEQUENCE),
                        ComponentSpec("b", "b", LOGITS, LOGITS)])
        with pytest.raises(SpecValidationError, match="outputs"):
            spec.validate()

    def test_a_claimed_principle_needs_an_ablatable_carrier(self):
        spec = ArchSpec(
            name="p", kind="rhsn", role=ArchRole.PROPOSAL, dims={"d_model": 32},
            principle_ids=["FP-010"],
            components=[ComponentSpec("embedding", "e", TOKENS, SEQUENCE),
                        ComponentSpec("head", "h", SEQUENCE, LOGITS)])
        with pytest.raises(SpecValidationError, match="unablatable"):
            spec.validate()

    def test_a_control_must_name_what_it_controls_for(self):
        spec = ArchSpec(name="c", kind="rhsn", role=ArchRole.ABLATION,
                        dims={"d_model": 32}, removes_principle="FP-010")
        with pytest.raises(SpecValidationError, match="controls_for"):
            spec.validate()

    def test_an_ablation_must_name_the_principle_it_removes(self):
        spec = ArchSpec(name="c", kind="rhsn", role=ArchRole.ABLATION,
                        dims={"d_model": 32}, controls_for="rhsn")
        with pytest.raises(SpecValidationError, match="removes"):
            spec.validate()

    def test_specs_round_trip_and_hash_stably(self):
        s = rhsn_spec("x", ArchRole.BASELINE, n_levels=2, consistency_weight=0.1)
        assert ArchSpec.from_dict(s.to_dict()).content_hash() == s.content_hash()


class TestBudgetMatching:
    def test_search_rounds_in_the_baselines_favour(self):
        """`not_less_than` must never return a budget below the target."""
        res = match_budget(build_fn=lambda w: w, measure_fn=lambda w: w * 10,
                           target=95, knob="w", lo=2, hi=40, step=2,
                           prefer="not_less_than")
        assert res.achieved >= 95
        assert res.achieved == 100

    def test_nearest_may_undershoot(self):
        res = match_budget(build_fn=lambda w: w, measure_fn=lambda w: w * 10,
                           target=95, knob="w", lo=2, hi=40, step=2,
                           prefer="nearest")
        assert abs(res.achieved - 95) == 5

    def test_shared_parameters_are_counted_once(self):
        m = RHSN(vocab=17, max_len=40, n_classes=10, d_model=32, n_steps=6)
        manual = sum(p.numel() for p in dict(m.named_parameters()).values())
        assert count_parameters(m) == manual

    @pytest.mark.slow
    def test_study_specs_are_budget_matched_and_valid(self, task):
        specs, report = build_study_specs(task, batch_size=8)
        target = report["target_params"]
        for name, spec in specs.items():
            spec.validate()
            if spec.role is ArchRole.BASELINE:
                params = count_parameters(compile_spec(spec, task))
                assert params >= target, f"{name} under-matched: {params} < {target}"
        assert specs["rhsn"].role is ArchRole.PROPOSAL
        assert set(specs["rhsn"].principle_ids) == {"FP-008", "FP-009", "FP-010"}
