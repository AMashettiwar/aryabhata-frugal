"""Tests for the seq2seq framework, the SCAN adapter and pilot isolation."""
from __future__ import annotations

import pytest
import torch

from foundry.benchmarks.external import ScanLengthSplit
from foundry.benchmarks.scan import ScanSeq2Seq
from foundry.benchmarks.seq2seq import (
    BOS_ID,
    EOS_ID,
    PAD_ID,
    Vocabulary,
    build_split,
    score_sequences,
)
from foundry.models.baselines import Transformer
from foundry.models.decoder import EncoderDecoder, sequence_loss

SCAN_AVAILABLE = ScanLengthSplit().available()
scan_only = pytest.mark.skipif(not SCAN_AVAILABLE, reason="SCAN not reachable")


@pytest.fixture(scope="module")
def vocab():
    return Vocabulary(["walk", "run", "twice"], ["WALK", "RUN"])


@pytest.fixture(scope="module")
def tiny_model(vocab):
    torch.manual_seed(0)
    enc = Transformer(vocab=len(vocab), max_len=6, n_classes=len(vocab),
                      d_model=32, n_heads=4, n_layers=2)
    return EncoderDecoder(enc, len(vocab), 32, max_tgt_len=8, n_heads=4,
                          decoder_layers=2)


class TestVocabularyAndBatching:
    def test_special_tokens_are_reserved(self, vocab):
        assert vocab.itos[:3] == ["<pad>", "<bos>", "<eos>"]
        assert PAD_ID == 0 and BOS_ID == 1 and EOS_ID == 2

    def test_source_and_target_id_sets_are_tracked(self, vocab):
        assert not (vocab.source_ids & vocab.target_ids)

    def test_variable_length_batching_pads_and_shifts(self, vocab):
        pairs = [(["walk"], ["WALK"]), (["walk", "twice"], ["WALK", "WALK"])]
        sp = build_split("t", pairs, vocab, max_src=4, max_tgt=5)
        assert sp.src.shape == (2, 4) and sp.tgt_in.shape == (2, 5)
        # shorter example is padded, longer is not truncated
        assert sp.src[0, 1] == PAD_ID and sp.src_len.tolist() == [1, 2]
        # tgt_in is BOS-prefixed, tgt_out is EOS-terminated, shifted by one
        assert sp.tgt_in[0, 0] == BOS_ID
        assert sp.tgt_out[0, 0] == sp.tgt_in[0, 1]
        assert sp.tgt_out[0, 1] == EOS_ID
        assert sp.tgt_len.tolist() == [1, 2]

    def test_masks_exclude_padding(self, vocab):
        sp = build_split("t", [(["walk"], ["WALK"])], vocab, 4, 5)
        assert sp.src_mask.tolist() == [[True, False, False, False]]
        assert sp.tgt_mask.sum() == 2          # WALK + EOS

    def test_overlong_example_is_an_error_not_a_truncation(self, vocab):
        with pytest.raises(ValueError, match="exceeds max_src"):
            build_split("t", [(["walk", "run", "twice"], ["WALK"])], vocab, 2, 5)
        with pytest.raises(ValueError, match="exceeds max_tgt"):
            build_split("t", [(["walk"], ["WALK", "RUN", "WALK"])], vocab, 4, 3)


class TestTeacherForcingAndDecoding:
    def test_teacher_forced_pass_is_one_call_over_all_positions(self, tiny_model, vocab):
        sp = build_split("t", [(["walk"], ["WALK", "RUN"])], vocab, 6, 8)
        logits = tiny_model(sp.src, sp.tgt_in)
        assert logits.shape == (1, 8, len(vocab))

    def test_decoder_is_causal(self, tiny_model, vocab):
        """A change at position t must not alter outputs before t."""
        sp = build_split("t", [(["walk"], ["WALK", "RUN"])], vocab, 6, 8)
        tiny_model.eval()
        with torch.no_grad():
            a = tiny_model(sp.src, sp.tgt_in)
            altered = sp.tgt_in.clone()
            altered[0, 4] = vocab.stoi["RUN"]
            b = tiny_model(sp.src, altered)
        assert torch.allclose(a[:, :4], b[:, :4], atol=1e-6)
        assert not torch.allclose(a[:, 4:], b[:, 4:], atol=1e-6)

    def test_generation_shape_and_termination_fields(self, tiny_model, vocab):
        sp = build_split("t", [(["walk"], ["WALK"]), (["run"], ["RUN"])],
                         vocab, 6, 8)
        out = tiny_model.generate(sp.src)
        assert out.tokens.shape[0] == 2
        assert out.finished.shape == (2,) and out.steps_used.shape == (2,)

    def test_max_length_caps_decoding(self, tiny_model, vocab):
        sp = build_split("t", [(["walk"], ["WALK"])], vocab, 6, 8)
        out = tiny_model.generate(sp.src, max_len=3)
        assert out.tokens.shape[1] <= 3

    def test_a_finished_row_is_frozen(self, vocab):
        """Once EOS is emitted the row must not be extended by later steps."""
        torch.manual_seed(0)
        enc = Transformer(vocab=len(vocab), max_len=6, n_classes=len(vocab),
                          d_model=32, n_heads=4, n_layers=1)
        model = EncoderDecoder(enc, len(vocab), 32, max_tgt_len=8, decoder_layers=1)
        # Force EOS to dominate by zeroing the head and biasing EOS.
        with torch.no_grad():
            model.decoder.head.weight.zero_()
            model.decoder.head.bias.zero_()
            model.decoder.head.bias[EOS_ID] = 10.0
        sp = build_split("t", [(["walk"], ["WALK"])], vocab, 6, 8)
        out = model.generate(sp.src)
        assert out.tokens[0, 0] == EOS_ID
        assert bool((out.tokens[0, 1:] == PAD_ID).all())
        assert bool(out.finished.all())
        assert int(out.steps_used[0]) == 1

    def test_nontermination_is_recorded_not_looped(self, vocab):
        """A model that never emits EOS stops at the cap and is flagged."""
        torch.manual_seed(0)
        enc = Transformer(vocab=len(vocab), max_len=6, n_classes=len(vocab),
                          d_model=32, n_heads=4, n_layers=1)
        model = EncoderDecoder(enc, len(vocab), 32, max_tgt_len=8, decoder_layers=1)
        with torch.no_grad():
            model.decoder.head.weight.zero_()
            model.decoder.head.bias.zero_()
            model.decoder.head.bias[vocab.stoi["WALK"]] = 10.0   # never EOS
        sp = build_split("t", [(["walk"], ["WALK"])], vocab, 6, 8)
        out = model.generate(sp.src)
        assert not bool(out.finished.any())
        scored = score_sequences(out.tokens, sp, tuple(sorted(vocab.target_ids)))
        assert scored["nontermination_rate"] == 1.0
        assert scored["exact_match_accuracy"] == 0.0

    def test_loss_ignores_padding(self, tiny_model, vocab):
        sp = build_split("t", [(["walk"], ["WALK"])], vocab, 6, 8)
        logits = tiny_model(sp.src, sp.tgt_in)
        a = sequence_loss(logits, sp.tgt_out)
        padded = sp.tgt_out.clone()
        padded[0, 5:] = PAD_ID
        assert torch.allclose(a, sequence_loss(logits, padded))


class TestScoring:
    def _split(self, vocab, targets):
        return build_split("t", [(["walk"], t) for t in targets], vocab, 6, 8)

    def test_exact_match_requires_the_whole_sequence(self, vocab):
        sp = self._split(vocab, [["WALK", "RUN"]])
        w, r = vocab.stoi["WALK"], vocab.stoi["RUN"]
        good = torch.tensor([[w, r, EOS_ID, PAD_ID]])
        bad = torch.tensor([[w, w, EOS_ID, PAD_ID]])
        ids = tuple(sorted(vocab.target_ids))
        assert score_sequences(good, sp, ids)["exact_match_accuracy"] == 1.0
        assert score_sequences(bad, sp, ids)["exact_match_accuracy"] == 0.0

    def test_premature_termination_is_distinguished_from_wrong_content(self, vocab):
        sp = self._split(vocab, [["WALK", "RUN"]])
        w = vocab.stoi["WALK"]
        short = torch.tensor([[w, EOS_ID, PAD_ID, PAD_ID]])
        scored = score_sequences(short, sp, tuple(sorted(vocab.target_ids)))
        assert scored["premature_termination_rate"] == 1.0
        assert scored["wrong_content_rate"] == 0.0

    def test_invalid_token_is_detected(self, vocab):
        sp = self._split(vocab, [["WALK"]])
        source_token = min(vocab.source_ids)      # legal input, illegal output
        emitted = torch.tensor([[source_token, EOS_ID, PAD_ID, PAD_ID]])
        scored = score_sequences(emitted, sp, tuple(sorted(vocab.target_ids)))
        assert scored["invalid_token_rate"] == 1.0

    def test_token_accuracy_is_partial_credit(self, vocab):
        sp = self._split(vocab, [["WALK", "RUN"]])
        w = vocab.stoi["WALK"]
        half = torch.tensor([[w, w, EOS_ID, PAD_ID]])
        scored = score_sequences(half, sp, tuple(sorted(vocab.target_ids)))
        assert scored["token_accuracy"] == pytest.approx(0.5)
        assert scored["exact_match_accuracy"] == 0.0


@scan_only
class TestScanAdapter:
    @pytest.fixture(scope="class")
    def bench(self):
        return ScanSeq2Seq()

    def test_content_hashes_are_pinned_and_verify(self):
        a = ScanLengthSplit()
        a.fetch_all()
        assert len(a.sources) == 4
        assert all(len(s.expected_sha256) == 64 for s in a.sources)

    def test_published_split_properties(self, bench):
        r = bench.integrity_report(bench.build_splits())
        assert r["n_train_pairs"] == 16990
        assert r["n_test_pairs"] == 3920
        assert r["max_train_target_len"] == 22
        assert r["min_test_target_len"] == 24
        assert r["length_split_disjoint"]

    def test_zero_train_test_command_overlap(self, bench):
        r = bench.integrity_report(bench.build_splits())
        assert r["command_overlap_train_test"] == 0

    def test_zero_train_test_action_sequence_overlap(self, bench):
        r = bench.integrity_report(bench.build_splits())
        assert r["action_sequence_overlap_train_test"] == 0

    def test_no_duplicate_pairs(self, bench):
        r = bench.integrity_report(bench.build_splits())
        assert r["duplicate_train_pairs"] == 0
        assert r["duplicate_test_pairs"] == 0

    def test_validation_is_carved_from_training_only(self, bench):
        splits = bench.build_splits()
        assert splits["val_id"].meta["source"].startswith("held out from")
        assert bench.integrity_report(splits)["val_rows_also_in_train"] == 0

    def test_loading_is_deterministic(self, bench):
        a = ScanSeq2Seq(data_seed=bench.data_seed).build_splits()
        b = ScanSeq2Seq(data_seed=bench.data_seed).build_splits()
        for k in a:
            assert a[k].meta["content_sha256"] == b[k].meta["content_sha256"]

    def test_a_different_data_seed_changes_the_validation_carve(self, bench):
        a = ScanSeq2Seq(data_seed=1).build_splits()
        b = ScanSeq2Seq(data_seed=2).build_splits()
        assert a["val_id"].meta["content_sha256"] != b["val_id"].meta["content_sha256"]
        # but the published test split is identical regardless of data seed
        assert (a["test_ood_length"].meta["content_sha256"]
                == b["test_ood_length"].meta["content_sha256"])


class TestFlopAccountingAndCheckpoints:
    def test_decoder_cost_is_inside_the_measured_budget(self, vocab):
        """A deeper decoder must raise measured FLOPs; otherwise the decoder is
        outside the accounting and budget matching is meaningless."""
        from foundry.archspec.estimator import measure_flops
        sp = build_split("t", [(["walk"], ["WALK", "RUN"])] * 4, vocab, 6, 8)

        def build(layers):
            torch.manual_seed(0)
            enc = Transformer(vocab=len(vocab), max_len=6, n_classes=len(vocab),
                              d_model=32, n_heads=4, n_layers=2)
            return EncoderDecoder(enc, len(vocab), 32, 8, decoder_layers=layers)

        def step(m):
            return sequence_loss(m(sp.src, sp.tgt_in), sp.tgt_out)

        assert measure_flops(build(4), step, True) > measure_flops(build(1), step, True)

    def test_checkpoint_round_trip_restores_generation(self, tmp_path, vocab):
        torch.manual_seed(0)
        enc = Transformer(vocab=len(vocab), max_len=6, n_classes=len(vocab),
                          d_model=32, n_heads=4, n_layers=2)
        model = EncoderDecoder(enc, len(vocab), 32, 8, decoder_layers=2)
        sp = build_split("t", [(["walk"], ["WALK"])], vocab, 6, 8)
        model.eval()
        before = model.generate(sp.src).tokens

        path = tmp_path / "ckpt.pt"
        torch.save({"model_state_dict": model.state_dict()}, path)

        torch.manual_seed(999)
        enc2 = Transformer(vocab=len(vocab), max_len=6, n_classes=len(vocab),
                           d_model=32, n_heads=4, n_layers=2)
        restored = EncoderDecoder(enc2, len(vocab), 32, 8, decoder_layers=2)
        assert not torch.equal(restored.generate(sp.src).tokens, before)
        restored.load_state_dict(torch.load(path)["model_state_dict"])
        restored.eval()
        assert torch.equal(restored.generate(sp.src).tokens, before)

    def test_interrupted_generation_leaves_usable_partial_output(self, vocab):
        """A decode cut short at N steps yields N valid columns, not garbage."""
        torch.manual_seed(0)
        enc = Transformer(vocab=len(vocab), max_len=6, n_classes=len(vocab),
                          d_model=32, n_heads=4, n_layers=1)
        model = EncoderDecoder(enc, len(vocab), 32, 8, decoder_layers=1)
        sp = build_split("t", [(["walk"], ["WALK", "RUN"])], vocab, 6, 8)
        full = model.generate(sp.src, max_len=6)
        cut = model.generate(sp.src, max_len=3)
        assert torch.equal(cut.tokens, full.tokens[:, :3])

    def test_shared_decoder_is_identical_across_encoders(self, vocab):
        """The decoder must contribute the same parameter count regardless of
        which encoder it is attached to."""
        counts = []
        for layers in (1, 3):
            torch.manual_seed(0)
            enc = Transformer(vocab=len(vocab), max_len=6, n_classes=len(vocab),
                              d_model=32, n_heads=4, n_layers=layers)
            m = EncoderDecoder(enc, len(vocab), 32, 8, decoder_layers=2)
            counts.append(sum(p.numel() for p in m.decoder.parameters()))
        assert counts[0] == counts[1]

    def test_a_model_without_encode_is_refused(self):
        """An incompatible architecture must be excluded, not adapted."""
        class NoEncode(torch.nn.Module):
            pass
        with pytest.raises(TypeError, match="does not implement encode"):
            EncoderDecoder(NoEncode(), 10, 32, 8)


class TestPilotIsolation:
    """Seed and namespace separation between pilot and confirmatory work."""

    def test_pilot_and_confirmatory_seed_ranges_are_disjoint(self):
        from foundry.experiments.faf_2026_02 import StudyPlan
        plan = StudyPlan()
        assert not (set(plan.pilot_seeds) & set(plan.confirmatory_seeds))
        assert min(plan.pilot_seeds) >= 9000
        assert max(plan.confirmatory_seeds) < 9000

    def test_pilot_and_confirmatory_data_seeds_are_disjoint(self):
        from foundry.experiments.faf_2026_02 import StudyPlan
        plan = StudyPlan()
        assert plan.pilot_data_seed != plan.confirmatory_data_seed

    def test_pilot_may_not_evaluate_a_test_split(self):
        from foundry.experiments.faf_2026_02 import StudyPlan, pilot_eval_splits
        plan = StudyPlan()
        allowed = pilot_eval_splits(plan)
        assert allowed == ["val_id"]
        assert not any("test" in s for s in allowed)

    def test_pilot_records_land_outside_results(self):
        from foundry.experiments.faf_2026_02 import StudyPlan
        plan = StudyPlan()
        assert str(plan.pilot_dir).startswith("exploratory")
        assert not str(plan.pilot_dir).startswith("results")


class TestFreezeGateEnforcement:
    def test_unmet_gate_blocks_confirmatory_start(self, tmp_path):
        from foundry.experiments.faf_2026_02 import GateTable
        table = GateTable.build(pilot_report=None, power_report=None,
                                baseline_report=None, freeze_path=None,
                                quality_gate_path=None)
        assert not table.all_blocking_passed()
        assert not table.may_start_confirmatory()

    def test_external_timestamp_gate_cannot_be_waived(self, tmp_path):
        from foundry.experiments.faf_2026_02 import GateTable
        table = GateTable.build(pilot_report=None, power_report=None,
                                baseline_report=None, freeze_path=None,
                                quality_gate_path=None)
        ts = next(g for g in table.gates if g.gate_id == "G7")
        assert ts.blocking
        assert not ts.passed
        assert "403" in ts.reason or "write access" in ts.reason.lower()


class TestPowerAnalysisIsBinding:
    """The feasibility calculation must not be satisfiable by omission.

    Each test here corresponds to a way the seed count could be quietly made to
    look affordable: dropping an architecture whose variance failed to estimate,
    treating a missing measurement as a small one, or widening the budget after
    the fact.
    """

    @staticmethod
    def _plan():
        from foundry.experiments.faf_2026_02 import StudyPlan
        return StudyPlan()

    def test_unestimated_variance_is_not_treated_as_small(self):
        import math

        from foundry.experiments.faf_2026_02 import power_analysis
        plan = self._plan()
        archs = [plan.primary_architecture, plan.primary_comparator,
                 plan.parameter_matched_comparator, plan.flop_matched_comparator,
                 *plan.additional_baselines]
        sd = dict.fromkeys(archs, 1.0)
        sd[archs[-1]] = float("nan")          # one architecture failed to estimate
        secs = dict.fromkeys(archs, 10.0)

        res = power_analysis(plan, sd, secs, 1024, 1e9, 1e12)
        assert not res["feasible"]
        assert archs[-1] in res["architectures_with_unestimated_sd"]
        assert math.isnan(res["pooled_sd_pp_used"])
        # An unmeasurable variance is a power failure, not a budget failure,
        # and the verdict distinguishes them.
        assert res["verdict"] == (
            "POWER NOT ESTABLISHED — PILOT VARIANCE ESTIMATE UNUSABLE")
        assert not res["power_established"]

    def test_pooled_sd_uses_the_worst_architecture_not_the_best(self):
        from foundry.experiments.faf_2026_02 import power_analysis
        plan = self._plan()
        archs = [plan.primary_architecture, plan.primary_comparator,
                 plan.parameter_matched_comparator, plan.flop_matched_comparator,
                 *plan.additional_baselines]
        sd = dict.fromkeys(archs, 1.0)
        sd[archs[0]] = 9.0
        secs = dict.fromkeys(archs, 1.0)
        res = power_analysis(plan, sd, secs, 1024, 1e9, 1e12)
        assert res["pooled_sd_pp_used"] == 9.0

    def test_a_budget_too_small_is_reported_infeasible(self):
        from foundry.experiments.faf_2026_02 import power_analysis
        plan = self._plan()
        archs = [plan.primary_architecture, plan.primary_comparator,
                 plan.parameter_matched_comparator, plan.flop_matched_comparator,
                 *plan.additional_baselines]
        sd = dict.fromkeys(archs, 20.0)          # large variance -> many seeds
        secs = dict.fromkeys(archs, 1000.0)
        res = power_analysis(plan, sd, secs, 1024, budget_seconds=60.0,
                             budget_bytes=1e12)
        assert not res["feasible"]
        assert res["verdict"] == (
            "FAF-2026-02 NOT FEASIBLE UNDER CURRENT COMPUTE BUDGET")

    def test_required_seeds_grows_with_variance(self):
        from foundry.experiments.faf_2026_02 import required_seeds
        low = required_seeds(2.0, 5.0, 0.05, 5)
        high = required_seeds(8.0, 5.0, 0.05, 5)
        assert high > low >= 2

    def test_required_seeds_is_unbounded_when_variance_is_unknown(self):
        import sys

        from foundry.experiments.faf_2026_02 import required_seeds
        assert required_seeds(float("nan"), 5.0, 0.05, 5) == sys.maxsize

    def test_holm_family_size_matches_the_comparators_actually_run(self):
        plan = self._plan()
        family = plan.confirmatory_family()
        assert len(family) == 5
        assert all(a == plan.primary_architecture for a, _ in family)
        assert plan.primary_comparator in [c for _, c in family]


class TestDeclaredBudgets:
    """Budgets are configuration, fixed ahead of the result they gate."""

    def test_training_step_budget_is_declared_and_shared(self):
        from foundry.experiments.faf_2026_02 import StudyPlan
        plan = StudyPlan()
        assert plan.train_steps == 3000
        assert "baseline_reproduction" in plan.train_steps_justification

    def test_compute_and_storage_budgets_are_declared(self):
        from foundry.experiments.faf_2026_02 import StudyPlan
        plan = StudyPlan()
        assert plan.compute_budget_seconds > 0
        assert plan.storage_budget_bytes > 0
        assert plan.budget_declared_before_power_analysis

    def test_pilot_defaults_to_the_confirmatory_step_budget(self):
        """A pilot run cheaper than the study would understate seed variance."""
        import ast
        import pathlib

        from foundry.experiments.faf_2026_02 import StudyPlan
        src = pathlib.Path("scripts/faf_2026_02_pilot.py").read_text()
        tree = ast.parse(src)
        found = False
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "add_argument"
                    and node.args
                    and getattr(node.args[0], "value", None) == "--steps"):
                default = next(k.value for k in node.keywords if k.arg == "default")
                # default=StudyPlan.train_steps, not a hard-coded cheaper number
                assert isinstance(default, ast.Attribute), (
                    "pilot --steps default must reference StudyPlan.train_steps")
                assert default.attr == "train_steps"
                found = True
        assert found, "no --steps argument found in the pilot driver"
        assert StudyPlan().train_steps == 3000


class TestRecordVerificationInputForms:
    """A single path is the common call, and it used to fail obscurely."""

    def _store(self, tmp_path):
        from foundry.provenance.records import RecordStore
        store = RecordStore(tmp_path / "runs.jsonl")
        store.append({"job_key": "t|x|0", "spec_name": "x", "seed": 0,
                      "metrics": {"a": 1.0}})
        store.append({"job_key": "t|y|1", "spec_name": "y", "seed": 1,
                      "metrics": {"a": 2.0}})
        return tmp_path / "runs.jsonl"

    def test_accepts_a_single_path_a_string_and_a_list(self, tmp_path):
        from pathlib import Path

        from foundry.provenance.records import verify_records
        p = self._store(tmp_path)
        for arg in (p, str(p), [p], [Path(str(p))]):
            report = verify_records(arg)
            assert len(report.valid) == 2
            assert not report.hash_mismatch
            assert not report.unsealed

    def test_a_tampered_record_is_reported_as_mismatch_not_valid(self, tmp_path):
        import json

        from foundry.provenance.records import verify_records
        p = self._store(tmp_path)
        lines = p.read_text().splitlines()
        rec = json.loads(lines[0])
        rec["metrics"]["a"] = 99.0          # edit the payload, keep the seal
        lines[0] = json.dumps(rec)
        p.write_text("\n".join(lines) + "\n")

        report = verify_records(p)
        assert len(report.hash_mismatch) == 1
        assert len(report.valid) == 1


class TestProxySaturationBlocksPower:
    """A validation metric at its ceiling cannot justify a seed count.

    The pilot may only score ``val_id``. If every architecture saturates it,
    the measured standard deviation is small because the task ran out of
    headroom, not because the architectures are stable — and it says nothing
    about exact match on ``test_ood_length``, where the validated baseline
    scores zero. Certifying power from that would look favourable and be wrong.
    """

    @staticmethod
    def _archs(plan):
        return [plan.primary_architecture, plan.primary_comparator,
                plan.parameter_matched_comparator, plan.flop_matched_comparator,
                *plan.additional_baselines]

    def test_saturated_proxy_refuses_to_establish_power(self):
        from foundry.experiments.faf_2026_02 import StudyPlan, power_analysis
        plan = StudyPlan()
        archs = self._archs(plan)
        sd = dict.fromkeys(archs, 0.4)          # tiny, because it is at ceiling
        means = dict.fromkeys(archs, 99.8)
        secs = dict.fromkeys(archs, 10.0)

        res = power_analysis(plan, sd, secs, 1024, 1e9, 1e12, mean_by_arch=means)
        assert res["proxy_saturated"]
        assert not res["power_established"]
        assert not res["feasible"]
        assert res["verdict"] == (
            "POWER NOT ESTABLISHED — PILOT VARIANCE ESTIMATE UNUSABLE")
        assert "ceiling" in res["why_power_not_established"]

    def test_unsaturated_proxy_with_real_variance_can_establish_power(self):
        from foundry.experiments.faf_2026_02 import StudyPlan, power_analysis
        plan = StudyPlan()
        archs = self._archs(plan)
        sd = dict.fromkeys(archs, 2.0)
        means = dict.fromkeys(archs, 60.0)      # plenty of headroom
        secs = dict.fromkeys(archs, 10.0)

        res = power_analysis(plan, sd, secs, 1024, 1e9, 1e12, mean_by_arch=means)
        assert not res["proxy_saturated"]
        assert res["power_established"]
        assert res["feasible"]
        assert res["verdict"] == "FEASIBLE"

    def test_zero_variance_is_not_zero_seeds(self):
        from foundry.experiments.faf_2026_02 import StudyPlan, power_analysis
        plan = StudyPlan()
        archs = self._archs(plan)
        sd = dict.fromkeys(archs, 0.0)
        means = dict.fromkeys(archs, 60.0)      # not saturated, but no variance
        secs = dict.fromkeys(archs, 10.0)

        res = power_analysis(plan, sd, secs, 1024, 1e9, 1e12, mean_by_arch=means)
        assert res["degenerate_zero_variance"]
        assert not res["power_established"]
        assert not res["feasible"]
        assert res["required_seeds_per_group"] > 8

    def test_budget_failure_and_power_failure_are_distinguishable(self):
        """Collapsing the two would hide which one actually happened."""
        from foundry.experiments.faf_2026_02 import StudyPlan, power_analysis
        plan = StudyPlan()
        archs = self._archs(plan)
        secs = dict.fromkeys(archs, 1000.0)

        budget = power_analysis(
            plan, dict.fromkeys(archs, 20.0), secs, 1024,
            budget_seconds=60.0, budget_bytes=1e12,
            mean_by_arch=dict.fromkeys(archs, 50.0))
        assert budget["power_established"] and not budget["within_budget"]
        assert budget["verdict"] == (
            "FAF-2026-02 NOT FEASIBLE UNDER CURRENT COMPUTE BUDGET")

        saturated = power_analysis(
            plan, dict.fromkeys(archs, 0.4), secs, 1024,
            budget_seconds=1e9, budget_bytes=1e12,
            mean_by_arch=dict.fromkeys(archs, 100.0))
        assert not saturated["power_established"]
        assert saturated["verdict"] != budget["verdict"]

    def test_gate_g5_reports_the_power_failure_reason(self, tmp_path):
        import json

        from foundry.experiments.faf_2026_02 import GateTable
        p = tmp_path / "power.json"
        p.write_text(json.dumps({
            "feasible": False,
            "verdict": "POWER NOT ESTABLISHED — PILOT VARIANCE ESTIMATE UNUSABLE",
            "why_power_not_established": "proxy sits at the ceiling",
        }))
        table = GateTable.build(quality_gate_path=None, baseline_report=None,
                                pilot_report=None, power_report=p,
                                freeze_path=None)
        g5 = next(g for g in table.gates if g.gate_id == "G5")
        assert not g5.passed
        assert "ceiling" in g5.reason
