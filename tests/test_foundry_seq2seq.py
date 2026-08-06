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
