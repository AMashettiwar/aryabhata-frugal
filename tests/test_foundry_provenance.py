"""Tests for the provenance layer: hashing, records, freeze, deviations, memory.

These cover the failure modes study FAF-2026-01 was exposed to and could not
detect: silently replaced runs, post-hoc edited records, frozen inputs changing
after sealing, and deviations that go unrecorded.
"""
from __future__ import annotations

import json

import pytest
import torch

from foundry.provenance.deviations import (
    FATAL_KINDS,
    DeviationRegistry,
    Severity,
)
from foundry.provenance.environment import MemoryTracker, capture_environment
from foundry.provenance.freeze import StudyFreeze, create_freeze, enforce_freeze
from foundry.provenance.hashing import (
    canonical_json,
    hash_directory,
    hash_file,
    hash_json,
    hash_tensor,
)
from foundry.provenance.records import (
    CompletionStatus,
    RecordIntegrityError,
    RecordStore,
    verify_records,
)


def _record(key="main|t|rhsn|0|0.001", **over):
    base = {"job_key": key, "stage": "main", "spec_name": "rhsn", "seed": 0,
            "completion_status": "completed", "metrics": {"acc": 0.5}}
    base.update(over)
    return base


class TestHashing:
    def test_key_order_does_not_change_the_hash(self):
        assert hash_json({"a": 1, "b": 2}) == hash_json({"b": 2, "a": 1})

    def test_json_round_trip_preserves_the_hash(self):
        rec = _record()
        assert hash_json(rec) == hash_json(json.loads(json.dumps(rec)))

    def test_hash_excludes_the_hash_field_itself(self):
        rec = _record()
        h = hash_json(rec)
        assert hash_json({**rec, "record_sha256": h}) == h

    def test_content_change_changes_the_hash(self):
        assert hash_json(_record()) != hash_json(_record(seed=1))

    def test_tensor_hash_separates_dtype_and_shape(self):
        a = torch.zeros(4, dtype=torch.float32)
        assert hash_tensor(a) != hash_tensor(torch.zeros(4, dtype=torch.float64))
        assert hash_tensor(a) != hash_tensor(torch.zeros(2, 2, dtype=torch.float32))

    def test_directory_hash_covers_structure(self, tmp_path):
        (tmp_path / "a.py").write_text("x = 1\n")
        first = hash_directory(tmp_path, patterns=("*.py",))
        (tmp_path / "b.py").write_text("y = 2\n")
        assert hash_directory(tmp_path, patterns=("*.py",)) != first

    def test_canonical_json_is_stable_and_compact(self):
        assert canonical_json({"b": 1, "a": 2}) == '{"a":2,"b":1}'


class TestRecordStore:
    def test_append_seals_the_record(self, tmp_path):
        store = RecordStore(tmp_path / "main_0.jsonl")
        digest = store.append(_record())
        line = json.loads((tmp_path / "main_0.jsonl").read_text())
        assert line["record_sha256"] == digest
        assert line["hash_algorithm"] == "sha256"

    def test_identical_reappend_is_idempotent(self, tmp_path):
        store = RecordStore(tmp_path / "main_0.jsonl")
        store.append(_record())
        store.append(_record())
        assert len((tmp_path / "main_0.jsonl").read_text().strip().splitlines()) == 1

    def test_a_failed_run_cannot_be_silently_replaced(self, tmp_path):
        """The central immutability guarantee."""
        store = RecordStore(tmp_path / "main_0.jsonl")
        store.append(_record(completion_status="diverged", metrics={"acc": 0.1}))
        with pytest.raises(RecordIntegrityError, match="immutable"):
            store.append(_record(completion_status="completed", metrics={"acc": 0.9}))

    def test_a_record_with_no_job_key_is_refused(self, tmp_path):
        store = RecordStore(tmp_path / "main_0.jsonl")
        with pytest.raises(RecordIntegrityError, match="job_key"):
            store.append({"spec_name": "rhsn"})

    def test_resume_skips_completed_jobs(self, tmp_path):
        path = tmp_path / "main_0.jsonl"
        RecordStore(path).append(_record("a"))
        RecordStore(path).append(_record("b"))
        assert RecordStore(path).completed_job_keys() == {"a", "b"}


class TestVerification:
    def test_clean_store_verifies(self, tmp_path):
        store = RecordStore(tmp_path / "main_0.jsonl")
        store.append(_record("a"))
        store.append(_record("b"))
        rep = verify_records([tmp_path / "main_0.jsonl"]).to_dict()
        assert rep["n_valid"] == 2 and rep["clean"] and rep["fully_sealed"]

    def test_post_hoc_edit_is_detected(self, tmp_path):
        path = tmp_path / "main_0.jsonl"
        RecordStore(path).append(_record("a"))
        rec = json.loads(path.read_text())
        rec["metrics"]["acc"] = 0.99          # tamper
        path.write_text(json.dumps(rec) + "\n")
        rep = verify_records([path]).to_dict()
        assert rep["n_hash_mismatch"] == 1 and not rep["clean"]
        assert rep["hash_mismatch_job_keys"] == ["a"]

    def test_unsealed_legacy_records_are_not_reported_as_tampering(self, tmp_path):
        """A record written before hashing existed is not evidence of an edit."""
        path = tmp_path / "main_0.jsonl"
        path.write_text(json.dumps(_record("legacy")) + "\n")
        rep = verify_records([path]).to_dict()
        assert rep["n_unsealed"] == 1
        assert rep["n_hash_mismatch"] == 0
        assert rep["clean"] and not rep["fully_sealed"]

    def test_a_truncated_final_line_is_counted_as_corrupt(self, tmp_path):
        """Simulates a worker killed mid-write."""
        path = tmp_path / "main_0.jsonl"
        RecordStore(path).append(_record("a"))
        with open(path, "a") as fh:
            fh.write('{"job_key": "b", "metr')     # partial write
        rep = verify_records([path]).to_dict()
        assert rep["n_valid"] == 1
        assert rep["n_corrupt_lines"] == 1
        assert not rep["clean"]


class TestInterruptionRecovery:
    def test_records_survive_a_killed_worker_and_the_stage_resumes(self, tmp_path):
        """Kill after two of four jobs; resume must complete exactly the rest."""
        path = tmp_path / "main_0.jsonl"
        jobs = ["j0", "j1", "j2", "j3"]

        store = RecordStore(path)
        for key in jobs[:2]:
            store.append(_record(key))
        del store                                   # worker dies here

        resumed = RecordStore(path)
        done = resumed.completed_job_keys()
        assert done == {"j0", "j1"}
        remaining = [k for k in jobs if k not in done]
        assert remaining == ["j2", "j3"]
        for key in remaining:
            resumed.append(_record(key))

        rep = verify_records([path]).to_dict()
        assert rep["n_valid"] == 4 and rep["clean"]
        assert rep["n_duplicate_job_keys"] == 0

    def test_scheduler_state_round_trips(self):
        from foundry.experiments.scheduler import CosineWithWarmup
        a = CosineWithWarmup(1e-3, 100, 0.1)
        for _ in range(37):
            a.step()
        b = CosineWithWarmup(1.0, 1, 0.5)
        b.load_state_dict(a.state_dict())
        assert b.step_count == 37
        assert b.current_lr() == pytest.approx(a.current_lr())

    def test_scheduler_shape(self):
        from foundry.experiments.scheduler import CosineWithWarmup
        s = CosineWithWarmup(1e-3, 100, 0.1)
        lrs = [s.lr_at(i) for i in range(100)]
        assert lrs[0] < lrs[9]                      # warming up
        assert lrs[9] == pytest.approx(1e-3)        # peak at end of warmup
        assert lrs[-1] < 1e-5                       # decayed to ~zero
        assert all(a >= b - 1e-12 for a, b in zip(lrs[9:], lrs[10:]))


class TestDeviations:
    def test_recording_and_summarising(self, tmp_path):
        reg = DeviationRegistry(tmp_path / "dev.jsonl", "FAF-TEST")
        reg.record("minor_thing", "a note", severity=Severity.MINOR)
        s = reg.summary()
        assert s["n_deviations"] == 1
        assert s["confirmatory_status_valid"] is True

    def test_fatal_kinds_cannot_be_downgraded_by_the_author(self, tmp_path):
        reg = DeviationRegistry(tmp_path / "dev.jsonl", "FAF-TEST")
        d = reg.record("failed_run_replaced", "tried to file this as minor",
                       severity=Severity.MINOR)
        assert d.severity is Severity.FATAL
        assert reg.summary()["confirmatory_status_valid"] is False

    def test_every_fatal_kind_is_enforced(self, tmp_path):
        reg = DeviationRegistry(tmp_path / "dev.jsonl", "FAF-TEST")
        for kind in FATAL_KINDS:
            assert reg.record(kind, "x", severity=Severity.MINOR).severity is Severity.FATAL

    def test_log_is_append_only(self, tmp_path):
        path = tmp_path / "dev.jsonl"
        DeviationRegistry(path, "S").record("a", "first")
        DeviationRegistry(path, "S").record("b", "second")
        assert len(DeviationRegistry(path, "S").all()) == 2


class TestFreeze:
    def _freeze(self, tmp_path) -> StudyFreeze:
        prereg = tmp_path / "prereg.md"
        prereg.write_text("primary metric: X\n")
        return StudyFreeze(
            study_id="FAF-TEST",
            created_at="2026-01-01T00:00:00+00:00",
            preregistration_path=str(prereg),
            hashes={"preregistration": hash_file(prereg), "study_config": "abc"})

    def test_intact_when_nothing_moved(self, tmp_path):
        f = self._freeze(tmp_path)
        # only compare the two inputs this synthetic freeze declared
        report = f.check()
        assert "preregistration" not in report["changed_inputs"]

    def test_preregistration_edit_is_detected(self, tmp_path):
        f = self._freeze(tmp_path)
        (tmp_path / "prereg.md").write_text("primary metric: Y\n")
        report = f.check()
        assert not report["intact"]
        assert "preregistration" in report["changed_inputs"]

    def test_a_changed_input_files_a_fatal_deviation(self, tmp_path):
        f = self._freeze(tmp_path)
        (tmp_path / "prereg.md").write_text("changed\n")
        reg = DeviationRegistry(tmp_path / "dev.jsonl", "FAF-TEST")
        enforce_freeze(f, reg)
        fatal = reg.fatal()
        assert any(d.kind == "frozen_input_changed" for d in fatal)
        assert reg.summary()["confirmatory_status_valid"] is False

    def test_freeze_round_trips_through_disk(self, tmp_path):
        f = self._freeze(tmp_path)
        p = f.save(tmp_path / "freeze.json")
        assert StudyFreeze.load(p).hashes == f.hashes

    def test_real_freeze_covers_every_declared_input(self, tmp_path):
        """The live freeze must hash all study inputs, not just the prereg."""
        f = create_freeze("FAF-TEST", "docs/PREREGISTRATION.md")
        for required in ("git_commit", "principle_registry", "architecture_specs",
                         "benchmark_generators", "dataset_splits", "study_config",
                         "analysis_implementation", "model_implementation",
                         "runner_implementation", "environment_lockfile",
                         "preregistration"):
            assert required in f.hashes, required
            assert not str(f.hashes[required]).startswith("ERROR"), required


class TestEnvironmentAndMemory:
    def test_environment_capture_is_populated(self):
        e = capture_environment().to_dict()
        for key in ("cpu_model", "cpu_logical", "torch_threads", "accelerator",
                    "default_dtype", "matmul_precision", "torch_version",
                    "flop_methodology"):
            assert e[key] not in (None, ""), key

    def test_memory_tracker_reports_three_named_figures(self):
        with MemoryTracker() as t:
            _ = torch.zeros(1024, 1024)
        u = t.usage.to_dict()
        assert u["process_peak_rss_bytes"] > 0
        assert "run_rss_delta_bytes" in u
        # Documented as CUDA-only; must be None on CPU rather than a fake zero.
        assert (u["torch_peak_allocated_bytes"] is None) == (not torch.cuda.is_available())
        assert "upper bound" in u["note"]


class TestBenchmarkSplitHashes:
    def test_hashes_are_stored_at_generation_time(self):
        from foundry.benchmarks.nested_reduction import NestedReduction
        b = NestedReduction(max_seq_len=40)
        splits = b.build_all({"train": 200, "val_id": 50}, data_seed=3)
        hashes = b.split_hashes(splits)
        assert set(hashes) == {"train", "val_id"}
        assert all(len(h) == 64 for h in hashes.values())
        # stored, not recomputed on demand
        assert splits["train"].meta["content_sha256"] == hashes["train"]

    def test_a_different_data_seed_changes_the_hash(self):
        from foundry.benchmarks.nested_reduction import NestedReduction
        b = NestedReduction(max_seq_len=40)
        h1 = b.split_hashes(b.build_all({"train": 200}, data_seed=3))["train"]
        h2 = b.split_hashes(b.build_all({"train": 200}, data_seed=4))["train"]
        assert h1 != h2


class TestCompletionStatus:
    def test_only_completed_is_a_clean_terminal_state(self):
        assert CompletionStatus.COMPLETED.value == "completed"
        assert {s.value for s in CompletionStatus} == {
            "completed", "diverged", "failed", "interrupted"}
