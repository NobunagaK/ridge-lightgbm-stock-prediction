"""Offline orchestration tests; native science has its own Stage 7 integration fixtures."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from notebooks import workbench_formal as formal


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n")


@pytest.fixture
def rehearsal(tmp_path, monkeypatch):
    """Small labelled storage doubles, never disguised as real market evidence."""
    sources = {}
    for name in ("mainline", "posttraining", "snapshot", "holdout_snapshot"):
        path = tmp_path / "inputs" / name
        write(path / "manifest.json", {"status": "completed", "synthetic": True, "name": name})
        sources[name] = path
    write(sources["snapshot"] / "manifest.json", {
        "purpose": "development", "status": "checks_passed", "synthetic": True,
        "data_origin": {"kind": "synthetic"},
        "request": {"start": "2015-01-01", "end": "2024-01-01"},
    })
    calls, produces = [], []
    control = {"fail": None, "publish_then_interrupt": None, "final_failure": None, "hard_stop": None}
    access_identity = "a" * 64

    def create(stage, parent, **extra):
        produces.append(stage)
        calls.append("produce:" + stage)
        if control["fail"] == stage:
            raise RuntimeError("simulated " + stage + " failure")
        path = Path(parent) / "generation"
        path.mkdir(parents=True)
        if stage in {"mainline_models", "extension_models"}:
            source = sources["mainline" if stage == "mainline_models" else "posttraining"]
            retained = path / "inputs/source_validation_manifest.json"
            retained.parent.mkdir()
            retained.write_bytes((source / "manifest.json").read_bytes())
            extra["source_validation_manifest_sha256"] = formal._hash(retained)
        if control["hard_stop"] == stage:
            control["hard_stop"] = None
            raise KeyboardInterrupt("before manifest publication")
        status = "failed" if control["final_failure"] == stage else "completed"
        write(path / "manifest.json", {"status": status, "stage": stage, **extra})
        if status == "failed":
            write(path / "trials.json", [{"specification": "R1", "status": "completed"},
                                        {"specification": "L3", "status": "failed"}])
        if control["publish_then_interrupt"] == stage:
            control["publish_then_interrupt"] = None
            raise KeyboardInterrupt("after publication")
        return path

    def verify(stage, *parents):
        calls.append("verify:" + stage)
        header = formal._read(Path(parents[-1]) / "manifest.json")
        assert header["stage"] == stage
        return header

    def freeze(mainline, extension, output, *, holdout_access_status):
        return create("freeze", output,
            mainline_validation_manifest_sha256=formal._hash(Path(mainline) / "manifest.json"),
            extension_validation_manifest_sha256=formal._hash(Path(extension) / "manifest.json"),
            development_snapshot_manifest_sha256=formal._hash(sources["snapshot"] / "manifest.json"),
            holdout_access_status=holdout_access_status, origin="synthetic")

    def prepare(frozen, binding, snapshot, output, *, snapshot_dir, download, access_dir):
        assert snapshot_dir == sources["holdout_snapshot"] and download is False
        journal = Path(access_dir) / access_identity / "journal.json"
        target = Path(output) / "generation"
        if target.exists():
            assert journal.is_file()
            calls.append("recover:holdout")
            return target
        # Register before acquisition. Failed builds keep this same journal.
        if journal.exists():
            previous = formal._read(journal)
            assert previous["downloads"] == 0
        else:
            write(journal, {"downloads": 0, "synthetic": True})
        return create("holdout", output, access_identity=access_identity)

    api = SimpleNamespace(
        snapshot_provenance=lambda path: formal._read(Path(path) / "manifest.json"),
        freeze_protocol=freeze, verify_freeze=lambda path: verify("freeze", path),
        require_frozen_runtime=lambda header: calls.append("runtime_gate"),
        fit_final_models=lambda source, out: create("mainline_models", out),
        verify_final_models=lambda path: verify("mainline_models", path),
        fit_final_posttraining=lambda source, out: create("extension_models", out),
        verify_final_posttraining=lambda path: verify("extension_models", path),
        bind_final_models=lambda freeze, main, extension, out: create("binding", out),
        verify_binding=lambda *paths: verify("binding", *paths),
        prepare_holdout=prepare, verify_holdout=lambda *paths: verify("holdout", *paths),
        evaluate_test=lambda freeze, binding, holdout, out: create("test", out),
        verify_test=lambda *paths: verify("test", *paths),
        build_report_assets=lambda freeze, binding, holdout, test, out: create("report", out),
        verify_report_assets=lambda *paths: verify("report", *paths),
    )
    monkeypatch.setattr(formal, "_native_api", lambda: api)
    arguments = {**sources, "work_dir": tmp_path / "persistent", "holdout_access_status": "unknown"}
    return SimpleNamespace(args=arguments, api=api, calls=calls, produces=produces, control=control,
                           identity=access_identity)


def test_complete_native_sequence_and_repeated_call_never_refit_or_reacquire(rehearsal):
    run = rehearsal
    result = formal.run_formal(**run.args)
    assert run.produces == list(formal._STAGES)
    assert run.calls.index("verify:freeze") < run.calls.index("produce:mainline_models")
    assert run.calls.index("verify:binding") < run.calls.index("produce:holdout")
    assert result["origin"] == "synthetic" and result["status"] == "completed"
    first = list(run.produces)
    assert formal.run_formal(**run.args) == result
    assert run.produces == first
    assert "recover:holdout" in run.calls
    state = formal._read(Path(result["state"]))
    assert set(state["stages"]) == set(formal._STAGES)
    assert state["identity"]["holdout_access_status"] == "unknown"


@pytest.mark.parametrize("stage", ["freeze", "mainline_models", "extension_models", "binding", "holdout", "test", "report"])
def test_published_generation_survives_loss_of_outer_progress_record(rehearsal, stage):
    run = rehearsal
    run.control["publish_then_interrupt"] = stage
    with pytest.raises(KeyboardInterrupt):
        formal.run_formal(**run.args)
    partial = formal._read(run.args["work_dir"] / "state.json")
    assert partial["status"] == "interrupted"
    result = formal.run_formal(**run.args)
    assert result["status"] == "completed"
    assert run.produces == list(formal._STAGES)


def test_failed_holdout_build_reuses_canonical_access_registry(rehearsal):
    run = rehearsal
    run.control["fail"] = "holdout"
    with pytest.raises(RuntimeError, match="simulated holdout"):
        formal.run_formal(**run.args)
    journal = run.args["work_dir"] / "holdout_access" / run.identity / "journal.json"
    original = journal.read_bytes()
    run.control["fail"] = None
    formal.run_formal(**run.args)
    assert journal.read_bytes() == original
    assert run.produces.count("mainline_models") == run.produces.count("extension_models") == 1
    assert run.produces.count("holdout") == 2


def test_partial_final_family_is_preserved_and_never_automatically_refit(rehearsal):
    run = rehearsal
    run.control["final_failure"] = "extension_models"
    with pytest.raises(formal.IncompleteFinalFitError, match="L3"):
        formal.run_formal(**run.args)
    completed = run.args["work_dir"] / "mainline_models/generation/manifest.json"
    before = completed.read_bytes()
    run.control["final_failure"] = None
    with pytest.raises(formal.IncompleteFinalFitError, match="no family resume"):
        formal.run_formal(**run.args)
    assert completed.read_bytes() == before
    assert run.produces == ["freeze", "mainline_models", "extension_models"]
    assert not (run.args["work_dir"] / "holdout_access").exists()


@pytest.mark.parametrize("stage", ["mainline_models", "extension_models"])
@pytest.mark.parametrize("failure", ["final_failure", "hard_stop"])
def test_explicit_restart_archives_only_the_incomplete_route(rehearsal, stage, failure):
    run = rehearsal
    run.control[failure] = stage
    with pytest.raises((formal.IncompleteFinalFitError, KeyboardInterrupt)):
        formal.run_formal(**run.args)
    old = run.args["work_dir"] / stage / "generation"
    before = {p.relative_to(old).as_posix(): p.read_bytes() for p in old.rglob("*") if p.is_file()}
    run.control[failure] = None
    result = formal.run_formal(**run.args, restart_incomplete_fit=True)
    assert result["status"] == "completed" and len(result["retained_attempts"]) == 1
    saved = run.args["work_dir"] / result["retained_attempts"][0]
    assert {p.relative_to(saved).as_posix(): p.read_bytes() for p in saved.rglob("*") if p.is_file()} == before
    assert run.produces.count(stage) == 2
    sibling = "mainline_models" if stage == "extension_models" else "extension_models"
    assert run.produces.count(sibling) == 1
    assert formal._read(saved.parent / "attempt.json")["retry_scope"] == "entire_incomplete_route"


def test_restart_that_fails_again_stops_after_one_additional_fit(rehearsal):
    run = rehearsal
    run.control["final_failure"] = "extension_models"
    for restart in (False, True):
        with pytest.raises(formal.IncompleteFinalFitError):
            formal.run_formal(**run.args, restart_incomplete_fit=restart)
    assert run.produces.count("extension_models") == 2
    assert run.produces.count("mainline_models") == 1
    assert not (run.args["work_dir"] / "holdout").exists()
    assert len(formal._read(run.args["work_dir"] / "state.json")["retained_attempts"]) == 1


@pytest.mark.parametrize("blocker", ["binding", "journal", "wrong_source", "unverifiable_failure"])
def test_restart_refuses_downstream_access_or_unverifiable_provenance(rehearsal, blocker):
    run = rehearsal
    run.control["final_failure"] = "extension_models"
    with pytest.raises(formal.IncompleteFinalFitError):
        formal.run_formal(**run.args)
    route = run.args["work_dir"] / "extension_models/generation"
    if blocker == "binding":
        write(run.args["work_dir"] / "binding/anything/manifest.json", {"status": "completed"})
    elif blocker == "journal":
        write(run.args["work_dir"] / "holdout_access" / run.identity / "journal.json", {
            "development_snapshot_manifest_sha256": formal._hash(run.args["snapshot"] / "manifest.json"),
            "events": [{"event": "access_started"}],
        })
    elif blocker == "wrong_source":
        write(route / "inputs/source_validation_manifest.json", {"wrong": True})
    else:
        def invalid(path):
            raise ValueError("native verifier rejected corrupted failed package")
        run.api.verify_final_posttraining = invalid
    run.control["final_failure"] = None
    with pytest.raises(ValueError):
        formal.run_formal(**run.args, restart_incomplete_fit=True)
    assert run.produces.count("extension_models") == 1
    assert not (run.args["work_dir"] / "attempts").exists()


def test_unrecorded_complete_but_corrupt_final_model_is_never_restarted(rehearsal):
    run = rehearsal
    run.control["publish_then_interrupt"] = "extension_models"
    with pytest.raises(KeyboardInterrupt):
        formal.run_formal(**run.args)
    def invalid(path):
        raise ValueError("completed final model failed content verification")
    run.api.verify_final_posttraining = invalid
    with pytest.raises(ValueError, match="content verification"):
        formal.run_formal(**run.args, restart_incomplete_fit=True)
    assert run.produces.count("extension_models") == 1
    assert not (run.args["work_dir"] / "attempts").exists()


def test_restart_is_a_strict_opt_in_and_registry_cannot_overlap_stages(rehearsal):
    with pytest.raises(ValueError, match="boolean"):
        formal.run_formal(**rehearsal.args, restart_incomplete_fit="False")
    with pytest.raises(ValueError, match="separate"):
        formal.run_formal(**rehearsal.args, access_dir=rehearsal.args["work_dir"] / "binding")
    assert rehearsal.produces == []


@pytest.mark.parametrize("change", ["mainline", "posttraining", "snapshot", "declaration", "registry"])
def test_changed_study_is_rejected_before_any_new_stage(rehearsal, change):
    run = rehearsal
    formal.run_formal(**run.args)
    count = len(run.produces)
    if change == "declaration":
        run.args["holdout_access_status"] = "untouched"
    elif change == "registry":
        run.args["access_dir"] = run.args["work_dir"].parent / "another-registry"
    else:
        file = run.args[change] / "manifest.json"
        write(file, {**formal._read(file), "changed": True})
    with pytest.raises(ValueError, match="changed"):
        formal.run_formal(**run.args)
    assert len(run.produces) == count


def test_missing_access_registry_never_silently_creates_another(rehearsal):
    run = rehearsal
    result = formal.run_formal(**run.args)
    (Path(result["access_dir"]) / run.identity / "journal.json").unlink()
    count = len(run.produces)
    with pytest.raises(ValueError, match="canonical holdout access journal"):
        formal.run_formal(**run.args)
    assert len(run.produces) == count


@pytest.mark.parametrize("bad", [True, "True", 1])
def test_synthetic_chain_cannot_authorize_market_download(rehearsal, bad):
    args = {**rehearsal.args, "holdout_snapshot": None, "download_holdout": bad}
    with pytest.raises(ValueError, match="Synthetic|Choose"):
        formal.run_formal(**args)
    assert rehearsal.produces == []


def test_runtime_mismatch_blocks_final_fitting(rehearsal):
    def reject(header):
        raise ValueError("Execution runtime differs from frozen protocol")
    rehearsal.api.require_frozen_runtime = reject
    with pytest.raises(ValueError, match="runtime differs"):
        formal.run_formal(**rehearsal.args)
    assert rehearsal.produces == ["freeze"]


def test_missing_state_and_changed_published_manifest_do_not_restart(rehearsal):
    run = rehearsal
    result = formal.run_formal(**run.args)
    file = Path(result["test"]) / "manifest.json"
    write(file, {**formal._read(file), "changed": True})
    with pytest.raises(ValueError, match="manifest changed"):
        formal.run_formal(**run.args)
    (run.args["work_dir"] / "state.json").unlink()
    with pytest.raises(ValueError, match="no state"):
        formal.run_formal(**run.args)
    assert run.produces == list(formal._STAGES)


def test_cli_writes_a_success_receipt_after_native_verification(rehearsal, tmp_path):
    request, receipt = tmp_path / "request.json", tmp_path / "receipt.json"
    write(request, {k: str(v) if isinstance(v, Path) else v for k, v in rehearsal.args.items()})
    assert formal.main(["--request", str(request), "--receipt", str(receipt)]) == 0
    result = formal._read(receipt)
    assert result["status"] == "completed" and Path(result["report"]).is_dir()
