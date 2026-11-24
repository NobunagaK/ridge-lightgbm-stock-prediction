"""Run the public course workflow with real estimators, offline synthetic prices and frozen decisions."""

import socket


from notebooks.lessons.stage6_inputs import create_backtest_inputs
from notebooks.lessons.stage7_inputs import create_holdout_snapshot
from stockrank.cli import main
from stockrank.final_fit import fit_final_models
from stockrank.posttraining.artifacts import read_json, write_json
from stockrank.posttraining.runner import fit_final_posttraining


def test_complete_synthetic_study_and_portable_reload(tmp_path, synthetic_research_root, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Offline controlled testing cannot use the network or fit another model")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    inputs = create_backtest_inputs(synthetic_research_root)
    assert inputs["mainline_validation_dir"] and inputs["posttraining_validation_dir"]

    def command(name, **arguments):
        output = tmp_path / name
        options = []
        for key, value in arguments.items():
            options.extend(("--" + key.replace("_", "-"), str(value)))
        assert main([name, *options, "--output", str(output)]) == 0
        packages = [path for path in output.iterdir() if (path / "manifest.json").is_file()]
        assert len(packages) == 1
        return packages[0]

    frozen = command("freeze", mainline_validation=inputs["mainline_validation_dir"],
                     extension_validation=inputs["posttraining_validation_dir"], holdout_access_status="unknown")
    main_models = fit_final_models(inputs["mainline_validation_dir"], tmp_path / "mainline-models")
    extension_models = fit_final_posttraining(inputs["posttraining_validation_dir"], tmp_path / "extension-models")
    binding = command("bind-final-models", freeze=frozen, mainline_models=main_models, extension_models=extension_models)
    monkeypatch.setattr("sklearn.linear_model.Ridge.fit", forbidden)
    monkeypatch.setattr("lightgbm.LGBMRegressor.fit", forbidden)
    monkeypatch.setattr("stockrank.preprocessing.FoldPreprocessor.fit", forbidden)
    snapshot = create_holdout_snapshot(inputs["snapshot_dir"], tmp_path / "synthetic-full-span")
    holdout = command("build-holdout-panel", freeze=frozen, binding=binding,
                      development_snapshot=inputs["snapshot_dir"], snapshot=snapshot)
    parents = dict(freeze=frozen, binding=binding, holdout=holdout)
    test = command("evaluate-test", **parents)
    test_header = read_json(test / "manifest.json")
    assert (test_header["test_weeks"], test_header["test_rows"]) == (104, 5200)
    assert test_header["origin"] == "synthetic" and test_header["holdout_access_status"] == "unknown"
    assert test_header["models_fitted"] is False and test_header["formal_interpretation_authorized"] is False
    for family, specs, accounts in (("mainline", 8, 24), ("extension", 17, 51)):
        header = test_header["families"][family]
        assert (header["specification_count"], header["account_count"]) == (specs, accounts)
    parents["test"] = test
    report = command("build-report-assets", **parents)
    for number in range(1, 6):
        assert (report / "tables" / f"T{number}.csv").stat().st_size > 0
    for number in range(1, 5):
        assert (report / "figures" / f"F{number}.pdf").is_file()
        assert (report / "figures" / f"F{number}.png").is_file()
    assert main(["verify-report-assets", "--report", str(report)]) == 0
    descriptor = tmp_path / "run.json"
    write_json(descriptor, {key: str(path.relative_to(tmp_path)) for key, path in parents.items()})
    comparison = command("compare-reproduction", reference=descriptor, candidate=descriptor, mode="reload")
    result = read_json(comparison / "reproduction_diff.json")
    for forward in result["forward"].values():
        assert forward["comparable_returns"] > 0
        assert forward["returns_outside_tolerance"] == forward["changed_top_memberships"] == 0
    assert result["independent_holdout_count"] == 1
    assert main(["compare-reproduction", "--reference", str(descriptor), "--candidate", str(descriptor),
                 "--mode", "retrain", "--output", str(tmp_path / "rejected")]) == 1
    assert not (tmp_path / "rejected").exists()
