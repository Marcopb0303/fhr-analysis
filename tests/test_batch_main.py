import json

import pytest

from analyze import main as entry


def configure(monkeypatch, tmp_path, batch):
    calls = []
    monkeypatch.setattr(entry, "FUNET_MODEL", "funet-v29")
    monkeypatch.setattr(entry, "PROJECT_DIR", str(tmp_path))
    monkeypatch.setattr(entry, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(entry, "DATA_DIR", str(tmp_path / "single"))
    monkeypatch.setattr(entry, "PATIENT", "PT14_3")
    monkeypatch.setattr(entry, "batch_all_patients", batch)
    monkeypatch.setattr(entry, "list_of_patients", ["PT12_2", "PT17"])
    monkeypatch.setattr(entry, "PATIENT_DEMOD", {p: ("2C", (250., 280.)) for p in ("PT12_2", "PT17", "PT14_3")})
    for flag in ("RUN_FUNET", "RUN_NEOSSNET", "RUN_TSLNET", "RUN_DEMODULATION"):
        monkeypatch.setattr(entry, flag, True)
    for name in ("run_funet_pipeline", "run_neossnet_pipeline", "run_tslnet_pipeline", "run_demodulation_pipeline"):
        def runner(patient, window, datadir, _name=name, **kwargs):
            calls.append((_name, patient, window, datadir, kwargs))
        monkeypatch.setattr(entry, name, runner)
    return calls


@pytest.mark.parametrize("batch", [False, True])
def test_comparison_suite(monkeypatch, tmp_path, batch):
    calls = configure(monkeypatch, tmp_path, batch)
    entry.main()
    patients = ["PT12_2", "PT17"] if batch else ["PT14_3"]
    assert len(calls) == 5 * len(patients)
    for patient in patients:
        selected = [call for call in calls if call[1] == patient]
        expected_dir = tmp_path / "data" / patient if batch else tmp_path / "single"
        assert all(call[3] == str(expected_dir) for call in selected)
        assert selected[0][4]["model_name"] == "funet-v29"
        assert len([call for call in selected if call[0] == "run_funet_pipeline"]) == 1
        control, custom = selected[3][4], selected[4][4]
        assert (control["fiber"], control["bandpass_hz"]) == ("1B", (200., 230.))
        assert (custom["fiber"], custom["bandpass_hz"]) == ("2C", (250., 280.))
        assert control["out"] != custom["out"]
    summary = json.loads((tmp_path / ".out/batch_summary.json").read_text())
    assert all(row["status"] == "ok" for row in summary)


def test_failure_continues_other_methods_and_patients(monkeypatch, tmp_path):
    calls = configure(monkeypatch, tmp_path, True)
    def fail(*args, **kwargs):
        raise FileNotFoundError("missing checkpoint")
    monkeypatch.setattr(entry, "run_neossnet_pipeline", fail)
    with pytest.raises(SystemExit) as error:
        entry.main()
    assert error.value.code == 1
    assert len(calls) == 8
    summary = json.loads((tmp_path / ".out/batch_summary.json").read_text())
    assert len(summary) == 10
    assert sum(row["status"] == "failed" for row in summary) == 2


def test_missing_pair_does_not_use_control_as_specialized(monkeypatch, tmp_path):
    calls = configure(monkeypatch, tmp_path, False)
    monkeypatch.setattr(entry, "PATIENT_DEMOD", {})
    with pytest.raises(SystemExit):
        entry.main()
    assert len(calls) == 4
    assert calls[-1][4]["fiber"] == "1B"
    text = (tmp_path / ".out/correlation_table.txt").read_text()
    assert "Specialized pair unset" in text


def test_table_uses_selected_pearson_not_best_corr(tmp_path, capsys):
    from analyze.comparison_table import collect_scores, print_table, comparison_rows
    rows = comparison_rows("funet-v29", "tuned-model-v12", "tslnet-v9", True, True, True, True)
    assert len(rows) == 9
    label = rows[0][0]
    (tmp_path / "hr_metrics.json").write_text(json.dumps({"scores": {
        "raw": {"pearson_r": -0.15, "best_corr": 0.99},
        "corrected": {"pearson_r": 0.78}}}))
    values = collect_scores("PT17", {label: tmp_path}, "raw")
    assert values[label, "PT17"] == -0.15
    assert collect_scores("PT17", {label: tmp_path}, "corrected")[label, "PT17"] == 0.78
    text = print_table(["PT17"], {"PT17": ("1B", (210., 230.))}, rows, values, "raw")
    assert "-0.15" in text and "210-230 Hz" in text and "N/A" in text
