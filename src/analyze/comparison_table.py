"""Collect the shared plot Pearson R, with no lag optimization or stale results."""
import json
import math

from prettytable import PrettyTable


def comparison_rows(funet, neossnet, tslnet, run_funet, run_neossnet, run_tslnet, run_demod):
    rows = []
    if run_demod:
        for branch, label in (("non_aware", "Envelope-non-aware demodulated"),
                              ("envelope_aware", "Envelope-aware demodulated"),
                              ("bandpass_control", "Bandpass")):
            for config, suffix in (("custom", "specialized"),
                                   ("control_1B_200_230", "control 1B, 200-230 Hz")):
                rows.append((f"{label} ({suffix})", config,
                             f"demodulation/{config}/{branch}"))
    for enabled, label, job in ((run_funet, funet, funet),
                                (run_neossnet, f"NeoSSNet {neossnet}", "neossnet"),
                                (run_tslnet, tslnet, "tslnet")):
        if enabled:
            rows.append((label, job, job))
    return rows


def collect_scores(patient, destinations, reference):
    values = {}
    for label, directory in destinations.items():
        path = directory / "hr_metrics.json"
        if path.is_file():
            value = json.loads(path.read_text())["scores"][reference]["pearson_r"]
            if isinstance(value, (int, float)) and math.isfinite(value):
                values[label, patient] = value
    return values


def print_table(patients, pairs, rows, scores, reference):
    headers = ["Pipeline"]
    for patient in patients:
        if patient in pairs:
            fiber, (low, high) = pairs[patient]
            headers.append(f"{patient}: {fiber}, {low:g}-{high:g} Hz")
        else:
            headers.append(f"{patient}: Specialized pair unset")
    table = PrettyTable(headers)
    table.align["Pipeline"] = "l"
    for label, _, _ in rows:
        table.add_row([label] + [f"{scores[label, patient]:.2f}"
                                if (label, patient) in scores else "N/A"
                                for patient in patients])
    text = (f"Pearson R ({reference} reference; shared HR plot computation, no lag search)\n"
            "Headers show specialized pairs; control always uses 1B, 200-230 Hz.\n"
            "N/A = missing configuration, failed run, or undefined/unavailable correlation.\n"
            + str(table))
    print(text)
    return text
