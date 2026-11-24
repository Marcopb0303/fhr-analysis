import json
import traceback
from pathlib import Path

from analyze.demodulation_runner import run_demodulation_pipeline

from analyze.anc import fetal_anc
from analyze.data import FiberData, load_data, windowed, use_fiber, load_no_chest_data
from analyze.evaluate import evaluate, combine_evaluations, plot_evaluation
from analyze.evaluate_v2 import evaluate_v2
from analyze.evaluate_v3 import evaluate_v3
from analyze.filters import abdomen_bp, bp, notch
from analyze.funet_runner import run_funet_pipeline, run_funet_belly_machine, run_funet_no_sot
from analyze.hr import fiber_beats, sot_beats
from analyze.hr.classify import classify_sources
from analyze.hr.detect import v1_beat_detector
from analyze.hr.detect_v2 import v2_beat_detector
from analyze.hr.detect_v3 import v3_beat_detector
from analyze.hr.detect_v7 import v7_beat_detector
from analyze.ica import load_ica_data, prepare_signals, run_ica
from analyze.mlcmed import run_mlcmed
from analyze.mnmf import run_mnmf
from analyze.neossnet import run_neossnet_pipeline, run_neossnet_no_sot, run_neossnet_on_nst, run_neossnet_belly_machine
from analyze.nmcf import run_nmcf
from analyze.palnet_runner import run_palnet_pipeline
from analyze.pipeline import Pipeline
from analyze.plot_hr import plot_hr, plot_peaks
from analyze.sot import load_sot, combine_sot_results
from analyze.tslnet_runner import run_tslnet_pipeline
from analyze.util import run_neossnet
from analyze.constants import PROJECT_DIR, FETAL_ACOUSTIC_BAND_HZ, BROADBAND_FILTER_HZ, POWERLINE_NOTCH_HZ

# PATIENT = "fiber-vertical"
# PATIENT = "fiber-horizontal"
# PATIENT = "PT12_2"
# PATIENT = "Patient 7"
# PATIENT = "patient8-session1"
PATIENT = "PT14_3"
# PATIENT = "band_durgan_1"
# WINDOW = 0, 340
WINDOW = 0, 4*60
# WINDOW = 0, 30
# WINDOW = 10, 1810
# WINDOW = 220, 340
# WINDOW = 60, 70
# WINDOW = 10, 310
# WINDOW = 125, 170
# WINDOW = 0, 40
# WINDOW = 0, 20
DATA_ROOT = Path(PROJECT_DIR) / "Banner_data/Banner_test_20251220"
DATA_DIR = str(DATA_ROOT / PATIENT)

# False runs PATIENT; True runs each quoted patient ID below, using WINDOW.
batch_all_patients = True
list_of_patients = ["PT12_2", "PT17", "PT18_2" , "PT18_3" , "PT19_1", "PT20", "PT21", "PT22_1", "PT22_2","PT23" ]
FUNET_MODEL = "funet-v74"  # Choose "funet-v29" or "funet-v74"; run one version.
FUNET_FIBERS = ["1B", "2A", "2B"]
RUN_FUNET = True
RUN_NEOSSNET = True
RUN_TSLNET = True
TABLE_REFERENCE = "raw"  # "raw" or "corrected"; plot Pearson R, without lag search.

# Carrier demodulation uses the same patient/window and HR reports as FUNet.
RUN_DEMODULATION = True
# Missing entries are reported as unavailable, never replaced with the control.
PATIENT_DEMOD = {
    "PT17": ("1B", (210.0, 230.0)),
    "PT18_2": ("2D", (195.0, 215.0)),
    "PT18_3": ("2B", (180.0, 190.0)),
    "PT19_1": ("2C", (220.0, 240.0)),
    "PT20": ("2B", (205.0, 230.0)),
    "PT21": ("2C", (195.0, 225.0)),
    "PT22_1": ("2D", (200.0, 230.0)),
    "PT22_2": ("2D", (200.0, 230.0)),
    "PT23": ("1B", (200.0, 230.0)),
}
DEMOD_LOWPASS_HZ = 25.0


def ica():
    out = f"{PROJECT_DIR}.out/{PATIENT}/ica"

    Path(out).mkdir(parents=True, exist_ok=True)

    ica_sot_pipe = Pipeline([
        load_sot(),
        windowed(WINDOW[0], WINDOW[1]),
        sot_beats(v2_beat_detector, Path(out)),
    ], f"{out}/.cache_sot")
    ica_sot = ica_sot_pipe.process(DATA_DIR)

    ica_pipe = Pipeline([
        load_ica_data(WINDOW[0], WINDOW[1]),
        prepare_signals(),
        run_ica(),
        abdomen_bp(*FETAL_ACOUSTIC_BAND_HZ, "butter"),
        classify_sources(out),
        fetal_anc(),
        fiber_beats(v1_beat_detector, Path(out)),
        evaluate(ica_sot, out),
    ], f"{out}/.cache")

    ica_output = ica_pipe.process(DATA_DIR)
    print(f"ICA — Fetal: {ica_output.fetal.n_correct}/{ica_output.fetal.n_ref} "
          f"({ica_output.fetal.recall:.1%}) F1={ica_output.fetal.f1:.2f}")


def run_mlcmed_pipeline():
    step = 20

    evaluations = []
    sots = []
    out = f"{PROJECT_DIR}.out/{PATIENT}/mclmed"

    for window in range(WINDOW[0], WINDOW[1], step):
        patient_out_path = f"{out}/w_{window}"
        Path(patient_out_path).mkdir(parents=True, exist_ok=True)

        sot_pipe = Pipeline([
            load_sot(),
            windowed(window, window + step),
            sot_beats(v2_beat_detector, Path(patient_out_path)),
        ], f"{out}/sot_cache/w_{window}/s_{step}")
        sot = sot_pipe.process(DATA_DIR)
        sots.append(sot)

        # Patient 13
        pipe = Pipeline([
            load_data,
            windowed(window, window + step),
            FiberData.apply(bp(*BROADBAND_FILTER_HZ, "butter")),
            FiberData.apply(notch(POWERLINE_NOTCH_HZ)),
            # FiberData.apply_abdomen(emd(the_emd, [1, 2, 3, 4, 5, 6, 7, 8])),
            run_mlcmed(patient_out_path),
            abdomen_bp(*FETAL_ACOUSTIC_BAND_HZ, "butter"),
            # wavelet_denoise(threshold_scale=1.0),
            classify_sources(patient_out_path),
            fetal_anc(),
            fiber_beats(v1_beat_detector, Path(patient_out_path)),
            evaluate(sot, patient_out_path),
        ], f"{out}/w_{window}")

        evaluations.append(pipe.process(DATA_DIR))

    evaluation = combine_evaluations(evaluations)
    sot = combine_sot_results(sots)
    plot_evaluation(evaluation, sot, Path(out))

    print("---- Overall ----")
    print(f"Correct: {evaluation.fetal.n_correct / evaluation.fetal.n_ref:.1%}")


def run_nmcf_pipeline():
    out = f"{PROJECT_DIR}.out/{PATIENT}/scbss_2015"
    Path(out).mkdir(parents=True, exist_ok=True)

    sot_pipe = Pipeline([
        load_sot(),
        windowed(WINDOW[0], WINDOW[1]),
        sot_beats(v2_beat_detector, Path(out)),
    ], f"{out}/sot")
    sot = sot_pipe.process(DATA_DIR)

    ica_pipe = Pipeline([
        load_data,
        windowed(WINDOW[0], WINDOW[1]),
        FiberData.apply(bp(*BROADBAND_FILTER_HZ, "butter")),
        FiberData.apply(notch(POWERLINE_NOTCH_HZ)),
        use_fiber("2B"),
        run_nmcf,
        classify_sources(out),
        fiber_beats(v3_beat_detector, Path(out)),
        evaluate(sot, out),
    ], f"{out}/cache")

    ica_pipe.process(DATA_DIR)


def run_mnmf_pipeline():
    out = f"{PROJECT_DIR}.out/{PATIENT}/mnmf"
    Path(out).mkdir(parents=True, exist_ok=True)

    # Full (un-windowed) SOT: evaluate_v2 uses it for a wide initial-lag search
    # and only scores inside the fiber analysis window.
    sot_pipe = Pipeline([
        load_sot(),
        sot_beats(v2_beat_detector, Path(out)),
    ], f"{out}/sot")
    sot = sot_pipe.process(DATA_DIR)

    # Multichannel NMF over all abdomen fibers (the I mixture channels), then the
    # standard tail: pick the fetal source, detect its beats with v2, score v2.
    mnmf_pipe = Pipeline([
        load_data,
        windowed(WINDOW[0], WINDOW[1]),
        FiberData.apply(bp(*BROADBAND_FILTER_HZ, "butter")),
        FiberData.apply(notch(POWERLINE_NOTCH_HZ)),
        run_mnmf(out),
        classify_sources(out),
        fiber_beats(v2_beat_detector, Path(out)),
        evaluate_v2(sot, Path(out)),
    ], f"{out}/cache")

    mnmf_pipe.process(DATA_DIR)


def run_raw_bandpass():
    out = Path(f"{PROJECT_DIR}.out/{PATIENT}/raw_bandpass_190_220")
    out.mkdir(parents=True, exist_ok=True)

    # eval_v2 gets the FULL SOT (wider initial-lag search); plot_hr gets a
    # windowed SOT so the HR comparison stays within the analysis window.
    sot_pipe = Pipeline([
        load_sot(),
        windowed(WINDOW[0], WINDOW[1]),
        sot_beats(v7_beat_detector, Path(out)),
    ], f"{out}/sot")
    sot = sot_pipe.process(DATA_DIR)

    band_pipe = Pipeline([
        load_data,
        windowed(WINDOW[0], WINDOW[1]),
        FiberData.apply(bp(*FETAL_ACOUSTIC_BAND_HZ, "butter")),
        use_fiber("1B"),
        fiber_beats(v7_beat_detector, Path(out)),
        plot_hr(sot.window(WINDOW[0], WINDOW[1]), out),
        evaluate_v3(sot, out),
    ], f"{out}/cache")

    band_pipe.process(DATA_DIR)


def run_raw_bandpass_no_sot():
    out = f"{PROJECT_DIR}.out/{PATIENT}/raw_bandpass_190_220"
    Path(out).mkdir(parents=True, exist_ok=True)

    band_pipe = Pipeline([
        load_no_chest_data,
        windowed(WINDOW[0], WINDOW[1]),
        FiberData.apply_abdomen(bp(*FETAL_ACOUSTIC_BAND_HZ, "butter")),
        use_fiber("2C"),
        fiber_beats(v2_beat_detector, Path(out)),
        plot_peaks(Path(out)),
        plot_hr(None, out),
    ], f"{out}/cache")

    band_pipe.process(DATA_DIR)


# For peak detection:
# - Envelope:
# - 50% energy on either side
#
# Scoring:
# - Step function instead of impulse train

# Try larger NST (SOT) window so that if lag is large, you can adjust into open space
# ^^ Use step/sigmoid for scoring > better xcorr

# To Try for models:
# - larger window size for ssnet
# - no energy snapping
# - mark both s1 / s2 on impulses

def main():
    """Run the same comparison suite for one patient or the configured list."""
    patients = list_of_patients if batch_all_patients else [PATIENT]
    if not patients:
        raise ValueError("list_of_patients must not be empty in batch mode")
    if TABLE_REFERENCE not in ("raw", "corrected"):
        raise ValueError("TABLE_REFERENCE must be raw or corrected")
    from analyze.comparison_table import comparison_rows, collect_scores, print_table
    from analyze.constants import FETAL_MODEL, TSLNET_MODEL
    rows = comparison_rows(FUNET_MODEL, FETAL_MODEL, TSLNET_MODEL,
                           RUN_FUNET, RUN_NEOSSNET, RUN_TSLNET, RUN_DEMODULATION)
    scores = {}
    summary = []
    summary_path = Path(PROJECT_DIR) / ".out" / "batch_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    for patient in patients:
        datadir = str(DATA_ROOT / patient) if batch_all_patients else DATA_DIR
        jobs = []
        if RUN_FUNET:
            jobs.append((FUNET_MODEL, run_funet_pipeline, dict(
                fibers=FUNET_FIBERS, model_name=FUNET_MODEL)))
        if RUN_NEOSSNET:
            jobs.append(("neossnet", run_neossnet_pipeline, {}))
        if RUN_TSLNET:
            jobs.append(("tslnet", run_tslnet_pipeline, {}))
        if RUN_DEMODULATION:
            # Each configuration produces bandpass_control, envelope_aware,
            # and non_aware using the same plotting and evaluation functions.
            for name, fiber, band in (
                ("control_1B_200_230", "1B", (200.0, 230.0)),
                ("custom", *PATIENT_DEMOD.get(patient, (None, None))),
            ):
                jobs.append((name, run_demodulation_pipeline, dict(
                    fiber=fiber, bandpass_hz=band, baseband_hz=DEMOD_LOWPASS_HZ,
                    out=Path(PROJECT_DIR) / ".out" / patient / "demodulation" / name)))
        for name, runner, kwargs in jobs:
            record = dict(patient=patient, method=name, window=list(WINDOW))
            print(f"\n=== {patient}: {name} ===", flush=True)
            try:
                if name == "custom" and kwargs["fiber"] is None:
                    raise ValueError(f"Add {patient!r} to PATIENT_DEMOD with its specialized fiber/band")
                # Remove only old metric files for this job so failed/partial runs
                # cannot appear in the table as successful previous results.
                destinations = {label: Path(PROJECT_DIR) / ".out" / patient / relative
                                for label, job, relative in rows if job == name}
                for directory in destinations.values():
                    (directory / "hr_metrics.json").unlink(missing_ok=True)
                runner(patient, WINDOW, datadir, **kwargs)
                scores.update(collect_scores(patient, destinations, TABLE_REFERENCE))
                record["status"] = "ok"
            except Exception as error:
                record.update(status="failed", error=f"{type(error).__name__}: {error}")
                traceback.print_exc()
            summary.append(record)
            summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    table_text = print_table(patients, PATIENT_DEMOD, rows, scores, TABLE_REFERENCE)
    (summary_path.parent / "correlation_table.txt").write_text(table_text + "\n")
    failed = sum(row["status"] == "failed" for row in summary)
    print(f"Completed {len(summary)} runs; {failed} failed. Summary: {summary_path}")
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
