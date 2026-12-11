"""Score the five frozen v2 returns against the December 11 key in memory."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

from scoring import score_frames

HERE = Path(__file__).resolve().parent


def checked(data, digest, label):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {label}")
    return data


def read_input(root, entry):
    path = root / entry["path"]
    return checked(path.read_bytes(), entry["sha256"], path.name)


def load_return(root, entry):
    path = root / entry["path"]
    if "zip_sha256" in entry:
        payload = checked(path.read_bytes(), entry["zip_sha256"], path.name)
        with ZipFile(io.BytesIO(payload)) as archive:
            scan = archive.read("scan.csv")
            summary = archive.read("summary.csv")
    else:
        scan = (path / "scan.csv").read_bytes()
        summary = (path / "summary.csv").read_bytes()
    for name, data in (("scan", scan), ("summary", summary)):
        checked(data, entry[f"{name}_sha256"], f"{entry['method']} {name}")
    return pd.read_csv(io.BytesIO(scan)), pd.read_csv(io.BytesIO(summary))


def grade_method(root, entry, truth, centers, widths):
    method = entry["method"]
    scan, summary = load_return(root, entry)
    local = summary.best_local_z.ge(3)
    global_flag = summary.global_p.le(0.05)
    archived = {"local": local, "global": global_flag}[entry["detected_rule"]]
    if not np.array_equal(summary.detected, archived.astype(int)):
        raise ValueError(f"{method} archived decision disagrees with its declared rule")
    # score_frames takes the conventional local decision in its detected column.
    # It scores the independent scan-wide decision from the archived global_p.
    summary = summary.assign(detected=local.astype(int))
    try:
        _, _, metrics = score_frames(scan, summary, truth, centers, widths)
    except Exception as err:
        # A numpy/pandas assertion could contain spectrum-level details.
        raise ValueError(f"{method} input validation failed ({type(err).__name__})") from None
    row = dict(method=method, scan_rows=len(scan), background_spectra=metrics["nulls"],
               injected_spectra=metrics["signals"])
    if (row["scan_rows"], row["background_spectra"], row["injected_spectra"]) != (9050, 23, 27):
        raise ValueError(f"{method} receiver dimensions or key composition differ")
    for prefix, rule in (("local", "local_ge3"), ("global", "rank_p_le_005")):
        result = metrics[rule]
        right = result["signal_flag_localized"]["count"]
        row[f"{prefix}_right"] = right
        row[f"{prefix}_elsewhere"] = result["signal_flag"]["count"] - right
        row[f"{prefix}_background"] = result["null_flag"]["count"]
    row["u90_includes_true_yield"] = metrics["signal_u90_includes_mu"]["count"]
    row["pull_mean"] = format(metrics["mean_injected_pull"], ".6f")
    row["pull_sample_sd"] = format(metrics["sd_injected_pull"], ".6f")
    return row


def check_released_grade(row, source):
    public = list(csv.DictReader(io.StringIO(source.decode("utf-8"))))
    published, = [r for r in public if r["method"] == "standard ratio" and r["actual_start_MeV"] == "40.375"]
    fields = {"injected_spectra": "signal_spectra", "background_spectra": "background_only_spectra",
              "local_right": "detected_right_mass", "local_elsewhere": "detected_elsewhere",
              "local_background": "background_only_local_ge3", "global_background": "background_only_global_p_lt_005",
              "u90_includes_true_yield": "limits_including_true_yield",
              "pull_mean": "pull_mean", "pull_sample_sd": "pull_width"}
    for metric, public_field in fields.items():
        if round(float(row[metric]), 2) != float(published[public_field]):
            raise ValueError(f"Disagreement with the released s050 grade for {metric}")


def replay(root, truth_path):
    manifest = json.loads((HERE / "replay_inputs.json").read_text())
    key = checked(truth_path.read_bytes(), manifest["truth_sha256"], "December 11 truth key")
    truth = pd.read_csv(io.BytesIO(key))
    with np.load(io.BytesIO(read_input(root, manifest["receiver"])), allow_pickle=False) as receiver:
        if receiver["counts"].shape != (50, 422) or not (receiver["counts"].sum(axis=1) == 136231363).all():
            raise ValueError("Receiver grid or exposure differs")
    with np.load(io.BytesIO(read_input(root, manifest["template"])), allow_pickle=False) as template:
        centers = dict(zip(template["mass_MeV"], template["native_core_center_MeV"]))
        widths = dict(zip(template["mass_MeV"], template["native_core_width_MeV"]))
    rows = [grade_method(root, entry, truth, centers, widths)
            for entry in manifest["returns"]]
    baseline, = [r for r in rows if r["method"] == "s050"]
    grade = manifest["organizer_grade"]
    released = (HERE / grade["logbook_path"]).read_bytes()
    check_released_grade(baseline, checked(released, grade["sha256"], "released s050 grade"))
    table = io.StringIO()
    writer = csv.DictWriter(table, fieldnames=list(baseline), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return table.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path, help="Root of the authorized HPS validation archive")
    parser.add_argument("--truth", required=True, type=Path, help="Separately supplied December 11 truth.csv")
    args = parser.parse_args()
    if not __debug__:
        parser.exit(1, "Use the regular Python interpreter so the original scorer's validation assertions run.\n")
    try:
        table = replay(args.archive, args.truth)
        if table != (HERE / "evidence/challenge_v2_replay.csv").read_text():
            raise ValueError("Computed scorecard differs from evidence/challenge_v2_replay.csv")
    except (ValueError, OSError) as err:
        parser.exit(1, f"Replay failed: {err}\n")
    sys.stdout.write(table)


if __name__ == "__main__":
    main()
