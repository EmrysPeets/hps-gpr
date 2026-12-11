"""Verify the public logbook, without access to the challenge inputs."""

import csv
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

PACKAGE = Path(__file__).resolve().parent
REPO = PACKAGE.parents[1]
MANIFEST = PACKAGE / "source_manifest.json"
MARKDOWN_LINK = re.compile(r"\]\((?:<([^>]+)>|([^\s)]+))")
REPLAY_COUNTS = {
    "s050": (8, 3, 4, 8, 2, 1),
    "s075": (12, 1, 3, 7, 1, 0),
    "s100": (11, 12, 21, 11, 12, 21),
    "piecewise_u": (0, 4, 3, 0, 3, 1),
    "piecewise_profile": (0, 2, 1, 0, 2, 0),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(name):
    with (PACKAGE / "evidence" / name).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def verify_manifest():
    entries = json.loads(MANIFEST.read_text(encoding="utf-8"))["files"]
    inventory = {path.relative_to(PACKAGE).as_posix() for path in PACKAGE.rglob("*")
                 if path.is_file() and path != MANIFEST and "__pycache__" not in path.parts}
    expected = set(entries)
    require(inventory == expected,
            f"Unlisted files: {sorted(inventory - expected)}. Missing files: {sorted(expected - inventory)}.")
    for name, entry in entries.items():
        actual = hashlib.sha256((PACKAGE / name).read_bytes()).hexdigest()
        require(actual == entry["sha256"], f"Checksum mismatch: {name}")
    return len(entries)


def verify_links():
    for path in PACKAGE.rglob("*.md"):
        for match in MARKDOWN_LINK.finditer(path.read_text(encoding="utf-8")):
            link = urlsplit(match.group(1) or match.group(2))
            if link.scheme or link.netloc or not link.path:
                continue
            target = (path.parent / unquote(link.path)).resolve()
            require(REPO in target.parents and target.exists(),
                    f"Broken or external relative link in {path.name}: {link.path}")
    entry_points = {
        REPO / "README.md": "docs/study_logbook_20261211/README.md",
        REPO / "docs/STUDY_INDEX.md": "study_logbook_20261211/README.md",
    }
    for path, link in entry_points.items():
        require(f"]({link})" in path.read_text(encoding="utf-8"), f"Logbook link missing in {path.name}")


def verify_aggregate_results():
    scores = rows("challenge_v2_replay.csv")
    require(len(scores) == len(REPLAY_COUNTS), "Unexpected number of replay methods")
    require({row["method"] for row in scores} == set(REPLAY_COUNTS), "Unexpected replay methods")
    count_fields = ("local_right", "local_elsewhere", "local_background",
                    "global_right", "global_elsewhere", "global_background")
    for row in scores:
        method = row["method"]
        require(tuple(int(row[field]) for field in count_fields) == REPLAY_COUNTS[method],
                f"Published flags differ for {method}")
        require(tuple(int(row[field]) for field in
                      ("scan_rows", "injected_spectra", "background_spectra",
                       "u90_includes_true_yield")) == (9050, 27, 23, 27),
                f"Unexpected scan or injection counts for {method}")

    expected = next(row for row in rows("methods/spline_expected_ratios.csv")
                    if (row["quantity"], row["arm"], row["region"])
                    == ("shared_expected_u90", "s075", "hump_60_126"))
    require((int(expected["n"]), round(1 / float(expected["median_ratio_to_s050"]), 2))
            == (67, 2.01), "Shared-signal expected-limit ratio differs")
    coverage = {row["arm"]: (int(row["true_strength_inside_inverted_limit"]), int(row["n_held_out"]))
                for row in rows("methods/spline_interval_inclusion.csv")
                if row["mass_MeV"] == "78" and float(row["multiple"]) == 2.0}
    require(coverage.get("s050") == (47, 50) and coverage.get("s075") == (40, 50),
            "78 MeV inclusion counts differ")
    peak_count = sum(int(row["peaks"]) for row in rows("methods/spline_peak_counts.csv")
                     if row["arm"] == "s075" and row["subset"] == "all"
                     and 225 <= int(row["mass_MeV"]) <= 229)
    require(peak_count == 16, "High-mass peak count differs")


def main():
    try:
        total = verify_manifest()
        verify_links()
        verify_aggregate_results()
    except (OSError, TypeError, ValueError, KeyError, StopIteration) as error:
        raise SystemExit(f"Logbook verification failed: {error}") from None
    print(f"Verified {total} file digests, local links, and aggregate challenge and spline results.")


if __name__ == "__main__":
    main()
