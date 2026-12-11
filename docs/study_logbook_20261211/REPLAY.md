# December 11 keyed replay of the v2 bump hunt

The five frozen returns describe the same 50 organizer spectra, with 27 injections and 23 backgrounds. The December 11 key allows the December 10 aggregate flag counts to be broken down by truth. The replay reproduced the released 0.050 spline grade. Its 0.075 row agrees with the later organizer grade on the detection counts, interval inclusion and rounded pulls reported in both. The organizer also reported threshold-free localization, normalized yield errors and background features by mass. [Five-method scorecard](evidence/challenge_v2_replay.csv) · [Organizer's two-spline comparison](ORGANIZER_GRADE.md)

| Frozen return | Local right / elsewhere / background | Global right / elsewhere / background | Limits including true yield | Pull mean / sample SD |
| --- | ---: | ---: | ---: | ---: |
| 0.050 spline | 8 / 3 / 4 | 8 / 2 / 1 | 27/27 | +0.326 / 0.907 |
| 0.075 spline | 12 / 1 / 3 | 7 / 1 / 0 | 27/27 | +0.354 / 1.019 |
| 0.100 spline | 11 / 12 / 21 | 11 / 12 / 21 | 27/27 | +0.222 / 0.884 |
| Regional simultaneous piecewise GP | 0 / 4 / 3 | 0 / 3 / 1 | 27/27 | −0.005 / 0.851 |
| Corrected sideband-profiled piecewise | 0 / 2 / 1 | 0 / 2 / 0 | 27/27 | +0.037 / 0.713 |

At the local threshold the 0.075 spline recovered four more injections at the correct location than the 0.050 reference. At the global threshold 0.075 had one fewer correct detection and one fewer background flag. All five intervals included the injected yield for these 27 examples. Population coverage and performance on new receivers require independent calibration. [Historical procedures and evidence](METHODS.md)

## Scoring convention

Each method contributes 9,050 frozen mass fits, with 50 summaries and 181 integer hypotheses from 60 through 240 MeV. Local denotes a maximum signed profile root of at least +3. Global denotes that method’s frozen scan-wide p-value at most 0.05. The primary corrected piecewise return stores its global decision in the detected column. The replay checks the archived decision convention for every method and evaluates both thresholds independently.

Right counts a flagged injection whose maximizing hypothesis has a native reconstructed template center within one injected core width of the true template center. Elsewhere counts the remaining flagged injections. Background counts flagged background-only spectra. The pull uses the signed fit at the *injected mass*, subtracts the generating mean yield `mu_sig` and divides by the fitted uncertainty. The width uses the sample standard deviation across the 27 injections. The inclusion count compares each pointwise 90% CLs endpoint at the injected mass with `mu_sig`. [Scoring functions](scoring.py)

## Run from a clean checkout

For a review using the committed materials alone, run the public verifier from the repository root.

```sh
python3 docs/study_logbook_20261211/verify.py
```

For a keyed replay, point `HPS_ARCHIVE` at the separately available December HPS-GPR validation archive, with the directory layout given in the manifest. Point `HPS_V2_TRUTH` at the December 11 organizer key. Both are external inputs. The script uses NumPy, pandas and SciPy. The tested environment ran Python 3.9.6, NumPy 2.0.2, pandas 2.3.3 and SciPy 1.13.1. [Required archive paths and SHA-256 digests](replay_inputs.json)

```sh
python3 -B docs/study_logbook_20261211/replay.py \
  --archive "${HPS_ARCHIVE:?Set HPS_ARCHIVE to the HPS validation archive root}" \
  --truth "${HPS_V2_TRUTH:?Set HPS_V2_TRUTH to the December 11 truth.csv}"
```

The script verifies the key, receiver, native templates, original baseline grade and ten scorer tables by SHA-256. It also verifies the 0.050 ZIP and reads its top-level scan and summary in memory. The included historical scoring functions check complete unique toy–mass grids, fit status, positive errors, matching scan maxima and agreement of the injected template locations and widths. The replay checks the original baseline grade and the later two-spline comparison, including threshold-free localization and the normalized yield-error ratios. It prints the five-method aggregate CSV on success. Digest or scoring mismatches exit nonzero. [Replay implementation](replay.py) · [Original baseline grade](evidence/timeline/v2_organizer_baseline.csv) · [Later organizer comparison](evidence/organizer_v2_spline_grade.csv)
