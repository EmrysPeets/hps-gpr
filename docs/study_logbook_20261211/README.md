# HPS prompt bump-hunt study logbook

**November 17–December 11, 2026**

Keep the **0.050 spline as the organizer-graded reference** and advance **0.075 for independent validation**. Both spacings are knot intervals in natural-log mass. The frozen challenge runs used the measured 1% donor, a 40.375 MeV fit start, and the same residual GP and signal templates.

| Need | Open |
|---|---|
| Follow the studies in order | [Timeline](TIMELINE.md) |
| Compare the spline, ATLAS-inspired, CMS-inspired, and piecewise methods | [Methods and follow-up study](METHODS.md) |
| Reproduce the frozen challenge scores | [Replay instructions](REPLAY.md) |
| Review the shared-signal sensitivity figures and underlying numbers | [Figure guide](FIGURES.md) |
| Verify the published package | [Source manifest](source_manifest.json) |

## December 11 truth replay

The December 8 data-shaped v2 challenge has 27 injected and 23 background-only spectra. The December 11 truth file reproduced the released 0.050 grade for the archived 40.375 MeV return. The other values below are retrospective scores of the saved fits using that key. The local flag is any signed profile score at least 3. The global flag uses each method's saved scan-rank p-value at most 0.05 over 60–240 MeV. Localization means the fitted peak is within one native signal core width of the injected reconstructed center. [Aggregate replay table](evidence/challenge_v2_replay.csv)

| Frozen method | Localized / 27 at local threshold | Elsewhere / 27 at local threshold | Background flags / 23 at local threshold | Localized / 27 at global threshold | Background flags / 23 at global threshold |
|---|---:|---:|---:|---:|---:|
| Spline 0.050 | 8 | 3 | 4 | 8 | 1 |
| Spline 0.075 | 12 | 1 | 3 | 7 | 0 |
| Spline 0.100 | 11 | 12 | 21 | 11 | 21 |
| Regional simultaneous piecewise | 0 | 4 | 3 | 0 | 1 |
| Corrected sideband-profiled piecewise | 0 | 2 | 1 | 0 | 0 |

All five pointwise limits included the expected injected yield in 27/27 spectra on this challenge. A separate MCv2 study put signal into both the donor and search complement. There, 0.075 improved the median conditional expected limit by a factor of 2.01 over the 67 masses from 60 to 126 MeV. At 78 MeV and twice the reference yield, 0.075 included the injected yield in 40/50 trials and 0.050 in 47/50. Independent checks of interval inclusion and the concentration of 0.075 peaks at 225–229 MeV are priorities before selecting a procedure for observed inference. [Shared-signal evidence](FIGURES.md) · [Follow-up study](METHODS.md)

## Start from a clean checkout

```bash
python3 docs/study_logbook_20261211/verify.py
```

The checkout holds aggregate results, frozen method specifications and scoring code. A keyed replay uses the authorized external key, templates and frozen returns. S3DF fit reproduction also uses the external inputs specified in the method notes. [Replay instructions](REPLAY.md) · [Fit reproduction](METHODS.md)
