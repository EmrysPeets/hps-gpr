# Organizer grade for the 0.075 spline

The organizer graded **0.075 as the best return submitted so far** on `challenge50_data_10pct_v2`. It is the current leading candidate for independent validation. The December 9 **0.050** spline is the comparison reference. This is a retrospective comparison on an already-scored set of 27 injected and 23 background-only spectra.

The organizer verified the checksums, challenge input identity and truth commitment. The archived 0.075 return froze on December 10 at 22:55 UTC. Both fits used the detector-MC continuum corrected by the measured 1% data/MC ratio, the 40.375 MeV fit start, the fixed residual GP, and scan-wide ranks against 40 fresh reference spectra. The knot intervals are in natural-log mass.

| Organizer metric | 0.050 reference | 0.075 |
|---|---:|---:|
| Pointwise limits including the true yield | 27/27 | 27/27 |
| Pull mean ± sample width at the injected mass | +0.33 ± 0.91 | +0.35 ± 1.02 |
| Best peak at the injection, without a detection threshold | 9/27 | 14/27 |
| Detections at the right mass / elsewhere at local Z ≥ 3 | 8 / 3 | 12 / 1 |
| Backgrounds flagged at local Z ≥ 3 | 4/23 | 3/23 |
| Backgrounds with global p < 0.05 | 1/23 | 0/23 |
| Median yield error divided by ideal σₐ | 3.5× | 2.6× |

The ideal yield error σₐ for each injection is its generating mean yield divided by the injected `z_stat`. The ratio uses the fitted error at the true pole and takes the median across the 27 injections. [Machine-readable grade](evidence/organizer_v2_spline_grade.csv) · [Independent replay of the frozen returns](REPLAY.md)

## What changed in the spectrum

- The stiffer spline reduced the imprint of the measured 1% donor dip at 135 MeV. The mean local Z on backgrounds fell from +2.1 to +1.3 there, and the new return had zero background flags at that peak.
- The median normalized yield error fell by about 25%. The organizer counted 8/10 correct detections for injected spectra with `z_stat` above 8 and 3/8 in the 4–8 band.
- The 225–230 MeV feature persists where the 1% donor runs low relative to the 10% spectrum. The 0.075 background mean local Z is about +2.2 at 228 MeV. Two of the three local background flags peak at 229 MeV and the third at 165 MeV. The high-mass feature was already near +2.0 in the 0.050 return and is now the main false-peak region.

The organizer judged the yield-error reduction and the 135 MeV improvement to be the clearest changes. The detection and false-flag differences involve a few spectra. The independent shared-signal tests of 78 MeV interval inclusion and a fresh check of the high-mass feature remain the next validation priorities. [Follow-up study](METHODS.md#next-sol-study)

Source · Organizer grade report supplied by Emrys Peets for this logbook update. The report provides the aggregate grade, diagnostics and interpretation above.
