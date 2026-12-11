# Dated study records

The excerpts below come from the identified local study releases. The paths are relative to the original HPS-GPR study workspace. Each SHA-256 identifies the complete source file from which the excerpt was taken. The separate CSVs preserve aggregate results for lookup.

## November 17 challenge definition

Source · `output/bump_challenge_criteria_20261117/README.txt` · SHA-256 `5324ff98c373ed6becfd186ae2718d5f4508b7c5fe171145d4be1799669448ec`

> Main test: Option A, upper-limit retention plus null-limit sensitivity. The appendix "Alternative challenge metrics" preserves Option B (yield recovery) and Option C (blind identification) for later review; neither is an extra passing requirement for this proposed main test. The primary proposal uses positive-yield retention plus a null-limit sensitivity guard. An individual U90 below the true generating mean is a non-retaining trial; its ensemble frequency is the relevant calibration question. The optional 88% floor is a proposed practical tolerance, not a redefinition of nominal 90% coverage. 1,000 trials/cell can screen failures but is frequently inconclusive for tight simultaneous certification. All thresholds await agreement before final generation.

> The first appendix section now addresses a wrong-location highest peak. It proposes archiving up to five distinct positive local maxima, compared through nested K=1,3,5 lists. Candidate centers are separated by a proposed 2*max(native core widths); truth matching after submission uses one injected core width. Freeze both on independent development before final truth. Separate shortlist recall R_K, thresholded correct-location recovery D_K, and accidental null association F_K.

## November 18 pilot

Source · `blind50_20261118/delivery/README.md` · SHA-256 `ee64ae900c1ecaeea97a0409fb7cb03a455c015b49a653f65d269524fd729196`

> **Primary challenge**. Use `primary_60_240/scan.csv` and `primary_60_240/summary.csv` together for Emrys's stated search region. There are 181 integer pole-mass hypotheses per spectrum and 9,050 requested rows. The top-level `scan.csv` supplies all 9,550 requested mass fits, including the ten extra points per toy. Top-level `summary.csv` gives the primary 60–240 peak and corresponding global p-value. For a scorer enforcing the producer's 60–250 README literally, the matched pair `readme_60_250/scan.csv` and `readme_60_250/summary.csv` uses all 191 masses in both observed and null maxima.

> **Frozen primary return.** `PRIMARY_COMMITMENT.json` records the checksums of the scorer CSVs after the independent numerical audit and before collection of the secondary 1,000-scan reference. All 9,050 primary and 500 supplemental mass fits succeeded. In the primary domain, 23 of 50 spectra cross the pilot threshold.

## November 19 empirical calibration

Source · `output/pdf/bump_challenge_empirical_null_20261119/validation_gate.json` · SHA-256 `037242151a595cfd4aed1ee7226db51844cc47e411fdbc2d06d5e1638a25035c`

Selected fields from the validation gate.

```json
{
  "gates": {
    "numerical": true,
    "null_mean": true,
    "null_width": true,
    "signal_retention": true,
    "signal_response": true
  },
  "retained50_minmax": [
    38,
    50
  ],
  "confirmed_response_minmax": [
    0.9901285753470677,
    1.0088697607227122
  ],
  "interpretation": "Compatibility at available control precision; not uniform90percent coverage or independent discovery calibration."
}
```

## November 20 background transfer

Source · `study_results/bump_challenge_20261120/README.md` · SHA-256 `7689b2dee7a499f92885385f7850cb01b75c94cc8508d7faeeea47dcd97e35c5`

> Keep the remaining 2021 data blinded. On the 50 reserved toy controls, tuning the GP improved masked-window predictions for both methods. The control-mean procedure gave a median paired upper-limit ratio of 0.699 relative to the polynomial. Pooling all 100 controls selected the same four kernel settings. The high-mass control-mean fit admitted substantially different variance and length settings with nearly equal prediction scores.

> Two stress tests used fixed background curves fitted previously to the open 2021 sample. When these curves generated the pseudoexperiments, the control-mean upper limit retained 0 of 100 known injections at each of 60, 80, 120, and 180 MeV for both curves. At 230 MeV it retained 2 and 34 of 100. The polynomial retained 88 to 100 of 100 over the same ten tests. On the rise/fall curve at 60 MeV, the control-mean sideband prediction overshot the true count in the signal window by 2.41%. The degree-15 prediction was 0.12% low. The HPS-GPR and statistical reviews favor the polynomial for independent validation at multiple injection strengths and background shapes before data release.

## November 23 matched calibration

Source · `study_results/analyzer_matched_20261123/README.md` · SHA-256 `8c1b55403757a9445851bb2b3471f60ed53ea6c06a309354689abf2331c63c74`

> The 100 supplied backgrounds come from `analyzer_matched` in the `null100_datashape` archive. The generator was checked against the data for closer shape agreement. Every spectrum has 141,304,203 entries on the same 422-bin grid. The only observed spectrum is the already-open 2021 10% sample. Both procedures scan 60–240 MeV in 1 MeV steps.

> The primary fit uses 50 supplied spectra for training and 50 disjoint spectra for its reference. The reciprocal fit exchanges the two sets. Together these fits provide one out-of-training scan for each of the 100 supplied spectra. The full calibration uses all 100 for training and a separate set of 100 fixed-total multinomial draws for bands. The latter comparison is conditional on the fitted average MC shape.

## November 23 sideband and smoothing fits

Source · `study_results/matched_sideband_20261123/README.md` · SHA-256 `515938555d600a4d367370e76d14bf793ff38c91ec93497f2e28990796d99783`

> The binwise mean comes from the corrected `analyzer_matched` MC. Each spectrum fits its normalization, residual GP variance and length using only its own sidebands, separately at each integer signal mass from 60 to 240 MeV. Paired injections and nulls in the training set determine the response and offset at each mass. The central count likelihood profiles the allowed background while conditioning on the selected kernel. The empirical template for the signal and its tails is the organizer's unscaled `native_mc` template. All 181 probability vectors, flow probabilities and masks were verified.

> - `smoothing` repeats the three experiments with a nine-bin cubic smoother on the log training mean. It propagates the finite-mean covariance through the smoother and renormalization, and repeats kernel selection and response calibration after injection.

## November 23 frozen smoothed mean

Source · `study_results/frozen_smoothed_20261123/README.md` · SHA-256 `38351f4123a517cb6f970a8af0827669427c786295d08c60e0159fc3b30ba406`

> We calibrated on the corrected 100 background-only spectra in `analyzer_matched`, using native MC resolution and 181 integer masses from 60 through 240 MeV. The 50/50 calibration reserves half the supplied spectra. The 100-training calibration uses 100 separately drawn fixed-total replicas from the unsmoothed binwise training mean as its conditional reference. Both matched calibrations selected zero residual GP variance.

## November 23 pilot truth score

Source · `output/pdf/bump_challenge_truth_score_20261123.pdf` · page 1 · SHA-256 `6cb4cde8be2c598cf75ff07df9035562e5caf01f42ebbd427960116b67135b9e`

> The organizer’s truth table for the 23 November frozen smoothed-mean submission identifies 27 injected spectra and 23 background-only spectra. The highest peak of the sensitivity-normalized upper limit localized 23 of 27 injections. Keeping the three highest distinct peaks recovered 25 of 27 (92.6%). On the raw event-count scale the top three recovered 16 of 27 (59.3%).

> The first three columns and the limit use the fit trained on all 100 controls. The predeclared scan-wide screen uses a second fit with 50 training controls and 50 held out. It flagged 13/27 injections (48.1%) and 0/23 background spectra.

The “All injections” row on page 1 gives 22/27 for the final column, “Limit retains yield”.

## November 24–25 combined and projected search

Source · `output/pdf/yield_projections_20261125/README.md` · SHA-256 `fbd78ecee3f5b6d6c7189ca63e8ed01a80a4af3ccc6a5ad8b15f40bb1288cd35`

> This study combines the full 2015 and 2016 spectra and the 10% 2021 Dataset in a pointwise profile likelihood with a common physical squared kinetic mixing. It also refits the nominal background at full 2021 exposure and computes the expected reach of full 2021 alone and in combination. The projected 2021 sample replaces the 10% contribution. All numerical inputs represent 2015, 2016 or 2021.

> The joint fit has one common signal strength and separate run-specific background nuisances. The signal template and the selected-event conversion are evaluated at each mass and run. The 2015 scan contributes at 20–81 MeV, the 2016 scan at 50–175 MeV and the native-MC 2021 scan at 60–240 MeV. At 93 MeV the two contributing years are 2016 and 2021. All three runs contribute at 60–81 MeV. Local probabilities are one-sided asymptotic fixed-mass values. Eight of 400 nominal whole-spectrum scans had a maximum at least as large as the measured peak at 93 MeV. The finite-simulation rank is 9/401 (0.0224), with a binomial 95% interval of 0.0087–0.0390 for the nominal generator tail.

## November 25 four-run extension

Source · `output/pdf/yale_yield_extension_20261125/README.md` · SHA-256 `28a3bc7af49375374c7a5c60f8d9b1d92067c591714a95c6e763f062278db678`

> The application curve is the median-asymptotic, pointwise 90% CLs upper limit on minimal-visible kinetic mixing squared for full 2015, 2016, 2019 and 2021 exposures. Each mass has one signal strength shared by all available runs. Each run retains its own background covariance and nuisance parameters. The planned 2019 and 2021 channels use background-only Asimov counts. No hidden experimental sample was used.

## November 27 challenge 2 and November 30 checks

Source · `study_results/analyzer_challenge_2_20261127/analysis_note.txt` · SHA-256 `61ab723b971c359512f12fa3b4f53693b48a9a63dc3b6a3441405ad32cbd6ad3`

> HPS blind bump challenge 2 | Analysis version 1.0 | 27 November 2026

> This return applies the frozen, signed-yield-selected 2021 10% procedure from the November 24–25 committee release to toys 0–49. The 100 spectra in analyzer_matched determine the smoothed background reference and the mass-dependent offset and signal response. The residual Gaussian process has C=1e-5 and length 0.28 in natural log mass. The 2021 native-MC templates retain their total normalization including flow outside the histogram. The scan uses all 181 integer masses from 60 through 240 MeV.

> Table 5 on page 22 lists the primary yield-selected fit's peak mass, one-sided local p-value and both 5% flags for every toy. A local flag means that at least one of the 181 masses has p0<=0.05. This flags 41 of 50 spectra, including all 18 that pass the prespecified scan-wide screen. Among the 400 nominal background-only reference spectra, 357 also crossed this local threshold somewhere in the scan. The detected field in summary.csv records the scan-wide decision.

## November 30 exposure transfer

Source · `study_results/yield_transfer_20261130/report/headline_results.tex` · SHA-256 `5e588db2457b770c5e4790953f52e32c910b551e2b41149ce4101def2dace567`

> The transferred calibration flags \textbf{28 of 50 blind spectra} at the prespecified 5\% scan-wide threshold. The direct 10\% calibration flags 27. In an independent check on 100 background-only spectra at 10\% exposure, the transferred fit flags 4. Paired additions recover 98.7--99.8\% of the injected yield on average, while the 94-MeV limit retains the stronger injection in 84/100 trials.

> On the observed 2021 good runs, the strongest excess with the transferred calibration is at \textbf{70 MeV} ($z=3.95$ locally, $p_{\rm global}=0.00748$). The direct fit peaks at 70 MeV ($z=3.47$, $p_{\rm global}=0.015$). At the median mass-by-mass ratio, the transferred limit is 5.2\% tighter. Both peaks pass the per-spectrum criterion under their batch-1 shape models.

## November 30 revealed-background diagnostic

Source · `study_results/yield_transfer_20261130/report/false70_cov_interpretation.tex` · SHA-256 `c756ce8347705619277ac4bd249ab7a33ee63e2f081fa073e00072a775eaa092`

> On the actual 24 challenge backgrounds, the median background-only limit is 81\% higher than the scaled nominal median and 54\% higher than the direct nominal median. Under the two challenge-shaped models, 98.6--100\% of limits retain each injected mean. At the two larger strengths the nominal ensembles retain 88.0--89.3\%, with intervals spanning 90\%. The bias tested here weakens expected exclusion sensitivity at 70 MeV. Whether the good-run continuum has that bias remains uncertain. The observed endpoints and their interpretation as pointwise limits still use the original frozen fits.

## December 1 segmented calibration

Source · `studies/segmented_transfer_20261201/README.md` · SHA-256 `37f301eb4cb923d5b01671701a968457bb418edbf748ed043a6b5f790231b7c9`

> December 1, 2026. The analysis applies ten separately calibrated 1% settings to the observed 10% good-run spectrum and to the complete 50-spectrum v2 analyzer challenge. The pooled GP learns from full-exposure sums. No v2 challenge truth was used.

> - `full50/` contains the application trained on all 50 matched native controls per segment. The kernel grid is reselected on 25/25 folds. Each final offset and response uses fifty leave-one-out pairs. The pooled GP uses fifty summed spectra. - The study root contains the independently testable split-sample analysis. Select on IDs 0–29 by 15/15 cross-validation, fit thirty corrections, then sum IDs 30–49 across the ten segments for twenty held-out full-exposure spectra. Use these results for the size and injection checks.

> The original 10% spectra shaped the supplied calibration sources. Null reference probabilities and recovery checks depend on that continuum family. The equal-weight Gaussian-shift endpoint has four anchor checks at one injection scale. A calibrated full-grid physical upper limit or a discovery claim requires broader validation.

## December 1 peak position

Source · `studies/segmented_transfer_20261201/report/findings.tex` · SHA-256 `340b8addaca34d1154735b4ebbcc53f4eedbd085c9e0002ad47b047a683487ed`

> \stitle{The observed maximum is at 94 MeV}

## December 1 independent reference check

Source · `studies/segmented_transfer_20261201/report/confirmation_headline.tex` · SHA-256 `345f17421b973aadc3605f245652c7c60ced1cab49b8eb45a0e84624a6f9ef5e`

> The fixed equal-weight score is $3.445$. With the original 80 rank spectra its scan-wide probability is $2/81=0.0247$. In 1,000 fresh nulls, 54 maxima are at least as large, giving $p_{\rm scan}=55/1001=0.0549$ (95\% Monte Carlo interval for the conditional tail 0.0408--0.0699). The pooled GP's native profile root is 2.896 at the same mass, with original rank $7/121=0.0579$ and fresh rank \(101/1001=0.1009\). These scan-wide ranks depend on the estimated continuum and on the definition of the score.

## December 7 turn-on checks

Source · `studies/challenge_turnon_zero_20261207/README.md` · SHA-256 `316f48965a87c66a79147779459304ca4413a737568bf70df716909306530b02`

> Both backgrounds use the peer's frozen 60–80 and 81–240 MeV kernels, seed covariance, sideband map and native ±3-core-width mask. Every additive offset is set to zero. The primary contrast is the native core template minus the predicted core change induced by signal tails in the sidebands. The normalization coefficient of this contrast is exactly one. It is the first-order fixed-total direction at the fitted background. Two comparisons use the native template unchanged and the native template multiplied by the independently frozen response. These separate the effect of an additive offset from the effect of the signal direction.

## December 7 reference-signal test

Source · `studies/challenge_protected_reference_20261207/README.md` · SHA-256 `2e273749fc0d7d48efcecae01faadec545b692fe97ae6bf748afb65cc60ed7c5`

> Yes, for a specified signal template. Allowing independent signed template amplitudes in the receiver and in the public reference removed reference-line leakage to numerical precision at all 181 tested masses. Fixing the reference amplitude to zero caused 59–94% of a shared line to disappear in the otherwise identical fit.

> The protected fit still has sizable baseline errors and poor power at the original challenge injection scale. It should be used as a signal-protection diagnostic. Its approximate pointwise limits failed an independent coverage check.

## December 8 continuum-source test

Source · `studies/cheb15_transfer_20261208/README.txt` · SHA-256 `b7a71358e69440f88ac489c171dd9099aaae92af77361941dd46ceb74ab5fa5a`

> Fitting the polynomial on each spectrum reduced the discrepancy through the rise, but all 50 data-shaped spectra still passed the global threshold under either calibration. Both versions gave the same detection decisions. On matched MC the median expected epsilon-squared limit was 36% higher for degree-2 and 46% higher for fit57 relative to the previous MC-spline hybrid. These are MC sensitivity comparisons.

## December 9 donor and signal convention

Source · `studies/ratio_open10_20261209/README.md` · SHA-256 `022a935bddf8f7f815e5275e8c73a30ab6c5b9cdb38c576573d60ad456ed8056`

> The input is `inputs/donors.npz`, key `full_10pct`, from the hpstr campaign `output/tc_ratio_calibration_20261209`. It contains 136,231,352 open 2021 prompt target-constrained v16 candidates after the padded SVT veto. The 270 run histograms sum to this spectrum bin by bin. The official 1% donor contains 10,774,266 of these candidates. The organizer's open-spectrum copy has one extra entry in each of 11 bins. Replaying that copy changes an observed limit by at most 4.67 pairs.

> The 134 MeV maximum lies in the region of the four background-only local flags in the earlier challenge. That challenge informed the choice of support. In its 66 MeV expected-spectrum check, the fit recovered 15% of a 30,000-pair signal when the donor shared the same signal fraction. Physical exclusions for a signal shared across the data require a validated common-signal response.

## December 9 common-signal estimator

Source · `studies/ratio_shared10_20261209/README.md` · SHA-256 `20e204ff4de78eadebc9660d5e580e9d7e3112fe666b8d25308ef4da041365d7`

> The primary outputs use the prefix *shared_local*. They use the ordinary 40.375 MeV ratio support and the measured donor and file-complement radiative-density shares. The signed-yield fit, local p-values and 90% CLs endpoints all use the same finite-amplitude signal subtraction in the donor and complementary sidebands. The core likelihood uses only complementary data. The plain *shared* prefix uses the global candidate fraction as a sensitivity check.

## December 9 knot-free comparator

Source · `studies/ratio_noknot10_20261209/README.md` · SHA-256 `553b923d542915713050502f03278170a3bb3f347f839e60abd76e68b466e51b`

> The ratio is the exponential of a degree-seven Chebyshev series in log reconstructed mass on the analysis support. Model order was frozen using blocked cross-validation on the 1% sample alone. The calibration protocol specifies the training split, support, order rule and parent sets. The fit propagates donor and detector-MC shape covariance with a residual GP component.

## December 10 corrected hybrid

Source · `studies/open10_target_hybrid_20261210/README.md` · SHA-256 `3e75f8efa377311f146e09c305e5134b88b052c03da7ebb14b13070268cd48c3`

> The standard HPS hybrid estimates the background from the spectrum being searched. At each of 181 masses it masks the native signal window and refits a degree-15 Chebyshev polynomial to log counts in the remaining bins. A Gaussian process models residual variation about that fit. Both the polynomial coefficients and the residual prediction depend on the sidebands. The residual kernel settings and the signal-yield calibration were fixed before this scan.

> The earlier curve labeled “hybrid” in the five-method table was a separate control-spline method, keyed as `native_hybrid`. Its observed fit started from a spline of 1%-derived controls and conditioned on the measured 10% sidebands. Its full-exposure version fitted a spline to the open 10% before generating and searching a projected spectrum. The corrected comparisons use `target_sideband_hybrid`.

## December 10 method comparisons

Source · `studies/sensitivity_recovery_20261210/README.md` · SHA-256 `371fe96a1e831ca04c4295763366709fa38d8b70777f69cfec55e1fd3a27db44`

> - `statistics/auxiliary_exposure_thresholds.json` gives the external information requirement assuming a matched signal-free continuum. `statistics/auxiliary_shape_stress_summary.csv` quantifies failure under controlled mismatches. `statistics/discrete/` contains the CMS-inspired discrete profiles and their transfer checks. - `collider/selection.csv`, `collider/transfer.csv` and `collider/open_diagnostics.csv` cover the ATLAS-inspired GP and the log-count GP with a ridge. `collider/finite_inversions.csv` gives finite-amplitude power-tail inversions at five poles for three specified backgrounds and their Monte Carlo uncertainty. `collider/alpha_interval_summary.csv` covers the separate, spectrum-by-spectrum alpha tests. `collider/joint_by_mass.csv`, `collider/joint_transfer.csv` and `collider/joint_exact.csv` cover the full-exposure simultaneous signal and ratio-spline fit.

## December 10 piecewise interval amendment

Source · `studies/piecewise_profile_20261210/validation/correction/README.md` · SHA-256 `3f99a43eeecba5993b81e92292db13cf2c98090b784b6589d2d1873aaedc4f41`

> The first independent replication found 89.05% inclusion at the 81 MeV four-error point on regenerated ratio backgrounds. This follow-up keeps its earlier scorer return, fit and discovery outputs frozen. The correction sizes one common nuisance from new modeled receivers and recomputes only the 90% CLs endpoints.

## December 10 spacing comparison

Source · `studies/spline_spacing_hump_20261210/review/review.tex` · SHA-256 `7eb5e8b4bdb304ed536412e02bd01723c877839b8db746c2b618a0070d4a46af`

> \heading{How much of the hump sensitivity comes back?} \textbf{Retain the December 9 spline at 0.050 as the reference. Advance 0.075 for organizer grading.} Changing the knot spacing to 0.075 tightened the conditional expected limit at every one of the 67 hump masses. The median improvement was a factor of 2.01. The stronger injections were also easier to detect in a search over the whole hump at the same measured false-positive rate. At 0.100 the expected gain reached 2.74, but it flagged at least 17 of the 23 v2 backgrounds.

## Aggregate tables

- December 7 frozen good-runs truth review. [Download the table](goodruns_truth_20261207.csv). Original `studies/challenge_truth_review_20261207/frozen_method_summary.csv`, SHA-256 `1124f2f444ba269a8487c9859dfbed760895e762789cb78a5900f4ac75549ec8`.
- December 8 +3 signed-root scan on unperturbed background parents. [Aggregate cross-source replay](cross_source_20261208.csv). Projected columns from the original `output/pdf/one_percent_review_20261208/evidence/cross_source_full_scan.json`, SHA-256 `5274ec803f6e2aa25a166322cf5ac3e3d1176bea380dcbddc81526005cce3607`.
- December 10 flags by spacing and held-out controls. [Download the table](v2_flags_20261210.csv). Original `output/pdf/spline_spacing_hump_20261210/scorer/scorer_comparison.csv`, SHA-256 `51fdf69be0f32b5005d02fefcdb607e00343f42966c6dc009aeb3a8013fa1041`.
- December 10 attainable truth-class bounds. [Download the table](v2_bounds_20261210.csv). Original `output/pdf/spline_spacing_hump_20261210/scorer/public_truth_bounds.csv`, SHA-256 `22b7ed4efbb4a5b363acbd8b8377f0d56019feee485544c65360807daf0bf81a`.
- Organizer baseline grade at four fit starts. [Download the table](v2_organizer_baseline.csv). Original `output/pdf/spline_spacing_hump_20261210/scorer/public_organizer_scores.csv`, SHA-256 `8269611b250113834a5fa6fe862cb5a068dd0680d33afd4367e5dc7639d96666`.
