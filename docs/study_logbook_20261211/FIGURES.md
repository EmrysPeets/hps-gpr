# Spline spacing figures

These figures are from the December 10 review. The three arms share the same signal templates, fit start and residual GP. They vary the cubic spline spacing in natural-log mass.

## Conditional expected reach and pointwise power

![Expected limits across mass and pointwise power at five injected masses](figures/figure_reach.png)

The left panel includes signal in both the 1% donor and the search complement. Across the 67 hump masses, the median ratio of 0.075 to 0.050 expected limits is 0.4983. The right panel applies pointwise thresholds adjusted to flag two of the same 50 MCv2 background spectra. A search across all 67 masses uses a separate distribution of scan maxima. The shared-signal study also includes an independent-cutoff comparison and pointwise interval tests. [Expected limit ratios](evidence/methods/spline_expected_ratios.csv) · [Scan-wide power](evidence/methods/spline_hump_power.csv) · [Pointwise inclusion](evidence/methods/spline_interval_inclusion.csv)

## Imprint of a 78 MeV signal in the calibration donor

![Surviving 78 MeV signal response and continuum changes after the donor fit](figures/figure_imprint.png)

The closely spaced knots can absorb part of a narrow excess when the donor includes signal. The colored curves show how much of the signal remains after refitting the donor and sidebands. The fitted background continuum changes modestly over the plotted interval.

## Full-range challenge maxima

The December 10 mixed-sample diagnostic counted 16 of the 50 unthresholded 0.075 scan maxima at 225–229 MeV. Use a fresh background sample to investigate that concentration. The fixed-donor full-range challenge and the shared-signal MCv2 study have different inputs and answer different questions. [Peak-mass counts](evidence/methods/spline_peak_counts.csv) · [December 11 truth replay](evidence/challenge_v2_replay.csv)
