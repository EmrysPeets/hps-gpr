"""Frozen in-memory HPS challenge scoring functions.

Verbatim functions and mass grid from studies/ratio1pct_challenge_20261209/transfer/score.py.
The original file SHA-256 is c406aa8aa6f65a81b934e0531d8bfdeeaf9d4912352cb19bef25e1b7ee0d5381.
"""

import numpy as np
import pandas as pd
from scipy.stats import beta

MASS = np.arange(60,241)


def rate(k,n):
    lo = 0 if k==0 else beta.ppf(.025, k,n-k+1)
    hi = 1 if k==n else beta.ppf(.975, k+1,n-k)
    return dict(count=int(k),total=int(n),fraction=float(k/n),exact95_low=float(lo),exact95_high=float(hi))


def score_frames(scan, summary, truth, centers, widths):
    """Use full-precision template centers for localization and published yield convention."""
    toys=np.arange(50)
    summary=summary.set_index('toy',verify_integrity=True).sort_index()
    truth=truth.set_index('toy',verify_integrity=True).sort_index()
    scan=scan.set_index(['toy','mass_MeV'],verify_integrity=True).sort_index()
    assert np.array_equal(summary.index,toys) and np.array_equal(truth.index,toys)
    expected=pd.MultiIndex.from_product([toys,MASS],names=['toy','mass_MeV'])
    assert scan.index.equals(expected)
    assert scan.status.eq("ok").all() and scan.yield_err.gt(0).all()
    assert np.isfinite(scan[['yield','yield_err','local_z','u90']].to_numpy()).all()
    assert np.all(scan.u90>=np.maximum(0,scan['yield'])-1e-6)
    assert summary.best_mass_MeV.isin(MASS).all() and summary.global_p.between(0,1).all()
    np.testing.assert_allclose(summary.best_local_z,scan.local_z.groupby(level=0).max(),rtol=1e-7,atol=1e-7)
    best=scan.loc[list(zip(toys,summary.best_mass_MeV))].droplevel('mass_MeV')
    np.testing.assert_allclose(summary.best_local_z,best.local_z,rtol=1e-7,atol=1e-7)
    np.testing.assert_array_equal(summary.detected,summary.best_local_z.ge(3).astype(int))
    obs=summary.join(truth,validate="one_to_one")
    assert obs.has_signal.isin([0,1]).all()
    sig=obs.has_signal.eq(1)
    assert obs.loc[~sig,'n_sig_window'].eq(0).all()
    injected=obs[sig].copy()
    m=injected.m0_MeV.astype(int)
    assert np.array_equal(m,injected.m0_MeV) and m.isin(MASS).all() and injected.mu_sig.gt(0).all()
    np.testing.assert_allclose(m.map(centers),injected.core_center_MeV,atol=5.01e-5,rtol=0)
    np.testing.assert_allclose(m.map(widths),injected.core_width_MeV,atol=5.01e-5,rtol=0)
    points=scan.loc[list(zip(injected.index,m))].droplevel('mass_MeV')
    injected=injected.join(points.add_suffix('_at_m0'),validate='one_to_one')
    injected['center_error_widths']=(injected.best_mass_MeV.map(centers)-m.map(centers))/injected.core_width_MeV
    injected['localized']=injected.center_error_widths.abs().le(1.)
    injected['pull_at_m0']=(injected.yield_at_m0-injected.mu_sig)/injected.yield_err_at_m0
    injected['yield_over_mu_at_m0']=injected.yield_at_m0/injected.mu_sig
    injected['u90_includes_mu']=injected.u90_at_m0.ge(injected.mu_sig)
    obs=obs.join(injected[[c for c in injected if c not in obs]])
    obs['rank_p_le_005']=obs.global_p.le(.05)
    null_scan=scan.loc[(obs.index[~sig],slice(None)),:].copy()
    null_scan['signed_yield_over_error']=null_scan['yield']/null_scan.yield_err
    null_by_mass=null_scan.groupby(level='mass_MeV').agg(
        mean_null_z=('local_z','mean'),sd_null_z=('local_z','std'),
        mean_null_yield_over_error=('signed_yield_over_error','mean'),sd_null_yield_over_error=('signed_yield_over_error','std'))
    metrics={}
    for label,flag in [('local_ge3',obs.detected.astype(bool)),('rank_p_le_005',obs.rank_p_le_005)]:
        selected=flag.loc[injected.index]
        metrics[label]=dict(signal_flag=rate(selected.sum(),sum(sig)),null_flag=rate(flag[~sig].sum(),sum(~sig)),
                            signal_flag_localized=rate((selected & injected.localized).sum(),sum(sig)))
    metrics.update(n=int(len(obs)),signals=int(sum(sig)),nulls=int(sum(~sig)),
                   mean_injected_pull=float(injected.pull_at_m0.mean()),sd_injected_pull=float(injected.pull_at_m0.std()),
                   median_yield_over_mu=float(injected.yield_over_mu_at_m0.median()),
                   mean_null_pull_min=float(null_by_mass.mean_null_yield_over_error.min()),
                   mean_null_pull_max=float(null_by_mass.mean_null_yield_over_error.max()),
                   signal_u90_includes_mu=rate(injected.u90_includes_mu.sum(),len(injected)))
    return obs.reset_index(),null_by_mass.reset_index(),metrics
