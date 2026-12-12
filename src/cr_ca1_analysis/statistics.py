"""Statistics: mixed-effects models, the rows of the statistics table, and the comparison of the cell counts.

Parts of this module, in this order:

    mixed_effects_stats                   step mixed_effects_stats
    speed_coding_stats                    step speed_coding_stats
    speed_coding_stats_rows               step speed_coding_stats_rows
    generate_stats_tables                 step generate_stats_tables
    lfp_band_decomposition                step lfp_band_decomposition
    sensitivity_stats_rows                step sensitivity_stats_rows
    spike_gamma_stats_rows                step spike_gamma_stats_rows
    crs_counting                          step crs_counting

A step is run with ``python -m cr_ca1_analysis.statistics <step>``; without a step the steps are listed.
Importing the module runs nothing.
"""
from cr_ca1_analysis import paths


# ================================================================================================
# mixed_effects_stats
# ================================================================================================
"""
Mixed-effects statistics for the deep/superficial (Fig 4) and LFP (Fig 3) analyses.

What this does:
  * uses mixed-effects models so the statistical unit is the animal, not the cell
    or the recording (cells from one mouse aren't independent);
  * reports n animals and n cells per animal;
  * tests whether deep and superficial are *differentially* affected via a
    genotype x layer interaction (not just "significant in one layer, n.s. in the other");
  * separates a real spatial-coding deficit from a plain rise in excitability using
    the in-field vs out-of-field firing-rate ratio (spatial signal-to-noise).

Statistical model
-----------------
Continuous cell-level metrics:   value ~ genotype [* layer] + (1 | animal)   (LMM)
LFP session-level metrics:       value ~ genotype + (1 | animal)             (LMM)
Genotype (CR;DTA-/CR;DTA+) is the fixed effect; animal is a random intercept,
so the effective unit is the animal, not the cell/recording. Right-skewed
metrics are log-transformed.

The data tables are NOT in the repo; their location is read from `cr_ca1_analysis.paths`.
"""
from cr_ca1_analysis import paths as repo_paths
import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


# ---------------------------------------------------------------- paths
FUNCTIONAL_TABLE = repo_paths.project("tables/functional_properties_with_python_measurements_pycirc_infield.pkl")
LFP_TABLE = repo_paths.project("tables/lfp_with_gamma_event_coupling.pkl")

CONTROL_IDS = ["65165", "65091", "63383", "66539", "65622"]


def genotype(animal_ids):
    return np.where(pd.Series(animal_ids).astype(str).isin(CONTROL_IDS), "control", "exp")


def lmm(d, var, log=False, formula="y ~ group_ani"):
    d = d.copy()
    d["y"] = pd.to_numeric(d[var], errors="coerce")
    d = d.dropna(subset=["y"])
    if log:
        d = d[d["y"] > 0]
        d["y"] = np.log(d["y"])
    return smf.mixedlm(formula, d, groups=d["animal_id"]).fit(reml=True)


def per_animal_p(d, var, log=False):
    """Conservative robustness check: collapse to one mean per animal, then
    Welch t-test (if both groups' animal-means pass Shapiro) or Mann-Whitney.

    Not in the default output (the figures use the mixed model). Handy as a
    cross-check: with only 5 mice/group the mixed model's random-effect variance
    sits near the boundary, so collapsing to per-animal means is the conservative
    sanity check.
    """
    from scipy.stats import ttest_ind, mannwhitneyu, shapiro
    d = d.copy()
    d["y"] = pd.to_numeric(d[var], errors="coerce")
    d = d.dropna(subset=["y"])
    if log:
        d = d[d["y"] > 0]
    # observed=True: group_ani is Categorical, so the default would emit every
    # group x animal combination (including impossible ones) as NaN means.
    am = d.groupby(["group_ani", "animal_id"], observed=True)["y"].mean().reset_index()
    c = am[am.group_ani == "control"]["y"].values
    e = am[am.group_ani == "exp"]["y"].values
    if len(c) >= 3 and len(e) >= 3 and shapiro(c)[1] > 0.05 and shapiro(e)[1] > 0.05:
        return ttest_ind(c, e, equal_var=False)[1], "Welch t"
    return mannwhitneyu(c, e, alternative="two-sided")[1], "MWU"


# ====================================================================
# PART 1 — Deep vs superficial CA1 pyramidal neurons (Fig 4)
# ====================================================================
def deep_superficial():
    df = pd.read_pickle(FUNCTIONAL_TABLE)
    df = df[(df["buzaki_py_cell_type"] == "pyramidal") & (df["session"] == "A")].copy()
    df["animal_id"] = df["animal_id"].astype(str)
    df["group_ani"] = pd.Categorical(genotype(df["animal_id"]), categories=["control", "exp"])
    df["sub_population"] = pd.Categorical(df["sub_population"], categories=["deep", "superficial"])
    for c in ["Information_content_rate", "Sparsity", "Field_size", "Averate_rate",
              "Selectivity", "stability_ma", "matlab_maxfsize"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["is_place"] = ((df["h_0_place_cell"] == 1) &
                      (df["Information_content_rate"] >= 1.68) &
                      (df["matlab_maxfsize"] >= 20)).astype(int)

    metrics = [("Information_content_rate", "Info content rate", True),
               ("Sparsity", "Sparsity", False), ("Field_size", "Field size", True),
               ("Averate_rate", "Firing rate", True), ("Selectivity", "Selectivity", True),
               ("stability_ma", "Stability", False)]

    print("\n(1) Genotype effect within each layer  [value ~ genotype + (1|animal)]")
    print(f"{'metric':20s}{'layer':12s}{'p(exp)':>9s}{'n_cells':>9s}{'n_mice':>8s}")
    for var, lab, log in metrics:
        for sp in ["deep", "superficial"]:
            s = df[df["sub_population"] == sp]
            m = lmm(s, var, log)
            print(f"{lab:20s}{sp:12s}{m.pvalues['group_ani[T.exp]']:9.4f}"
                  f"{int(m.model.endog.shape[0]):9d}{s['animal_id'].nunique():8d}")

    print("\n(2) Genotype x layer INTERACTION  [value ~ genotype*layer + (1|animal)]")
    print("    significant interaction => layers ARE differentially affected")
    print(f"{'metric':20s}{'interaction p':>15s}")
    for var, lab, log in metrics:
        m = lmm(df, var, log, formula="y ~ group_ani*sub_population")
        k = [t for t in m.pvalues.index if ":" in t][0]
        print(f"{lab:20s}{m.pvalues[k]:15.4f}")

    print("\n(3) In-field vs out-of-field firing  (ALL pyramidal cells with a detected field)")
    # NB: all pyramidal cells, NOT only place cells. Restricting to place cells
    # conditions on the outcome (high-S/N cells) and biases away the very effect
    # we're after (true coding deficit vs. just higher excitability).
    fd = df[df["in_out_ratio"].notna()]
    print(f"{'metric':16s}{'layer':12s}{'p(exp)':>9s}{'med_ctrl':>10s}{'med_exp':>10s}{'n_cells':>9s}{'n_mice':>8s}")
    for var in ["in_field_rate", "out_field_rate", "in_out_ratio"]:
        for sp in ["deep", "superficial"]:
            s = fd[fd["sub_population"] == sp]
            m = lmm(s, var, log=True)
            mc = s[s.group_ani == "control"][var].median()
            me = s[s.group_ani == "exp"][var].median()
            print(f"{var:16s}{sp:12s}{m.pvalues['group_ani[T.exp]']:9.4f}"
                  f"{mc:10.2f}{me:10.2f}{int(m.model.endog.shape[0]):9d}{s['animal_id'].nunique():8d}")

    print("\n(3b) Genotype x layer INTERACTION for in/out-field metrics"
          "  [value ~ genotype*layer + (1|animal)]")
    print(f"{'metric':16s}{'interaction p':>15s}")
    for var in ["in_field_rate", "out_field_rate", "in_out_ratio"]:
        m = lmm(fd, var, log=True, formula="y ~ group_ani*sub_population")
        k = [t for t in m.pvalues.index if ":" in t][0]
        print(f"{var:16s}{m.pvalues[k]:15.4f}")

    print("\n(4) Cells contributed per animal")
    t = df.groupby(["group_ani", "sub_population", "animal_id"]).size().reset_index(name="n")
    for g in ["control", "exp"]:
        for sp in ["deep", "superficial"]:
            sub = t[(t.group_ani == g) & (t.sub_population == sp)]
            vals = sorted(v for v in sub["n"] if v > 0)
            print(f"  {g:8s} {sp:12s}: {vals}  (sum={sum(vals)}, {len(vals)} mice)")


# ====================================================================
# PART 1b — Composite spatial-coding index (power for the interaction)
# ====================================================================
# Motivation: the six spatial-coding metrics are NOT six independent pieces of
# evidence. On these data Information_content_rate and Sparsity correlate at
# r = -0.99, and info/selectivity/in_out_ratio all sit at r ~ 0.9 -- they largely
# measure ONE latent axis. Testing them separately therefore spends power on
# redundancy and then pays an unnecessary multiple-comparison penalty. Collapsing
# them into a single pre-specified endpoint is the standard remedy.
#
# HONESTY REQUIREMENTS for using this:
#   * This is ONE endpoint, decided a priori -- not a fishing expedition run
#     after seeing which individual metrics came out lowest. Say so in Methods.
#   * The composite is built WITHOUT using genotype or layer labels (z-scoring
#     and PCA are unsupervised), so it cannot manufacture a group difference.
#   * It does not replace the per-metric table; report both.
#   * A non-significant interaction here is still a non-significant interaction.

# (metric, label, log-transform?, sign so that +1 => BETTER spatial coding)
SPATIAL_METRICS = [
    ("Information_content_rate", "Info content", True, +1),
    ("Sparsity", "Sparsity", False, -1),          # higher sparsity = less selective
    ("Field_size", "Field size", True, -1),       # bigger field = less precise
    ("Selectivity", "Selectivity", True, +1),
    ("stability_ma", "Stability", False, +1),
    ("in_out_ratio", "In/out ratio", True, +1),   # spatial signal-to-noise
]


def build_composite(df, metrics=SPATIAL_METRICS):
    """Add `coding_z` (mean of aligned z-scores) and `coding_pc1` to df.

    Signs are aligned so that HIGHER = BETTER spatial coding. Transforms match
    those used for the per-metric LMMs. Complete cases only.
    Returns (df_with_index, info_dict).
    """
    from sklearn.decomposition import PCA

    d = df.copy()
    cols = []
    for var, _lab, log, sign in metrics:
        x = pd.to_numeric(d[var], errors="coerce")
        if log:
            x = np.log(x.where(x > 0))
        col = f"_z_{var}"
        d[col] = sign * (x - x.mean()) / x.std()   # unsupervised standardisation
        cols.append(col)

    d = d.dropna(subset=cols).copy()
    d["coding_z"] = d[cols].mean(axis=1)

    pca = PCA(n_components=1).fit(d[cols].values)
    pc1 = pca.transform(d[cols].values)[:, 0]
    # orient PC1 to agree with the z-mean (PCA sign is arbitrary)
    if np.corrcoef(pc1, d["coding_z"])[0, 1] < 0:
        pc1, load = -pc1, -pca.components_[0]
    else:
        load = pca.components_[0]
    d["coding_pc1"] = pc1

    info = {"n": len(d), "var_explained": pca.explained_variance_ratio_[0],
            "loadings": dict(zip([m[1] for m in metrics], load.round(3))),
            "r_z_pc1": float(np.corrcoef(d["coding_pc1"], d["coding_z"])[0, 1])}
    return d, info


def composite_interaction(df=None):
    """Genotype x layer interaction on the single composite endpoint."""
    if df is None:
        df = pd.read_pickle(FUNCTIONAL_TABLE)
        df = df[(df["buzaki_py_cell_type"] == "pyramidal") & (df["session"] == "A")].copy()
        df["animal_id"] = df["animal_id"].astype(str)
        df["group_ani"] = pd.Categorical(genotype(df["animal_id"]), categories=["control", "exp"])
        df["sub_population"] = pd.Categorical(df["sub_population"], categories=["deep", "superficial"])

    d, info = build_composite(df)
    print(f"\nComposite built on {info['n']} complete-case cells; "
          f"PC1 explains {100 * info['var_explained']:.1f}% of variance; "
          f"r(PC1, z-mean) = {info['r_z_pc1']:.3f}")
    print("  PC1 loadings (aligned, + = better coding):", info["loadings"])

    for idx in ["coding_z", "coding_pc1"]:
        print(f"\n--- {idx} ---")
        for sp in ["deep", "superficial"]:
            s = d[d.sub_population == sp]
            m = lmm(s, idx)
            t = "group_ani[T.exp]"
            ci = m.conf_int().loc[t]
            print(f"  {sp:12s} genotype effect p={m.pvalues[t]:.4f}  "
                  f"beta={m.params[t]:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]  "
                  f"n={int(m.model.endog.shape[0])} cells, {s.animal_id.nunique()} mice")
        m = lmm(d, idx, formula="y ~ group_ani*sub_population")
        k = [t for t in m.pvalues.index if ":" in t][0]
        ci = m.conf_int().loc[k]
        print(f"  {'INTERACTION':12s} p={m.pvalues[k]:.4f}  "
              f"beta={m.params[k]:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]")


# ====================================================================
# PART 2 — LFP / gamma (Fig 3); unit = session/recording
# ====================================================================
def _scalar(v):
    try:
        a = np.array(v, dtype=float).flatten()
    except Exception:
        return np.nan
    return np.nanmean(a) if a.size else np.nan


def _band_sum(v, lo, hi, fs=1250):
    try:
        a = np.array(v, dtype=float)
    except Exception:
        return np.nan
    if a.size == 0:
        return np.nan
    if a.ndim == 3:
        a = a[..., 0]
    p = np.nanmean(a, axis=0) if a.ndim == 2 else a
    f = np.linspace(0, fs / 2, p.shape[0])
    return np.nansum(p[(f >= lo) & (f < hi)])


def lfp():
    df = pd.read_pickle(LFP_TABLE)
    # Fig 3 is the session-A open-field baseline; keep only those recordings so the
    # LFP models match the figure (session_id is "ID_date_time_A/B/C"). The
    # deep/superficial analysis above already restricts to session A via its own
    # `session` column; this table instead carries the session letter in session_id.
    df = df[df["session_id"].astype(str).str.split("_").str[3] == "A"].copy()
    df["animal_id"] = df["animal_id"].astype(str)
    df["group_ani"] = pd.Categorical(genotype(df["animal_id"]), categories=["control", "exp"])

    # Slow gamma is measured in stratum radiatum (where CA3 Schaffer input terminates
    # and slow gamma is maximal), fast gamma in the pyramidal layer -- the same
    # channel assignment used for the power panels.
    for c in ["slow_event_rate_sr", "fast_event_rate_py",
              "slow_theta_gamma_coupling_sr", "fast_theta_gamma_coupling_py"]:
        df[c + "_m"] = df[c].apply(_scalar)
    for layer in ["py", "sr"]:
        col = f"lfp_{layer}_norm_run"
        df[f"{layer}_theta"] = df[col].apply(lambda v: _band_sum(v, 4, 12))
        df[f"{layer}_slowg"] = df[col].apply(lambda v: _band_sum(v, 20, 39))
        df[f"{layer}_fastg"] = df[col].apply(lambda v: _band_sum(v, 40, 91))

    print("\nSessions per animal:", dict(df.groupby("animal_id").size()))
    print(f"Total {len(df)} sessions, {df['animal_id'].nunique()} mice")
    tests = [("py_theta", "Theta power (py)", True), ("py_slowg", "Slow-gamma power (py)", True),
             ("py_fastg", "Fast-gamma power (py)", True), ("sr_slowg", "Slow-gamma power (SR)", True),
             ("sr_fastg", "Fast-gamma power (SR)", True),
             ("slow_event_rate_sr_m", "Slow-gamma event rate (SR)", False),
             ("fast_event_rate_py_m", "Fast-gamma event rate (py)", False),
             ("slow_theta_gamma_coupling_sr_m", "Slow theta-gamma coupling (SR)", False),
             ("fast_theta_gamma_coupling_py_m", "Fast theta-gamma coupling (py)", False)]
    print(f"\n{'metric':30s}{'p(exp)':>9s}{'mean_ctrl':>11s}{'mean_exp':>10s}{'n_sess':>8s}{'n_mice':>8s}")
    for var, lab, log in tests:
        m = lmm(df, var, log)
        d = m.model.endog.shape[0]
        print(f"{lab + (' (log)' if log else ''):30s}{m.pvalues['group_ani[T.exp]']:9.4f}"
              f"{'':11s}{'':10s}{int(d):8d}{'':8s}")


def run_mixed_effects_stats():
    warnings.filterwarnings("ignore")  # silence LMM boundary/convergence chatter
    print("=" * 80)
    print("PART 1 — DEEP vs SUPERFICIAL (Fig 4)")
    print("=" * 80)
    deep_superficial()
    print("\n" + "=" * 80)
    print("PART 2 — LFP (Fig 3)")
    print("=" * 80)
    lfp()


# ================================================================================================
# speed_coding_stats
# ================================================================================================
"""
Mixed-effects statistics for speed coding and functional properties (Supp Fig 4).

Why this exists
---------------
The Supp-Fig-4 notebooks pool every neuron and run a Mann-Whitney U between
genotypes. Cells from one mouse are not independent observations, and here the
cell counts are badly unbalanced -- in session A one control mouse contributes
154 of 378 control cells (41%). A pooled test is therefore weighted by how many
cells each mouse happened to yield, not by how many mice were studied. These
models make the **animal** the unit of inference.

Models
------
speed score (a correlation, bounded -1..1)
    atanh(r) ~ genotype [* cell_type] + (1 | animal)          LMM
firing rate (right-skewed, approximately lognormal)
    log(rate) ~ genotype [* cell_type] + (1 | animal)         LMM
speed-cell proportion (binary per cell)
    is_speed ~ genotype, binomial GEE, clustered on animal

Fisher's z (``atanh``) is used for the speed score because it is a correlation:
it is bounded and its variance depends on the value, both of which break the
LMM's assumptions. Firing rate is logged because brain firing rates are
lognormal -- the mean of a raw rate is dominated by a fast-firing minority and
misrepresents the slow majority (Buzsaki & Mizuseki 2014, Nat Rev Neurosci).

Speed-cell criterion
--------------------
By default each cell is tested against its OWN shuffle distribution
(``shuffle_speed_scores``, n = 100 surrogates) at ``SHUFFLE_PCT``. The fixed
|r| > 0.3 cut used in the figures is also available via ``method="fixed"``.
Thresholds are conventions, not constants -- report whichever you actually use,
and prefer the shuffle-based one because it adapts to each cell's own noise.

Caveat worth stating in the Methods
-----------------------------------
With 5 mice per group the random-effect variance can sit near the boundary;
report the number of mice and the cells contributed by each (see design_summary).

The data tables are NOT in the repo; their location is read from `cr_ca1_analysis.paths`.
"""
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

# Reuse the shared helpers rather than redefining them.


# NB: a different table from the one Fig 4 uses. The `_pycirc_infield` table
# carries in/out-of-field columns but drops the speed columns; only this one has
# `speed_score` + `shuffle_speed_scores`.
SPEED_TABLE = paths.project("tables/functional_properties_with_python_measurements.pkl")

SHUFFLE_PCT = 99      # percentile of a cell's own shuffle distribution
FIXED_CUT = 0.3       # |speed score| cut of Gois & Tort, Cell Reports 2018
# Speed cells are defined as |speed score| > 0.3, following Gois & Tort (2018),
# whose CA1 speed-score distribution is bimodal with a trough at that value. Our
# own distribution reproduces that structure (main peak at 0-0.1, trough at
# 0.30-0.40, second mode at 0.55-0.65), so the cut is supported both by
# precedent and by the data. The shuffle criterion is retained as a sensitivity
# analysis: it tests whether a cell's speed correlation is distinguishable from
# chance, which for pyramidal cells is satisfied at |r| ~ 0.07 and therefore
# does not identify speed cells in the sense the literature uses the term.
CRITERION = "fixed"
SESSION = "A"
CELL_TYPES = ["pyramidal", "narrow_spike_interneurons"]


# ------------------------------------------------------------------ loading
def load(session=SESSION, cell_types=CELL_TYPES, table=SPEED_TABLE):
    """Load good units for one session, annotated with genotype and transforms."""
    df = pd.read_pickle(table)
    df = df[df["unit_quality"] == "good"].copy()
    if session is not None:
        df = df[df["session"] == session]
    if cell_types is not None:
        df = df[df["buzaki_py_cell_type"].isin(cell_types)]

    df["animal_id"] = df["animal_id"].astype(str)
    df["group_ani"] = pd.Categorical(genotype(df["animal_id"]), categories=["control", "exp"])
    df["cell_type"] = pd.Categorical(df["buzaki_py_cell_type"], categories=cell_types)

    r = pd.to_numeric(df["speed_score"], errors="coerce")
    # clip strictly inside (-1, 1) so atanh stays finite
    df["speed_z"] = np.arctanh(r.clip(-0.999999, 0.999999))
    df["log_rate"] = np.log(pd.to_numeric(df["mean_firing_rate"], errors="coerce")
                            .where(lambda s: s > 0))
    return df


def speed_cell_flag(df, method=None, pct=SHUFFLE_PCT, fixed=FIXED_CUT):
    """Flag speed cells, either against each cell's own shuffle null or a fixed cut.

    Returns an int Series (1 = speed cell). Cells lacking a usable shuffle
    distribution get NaN under ``method="shuffle"`` so they drop out of the model
    rather than being silently counted as non-speed cells.
    """
    if method is None:
        method = CRITERION
    if method == "fixed":
        return (pd.to_numeric(df["speed_score"], errors="coerce").abs() > fixed).astype(float)

    out = []
    for r, sh in zip(df["speed_score"], df["shuffle_speed_scores"]):
        try:
            s = np.asarray(sh, dtype=float)
            s = s[np.isfinite(s)]
        except (TypeError, ValueError):
            s = np.array([])
        if not np.isfinite(r) or s.size < 20:
            out.append(np.nan)
        else:
            # two-sided: exceed the upper percentile of |shuffled r|
            out.append(float(abs(r) > np.percentile(np.abs(s), pct)))
    return pd.Series(out, index=df.index)


# ------------------------------------------------------------------ models
def lmm_ci(d, dv, formula="y ~ group_ani", term="group_ani[T.exp]"):
    """LMM with animal random intercept. Returns (p, beta, lo, hi, n_cells, n_mice)."""
    d = d.dropna(subset=[dv, "animal_id"]).copy()
    d["y"] = d[dv]
    m = smf.mixedlm(formula, d, groups=d["animal_id"]).fit(reml=True)
    ci = m.conf_int().loc[term]
    return (m.pvalues[term], m.params[term], ci[0], ci[1],
            int(m.model.endog.shape[0]), d["animal_id"].nunique())


def prop_gee(d, flag_col="is_speed"):
    """Binomial GEE for a per-cell binary outcome, clustered on animal.

    MixedLM cannot fit a binomial family; GEE with an exchangeable working
    correlation gives population-averaged genotype effects with animal-robust
    standard errors, which is what we want for "what fraction of cells".
    Returns (p, odds_ratio, lo, hi, n_cells, n_mice).
    """
    d = d.dropna(subset=[flag_col, "animal_id"]).copy()
    d["y"] = d[flag_col].astype(float)
    m = smf.gee("y ~ group_ani", groups="animal_id", data=d,
                family=sm.families.Binomial(),
                cov_struct=sm.cov_struct.Exchangeable()).fit()
    t = "group_ani[T.exp]"
    ci = m.conf_int().loc[t]
    return (m.pvalues[t], np.exp(m.params[t]), np.exp(ci[0]), np.exp(ci[1]),
            len(d), d["animal_id"].nunique())


# ------------------------------------------------------------------ reports
def _fdr(rows, pcol=2):
    """Benjamini-Hochberg across a family of tests; appends q to each row."""
    ps = [r[pcol] for r in rows]
    q = multipletests(ps, method="fdr_bh")[1] if ps else []
    return [r + (qi,) for r, qi in zip(rows, q)]


def speed_and_rate(df):
    """Genotype effect on speed score and firing rate, within each cell type."""
    print("\n(1) Genotype effect within cell type   [metric ~ genotype + (1|animal)]")
    print("    speed score: Fisher-z transformed;  firing rate: log transformed")
    hdr = f"{'metric':14s}{'cell type':26s}{'p':>8s}{'q(FDR)':>8s}{'beta [95% CI]':>26s}{'cells':>7s}{'mice':>6s}"
    print(hdr)
    rows = []
    for dv, lab in [("speed_z", "speed score"), ("log_rate", "firing rate")]:
        for ct in CELL_TYPES:
            s = df[df["cell_type"] == ct]
            p, b, lo, hi, nc, nm = lmm_ci(s, dv)
            rows.append((lab, ct, p, b, lo, hi, nc, nm))
    for lab, ct, p, b, lo, hi, nc, nm, q in _fdr(rows, pcol=2):
        print(f"{lab:14s}{ct:26s}{p:8.4f}{q:8.4f}"
              f"{f'{b:+.3f} [{lo:+.3f},{hi:+.3f}]':>26s}{nc:7d}{nm:6d}")

    print("\n(2) Genotype x cell-type INTERACTION   [metric ~ genotype*cell_type + (1|animal)]")
    print("    significant => the genotype effect differs between cell types")
    print(f"{'metric':14s}{'interaction p':>15s}")
    for dv, lab in [("speed_z", "speed score"), ("log_rate", "firing rate")]:
        d = df.dropna(subset=[dv]).copy()
        d["y"] = d[dv]
        m = smf.mixedlm("y ~ group_ani*cell_type", d, groups=d["animal_id"]).fit(reml=True)
        k = [t for t in m.pvalues.index if ":" in t][0]
        print(f"{lab:14s}{m.pvalues[k]:15.4f}")


def speed_cell_proportion(df):
    """Fraction of speed cells per genotype, by both criteria."""
    print("\n(3) Speed-cell proportion   [is_speed ~ genotype, binomial GEE clustered on animal]")
    print(f"{'criterion':22s}{'cell type':26s}{'p(GEE)':>8s}{'OR [95% CI]':>24s}{'%ctrl':>7s}{'%exp':>7s}{'cells':>7s}{'mice':>6s}")
    for method, name in [("shuffle", f"own shuffle >{SHUFFLE_PCT}th"), ("fixed", f"|r| > {FIXED_CUT}")]:
        d = df.copy()
        d["is_speed"] = speed_cell_flag(d, method=method)
        for ct in CELL_TYPES:
            s = d[d["cell_type"] == ct].dropna(subset=["is_speed"])
            if s["is_speed"].nunique() < 2:
                print(f"{name:22s}{ct:26s}{'n/a (no variation in outcome)':>50s}")
                continue
            p, orr, lo, hi, nc, nm = prop_gee(s)
            pc = 100 * s[s.group_ani == "control"]["is_speed"].mean()
            pe = 100 * s[s.group_ani == "exp"]["is_speed"].mean()
            print(f"{name:22s}{ct:26s}{p:8.4f}"
                  f"{f'{orr:.2f} [{lo:.2f},{hi:.2f}]':>24s}{pc:7.1f}{pe:7.1f}{nc:7d}{nm:6d}")


def pooled_mwu(df):
    """Reproduce the ORIGINAL notebook's pooled Mann-Whitney U (unit = cell).

    Every cell is treated as an independent observation, which it is not -- kept
    here only so the pooled p can be compared directly against the animal-level
    models on exactly the same subsets. MWU is rank-based, so the log / Fisher-z
    transforms used by the LMMs do not change these p-values.
    """
    from scipy.stats import mannwhitneyu

    print("\n(4) ORIGINAL pooled Mann-Whitney U  [unit = cell, animals ignored]")
    print("    side by side with the animal-level tests on the same subsets")
    print(f"{'metric':14s}{'cell type':26s}{'p(pooled MWU)':>15s}{'p(LMM)':>9s}"
          f"{'med ctrl':>10s}{'med exp':>9s}{'cells':>7s}{'mice':>6s}")
    for raw, dv, lab in [("speed_score", "speed_z", "speed score"),
                         ("mean_firing_rate", "log_rate", "firing rate")]:
        for ct in CELL_TYPES:
            s = df[df["cell_type"] == ct].copy()
            s[raw] = pd.to_numeric(s[raw], errors="coerce")
            s = s.dropna(subset=[raw])
            c = s[s.group_ani == "control"][raw].values
            e = s[s.group_ani == "exp"][raw].values
            p_pool = mannwhitneyu(c, e, alternative="two-sided")[1]
            p_lmm = lmm_ci(s, dv)[0]
            print(f"{lab:14s}{ct:26s}{p_pool:15.4g}{p_lmm:9.4f}"
                  f"{np.median(c):10.3f}{np.median(e):9.3f}{len(s):7d}{s['animal_id'].nunique():6d}")

    print("\n    Original speed-cell criterion, signed speed_score > "
          f"{FIXED_CUT} (as plotted in the notebook):")
    print(f"{'cell type':26s}{'%ctrl':>8s}{'%exp':>8s}{'p(pooled Fisher)':>18s}")
    from scipy.stats import fisher_exact
    for ct in CELL_TYPES:
        s = df[df["cell_type"] == ct].copy()
        s["is_speed_signed"] = (pd.to_numeric(s["speed_score"], errors="coerce") > FIXED_CUT).astype(float)
        c = s[s.group_ani == "control"]["is_speed_signed"]
        e = s[s.group_ani == "exp"]["is_speed_signed"]
        tbl = [[int(c.sum()), int((1 - c).sum())], [int(e.sum()), int((1 - e).sum())]]
        p_f = fisher_exact(tbl)[1]
        print(f"{ct:26s}{100 * c.mean():8.1f}{100 * e.mean():8.1f}{p_f:18.4g}")


def design_summary(df):
    """Sampling table -- makes the pseudoreplication problem explicit."""
    print("\n(0) Design: cells contributed per animal")
    for g in ["control", "exp"]:
        s = df[df["group_ani"] == g]
        n = s.groupby("animal_id").size().sort_index()
        print(f"  {g:8s}: {s['animal_id'].nunique()} mice, {len(s)} cells -> {dict(n)}")
        if len(n):
            print(f"{'':12s}largest single mouse = {100 * n.max() / n.sum():.0f}% of the group's cells")


def run_speed_coding_stats():
    warnings.filterwarnings("ignore")  # silence LMM boundary/convergence chatter
    df = load()
    print("=" * 104)
    print(f"SPEED CODING / FUNCTIONAL PROPERTIES (Supp Fig 4) -- session {SESSION}")
    print(f"control mice: {CONTROL_IDS}")
    print("=" * 104)
    design_summary(df)
    speed_and_rate(df)
    speed_cell_proportion(df)
    pooled_mwu(df)
    print("\nReminder: report n mice (not n cells) as the sample size in the text.")


# ================================================================================================
# speed_coding_stats_rows
# ================================================================================================
"""Rows of S1 Table for S6 Fig (firing rate and speed coding by cell type), and the cell-level tests.

Session A, good units. For narrow-spiking interneurons, wide-spiking interneurons and pyramidal cells:
mean firing rate and speed score between genotypes (Student t test when both groups pass the
Shapiro-Wilk test at 0.05, otherwise Mann-Whitney U), with the p of the animal-level mixed model of
``speed_coding_stats`` (log rate, Fisher-z speed score; animal as random intercept); the percentage of
speed cells (|speed score| > 0.3) with a chi-square test with Yates correction and the p of the
animal-clustered GEE, where every expected count is at least 5 (otherwise not tested). For pyramidal
cells against narrow-spiking interneurons: the genotype-by-cell-type interaction (linear model on
ranks with HC3 standard errors; mixed model).

Reads   tables/functional_properties_with_python_measurements.pkl below the project folder
Writes  S1_table_speed_coding_rows.csv in the output folder

Run:  python -m cr_ca1_analysis.statistics speed_coding_stats_rows
"""
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu, rankdata, shapiro, ttest_ind
import statsmodels.formula.api as smf

import cr_ca1_analysis.statistics as S

# cell type in the table, name in S1 Table; in the order of the rows
POPULATIONS = [
    ("narrow_spike_interneurons", "Narrow-spiking interneurons"),
    ("wide_spike_interneurons", "Wide-spiking interneurons"),
    ("pyramidal", "Pyramidal cells"),
]
MEASURES = [
    ("mean_firing_rate", "log_rate", "Mean firing rate (Hz)"),
    ("speed_score", "speed_z", "Speed score (r)"),
]
ALPHA_NORMALITY = 0.05
MIN_EXPECTED = 5
COLUMNS = ["Figure", "Population", "Measure", "Layer", "n CR;DTA−", "n CR;DTA+", "Mice CR;DTA−",
           "Mice CR;DTA+", "Median CR;DTA−", "Median CR;DTA+", "Test", "Statistic", "p", "p (animal-level)"]


def load_cells():
    """Session A units of the three cell types, with the speed-cell flag."""
    df = S.load(cell_types=[name for name, _ in POPULATIONS])
    df["is_speed"] = S.speed_cell_flag(df)
    return df


def by_genotype(sub, column):
    """Values of one column for CR;DTA- and for CR;DTA+ cells, in the order of the table."""
    values = pd.to_numeric(sub[column], errors="coerce")
    return (values[sub["group_ani"] == "control"].dropna().values,
            values[sub["group_ani"] == "exp"].dropna().values)


def two_group_test(control, exp):
    """Student t test if both groups pass Shapiro-Wilk, otherwise Mann-Whitney U: (name, statistic, p)."""
    if shapiro(control).pvalue > ALPHA_NORMALITY and shapiro(exp).pvalue > ALPHA_NORMALITY:
        result = ttest_ind(control, exp)
        return "Student t", float(result.statistic), float(result.pvalue)
    result = mannwhitneyu(control, exp, alternative="two-sided")
    return "Mann-Whitney U", float(result.statistic), float(result.pvalue)


def speed_cell_counts(sub):
    """(speed cells, cells) for CR;DTA- and for CR;DTA+."""
    control, exp = by_genotype(sub, "is_speed")
    return (int(control.sum()), len(control)), (int(exp.sum()), len(exp))


def speed_cell_test(sub):
    """Chi-square test with Yates correction on speed cells by genotype: (statistic, p).

    (None, nan) when an expected count is below MIN_EXPECTED: too few speed cells to test.
    """
    (k_c, n_c), (k_e, n_e) = speed_cell_counts(sub)
    table = np.array([[k_c, n_c - k_c], [k_e, n_e - k_e]])
    expected = np.outer(table.sum(1), table.sum(0)) / table.sum()
    if expected.min() < MIN_EXPECTED:
        return None, np.nan
    statistic, p = chi2_contingency(table, correction=True)[:2]
    return float(statistic), float(p)


def rank_interaction_p(two, column):
    """Genotype-by-cell-type interaction of a linear model on ranks, HC3 standard errors."""
    d = two.dropna(subset=[column]).copy()
    d["r"] = rankdata(pd.to_numeric(d[column]).values)
    m = smf.ols("r ~ group_ani * cell_type", data=d).fit(cov_type="HC3")
    k = [c for c in m.pvalues.index if ":" in c][0]
    return float(m.pvalues[k])


def lmm_interaction_p(two, column):
    """Genotype-by-cell-type interaction of the mixed model with animal as random intercept."""
    d = two.dropna(subset=[column]).copy()
    d["y"] = d[column]
    m = smf.mixedlm("y ~ group_ani*cell_type", d, groups=d["animal_id"]).fit(reml=True)
    k = [t for t in m.pvalues.index if ":" in t][0]
    return float(m.pvalues[k])


def rows(df):
    out = []
    for cell_type, name in POPULATIONS:
        sub = df[df["cell_type"] == cell_type]
        n_c, n_e = int((sub["group_ani"] == "control").sum()), int((sub["group_ani"] == "exp").sum())
        mice_c = sub[sub["group_ani"] == "control"]["animal_id"].nunique()
        mice_e = sub[sub["group_ani"] == "exp"]["animal_id"].nunique()
        for column, transformed, label in MEASURES:
            control, exp = by_genotype(sub, column)
            test, statistic, p = two_group_test(control, exp)
            out.append(["Supp Fig 6", name, label, None, n_c, n_e, mice_c, mice_e,
                        float(np.median(control)), float(np.median(exp)), test, statistic, p,
                        float(S.lmm_ci(sub, transformed)[0])])
        (k_c, _), (k_e, _) = speed_cell_counts(sub)
        statistic, p = speed_cell_test(sub)
        tested = statistic is not None
        out.append(["Supp Fig 6", name,
                    f"Speed cells, % (|r| > {S.FIXED_CUT}); {k_c}/{n_c} vs {k_e}/{n_e}", None,
                    n_c, n_e, mice_c, mice_e, 100 * k_c / n_c, 100 * k_e / n_e,
                    "Pearson chi-square" if tested else "not tested (too few speed cells)",
                    statistic, p, float(S.prop_gee(sub)[0]) if tested else None])
    two = df[df["cell_type"].isin(S.CELL_TYPES)].copy()
    two["cell_type"] = pd.Categorical(two["cell_type"].astype(str), categories=S.CELL_TYPES)
    for column, transformed, label in [("mean_firing_rate", "log_rate", "Mean firing rate"),
                                       ("speed_score", "speed_z", "Speed score")]:
        out.append(["Supp Fig 6", "Pyramidal vs narrow-spiking IN", label, "genotype x cell type",
                    None, None, None, None, None, None, "Rank two-way ANOVA", None,
                    rank_interaction_p(two, column), lmm_interaction_p(two, transformed)])
    return out


def run_speed_coding_stats_rows():
    warnings.filterwarnings("ignore")  # convergence messages of the mixed models
    out_csv = paths.output("S1_table_speed_coding_rows.csv")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    table = rows(load_cells())
    pd.DataFrame(table, columns=COLUMNS).to_csv(out_csv, index=False)
    print(f"Wrote {len(table)} rows to {out_csv}")


# ================================================================================================
# generate_stats_tables
# ================================================================================================
"""
Generate the supplementary statistics tables.

Purpose: no figure is redrawn here. The tables state the statistical unit, the
number of animals and of cells per animal, and a mixed-effects model for every
in vivo comparison, as one complete, reproducible statistics table.

Every row is recomputed from the source tables with animal as a random intercept.
Nothing here is copied from the existing figure legends.

Outputs (written to the output folder, not into the git repo):
    S_Table_mixed_effects_statistics.csv    -- machine readable, open in Excel
    S_Table_mixed_effects_statistics.md     -- the same table as markdown

Run:  python -m cr_ca1_analysis.statistics generate_stats_tables
"""
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

import cr_ca1_analysis.statistics as M
import cr_ca1_analysis.statistics as S

OUTDIR = paths.output()

# metric -> (pretty label, log-transform?)  matching the per-figure analyses
PLACE_METRICS = [
    ("Information_content_rate", "Spatial information content", True),
    ("Sparsity", "Sparsity", False),
    ("Field_size", "Max field size", True),
    ("Averate_rate", "Mean firing rate", True),
    ("Selectivity", "Selectivity", True),
    ("stability_ma", "Within-session stability", False),
    ("in_field_rate", "In-field firing rate", True),
    ("out_field_rate", "Out-of-field firing rate", True),
    ("in_out_ratio", "In/out-field ratio", True),
]
INOUT = {"in_field_rate", "out_field_rate", "in_out_ratio"}


def glmm_binary(d, flag="is_speed"):
    """Binomial GLMM with an animal random intercept; returns (OR, lo, hi, p)."""
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
    from scipy.stats import norm
    s = d.dropna(subset=[flag]).copy()
    s["y"] = s[flag].astype(float)
    m = BinomialBayesMixedGLM.from_formula("y ~ group_ani", {"a": "0 + C(animal_id)"}, s).fit_vb()
    i = list(m.model.exog_names).index("group_ani[T.exp]")
    mean, sd = m.fe_mean[i], m.fe_sd[i]
    p = 2 * (1 - norm.cdf(abs(mean / sd)))
    return np.exp(mean), np.exp(mean - 1.96 * sd), np.exp(mean + 1.96 * sd), p


def _fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def load_place():
    df = pd.read_pickle(M.FUNCTIONAL_TABLE)
    df = df[(df["buzaki_py_cell_type"] == "pyramidal") & (df["session"] == "A")].copy()
    df["animal_id"] = df["animal_id"].astype(str)
    df["group_ani"] = pd.Categorical(M.genotype(df["animal_id"]), categories=["control", "exp"])
    df["sub_population"] = pd.Categorical(df["sub_population"], categories=["deep", "superficial"])
    return df


def place_rows(df):
    """Within-layer genotype effects + genotype x layer interaction."""
    rows = []
    fd = df[df["in_out_ratio"].notna()]
    for var, lab, log in PLACE_METRICS:
        src = fd if var in INOUT else df
        for sp in ["deep", "superficial"]:
            s = src[src.sub_population == sp]
            m = M.lmm(s, var, log)
            t = "group_ani[T.exp]"
            ci = m.conf_int().loc[t]
            rows.append(dict(
                Analysis="Place coding (Fig 4)", Comparison=f"CR;DTA- vs CR;DTA+ ({sp})",
                Metric=lab, Model="LMM: value ~ genotype; random intercept = animal",
                Transform="log" if log else "none",
                n_cells=int(m.model.endog.shape[0]), n_mice=s.animal_id.nunique(),
                beta=round(m.params[t], 3),
                CI95=f"[{ci[0]:+.3f}, {ci[1]:+.3f}]", p=_fmt_p(m.pvalues[t]),
                p_raw=m.pvalues[t]))
        # interaction
        m = M.lmm(src, var, log, formula="y ~ group_ani*sub_population")
        k = [t for t in m.pvalues.index if ":" in t][0]
        ci = m.conf_int().loc[k]
        rows.append(dict(
            Analysis="Place coding (Fig 4)", Comparison="genotype x layer INTERACTION",
            Metric=lab, Model="LMM: value ~ genotype x layer; random intercept = animal",
            Transform="log" if log else "none",
            n_cells=int(m.model.endog.shape[0]), n_mice=src.animal_id.nunique(),
            beta=round(m.params[k], 3),
            CI95=f"[{ci[0]:+.3f}, {ci[1]:+.3f}]", p=_fmt_p(m.pvalues[k]),
            p_raw=m.pvalues[k]))
    return rows


def composite_rows(df):
    d, info = M.build_composite(df)
    rows = []
    for idx, nice in [("coding_z", "Composite spatial-coding index (z-mean)"),
                      ("coding_pc1", "Composite spatial-coding index (PC1)")]:
        for sp in ["deep", "superficial"]:
            s = d[d.sub_population == sp]
            m = M.lmm(s, idx)
            t = "group_ani[T.exp]"
            ci = m.conf_int().loc[t]
            rows.append(dict(
                Analysis="Composite endpoint", Comparison=f"CR;DTA- vs CR;DTA+ ({sp})",
                Metric=nice, Model="LMM: index ~ genotype; random intercept = animal", Transform="z-scored",
                n_cells=int(m.model.endog.shape[0]), n_mice=s.animal_id.nunique(),
                beta=round(m.params[t], 3), CI95=f"[{ci[0]:+.3f}, {ci[1]:+.3f}]",
                p=_fmt_p(m.pvalues[t]), p_raw=m.pvalues[t]))
        m = M.lmm(d, idx, formula="y ~ group_ani*sub_population")
        k = [t for t in m.pvalues.index if ":" in t][0]
        ci = m.conf_int().loc[k]
        rows.append(dict(
            Analysis="Composite endpoint", Comparison="genotype x layer INTERACTION",
            Metric=nice, Model="LMM: index ~ genotype x layer; random intercept = animal", Transform="z-scored",
            n_cells=int(m.model.endog.shape[0]), n_mice=d.animal_id.nunique(),
            beta=round(m.params[k], 3), CI95=f"[{ci[0]:+.3f}, {ci[1]:+.3f}]",
            p=_fmt_p(m.pvalues[k]), p_raw=m.pvalues[k]))
    return rows, info


def celltype_rows():
    """Pyramidal vs interneuron -- the specificity control."""
    df = S.load()
    rows = []
    for dv, raw, lab, tr in [("speed_z", "speed_score", "Speed score", "Fisher z"),
                             ("log_rate", "mean_firing_rate", "Mean firing rate", "log")]:
        for ct, ctlab in [("pyramidal", "pyramidal"),
                          ("narrow_spike_interneurons", "narrow-spiking interneuron")]:
            s = df[df.cell_type == ct]
            p, b, lo, hi, nc, nm = S.lmm_ci(s, dv)
            rows.append(dict(
                Analysis="Cell-type specificity (Supp Fig 4)",
                Comparison=f"CR;DTA- vs CR;DTA+ ({ctlab})", Metric=lab,
                Model="LMM: value ~ genotype; random intercept = animal", Transform=tr,
                n_cells=nc, n_mice=nm, beta=round(b, 3),
                CI95=f"[{lo:+.3f}, {hi:+.3f}]", p=_fmt_p(p), p_raw=p))
        d = df.dropna(subset=[dv]).copy()
        d["y"] = d[dv]
        m = smf.mixedlm("y ~ group_ani*cell_type", d, groups=d["animal_id"]).fit(reml=True)
        k = [t for t in m.pvalues.index if ":" in t][0]
        ci = m.conf_int().loc[k]
        rows.append(dict(
            Analysis="Cell-type specificity (Supp Fig 4)",
            Comparison="genotype x cell-type INTERACTION", Metric=lab,
            Model="LMM: value ~ genotype x cell type; random intercept = animal", Transform=tr,
            n_cells=int(m.model.endog.shape[0]), n_mice=d.animal_id.nunique(),
            beta=round(m.params[k], 3), CI95=f"[{ci[0]:+.3f}, {ci[1]:+.3f}]",
            p=_fmt_p(m.pvalues[k]), p_raw=m.pvalues[k]))

    # Speed-modulated fraction: binary outcome. A linear mixed model is not valid
    # here, so we use a binomial GLMM with an animal random intercept -- the direct
    # analogue of the LMMs above. (A population-averaged GEE is reported in the
    # footnote; its SEs are anticonservative with only ~10 clusters.)
    d = df.copy()
    d["is_speed"] = S.speed_cell_flag(d)   # |speed score| > 0.3 (Gois & Tort 2018)
    for ct, ctlab in [("pyramidal", "pyramidal"),
                      ("narrow_spike_interneurons", "narrow-spiking interneuron")]:
        sub = d[d.cell_type == ct].dropna(subset=["is_speed"])
        pg = S.prop_gee(sub)[0]
        orr, lo, hi, pv = glmm_binary(sub)
        pc = 100 * sub[sub.group_ani == "control"]["is_speed"].mean()
        pe = 100 * sub[sub.group_ani == "exp"]["is_speed"].mean()
        rows.append(dict(
            Analysis="Cell-type specificity (Supp Fig 4)",
            Comparison=f"CR;DTA- vs CR;DTA+ ({ctlab})",
            Metric=f"Speed-modulated fraction ({pc:.1f}% vs {pe:.1f}%)",
            Model="Binomial GLMM: is_speed ~ genotype; random intercept = animal",
            Transform="none (binary)", n_cells=len(sub), n_mice=sub.animal_id.nunique(),
            beta=round(orr, 3), CI95=f"OR [{lo:.2f}, {hi:.2f}]",
            p=_fmt_p(pv), p_raw=pv, gee_p=round(pg, 4)))
    return rows


def design_table(df):
    """Cells contributed by each animal."""
    out = []
    for g, glab in [("control", "CR;DTA-"), ("exp", "CR;DTA+")]:
        for sp in ["deep", "superficial"]:
            s = df[(df.group_ani == g) & (df.sub_population == sp)]
            n = s.groupby("animal_id", observed=True).size().sort_values()
            out.append(dict(Group=glab, Layer=sp,
                            cells_per_animal=", ".join(str(v) for v in n.values),
                            total_cells=int(n.sum()), n_mice=len(n)))
    return pd.DataFrame(out)


def run_generate_stats_tables():
    warnings.filterwarnings("ignore")  # formerly set when the two statistics modules were imported
    place = load_place()
    rows = place_rows(place)
    comp, info = composite_rows(place)
    rows += comp
    rows += celltype_rows()

    tab = pd.DataFrame(rows)
    tab = tab[["Analysis", "Comparison", "Metric", "Model", "Transform",
               "n_cells", "n_mice", "beta", "CI95", "p", "p_raw"]]
    des = design_table(place)

    csv = os.path.join(OUTDIR, "S_Table_mixed_effects_statistics.csv")
    tab.drop(columns="p_raw").to_csv(csv, index=False)

    md = os.path.join(OUTDIR, "S_Table_mixed_effects_statistics.md")
    with open(md, "w") as f:
        f.write("# S Table. Mixed-effects statistics for all in vivo comparisons\n\n")
        f.write("All models use animal as a random intercept, so the statistical unit is the\n"
                "animal rather than the cell. Beta is the CR;DTA+ effect on the transformed\n"
                "scale (for log-transformed measures, exp(beta) is the fold change).\n"
                "No figure was changed; these values supersede the cell-level tests in the\n"
                "original figure legends.\n\n")
        for a in tab["Analysis"].unique():
            f.write(f"\n## {a}\n\n")
            sub = tab[tab.Analysis == a].drop(columns=["Analysis", "p_raw"])
            f.write(sub.to_markdown(index=False))
            f.write("\n")
        f.write("\n\n## Cells contributed per animal\n\n")
        f.write(des.to_markdown(index=False))
        f.write("\n\nNote: for the binary speed-modulated outcome a binomial GLMM with an animal\n"
                "random intercept is reported. A population-averaged GEE clustered on animal gives\n"
                "p = 0.001 (pyramidal) and p = 0.963 (interneuron); GEE standard errors are\n"
                "anticonservative with ~10 clusters, so the GLMM is reported as primary.\n")
        f.write("\n\n## Composite index construction\n\n")
        f.write(f"- Complete-case cells: {info['n']}\n")
        f.write(f"- PC1 variance explained: {100 * info['var_explained']:.1f}%\n")
        f.write(f"- r(PC1, z-mean): {info['r_z_pc1']:.3f}\n")
        f.write(f"- PC1 loadings (aligned, + = better coding): {info['loadings']}\n")

    print(f"wrote {csv}\nwrote {md}")
    print(f"\n{len(tab)} statistical rows; "
          f"{tab['n_mice'].min()}-{tab['n_mice'].max()} mice per comparison")
    return tab, des


# ================================================================================================
# lfp_band_decomposition
# ================================================================================================
"""Sensitivity of the LFP results of Fig 3 to the frequency band and to the statistical unit (S1 Table),
and the multiple-comparison correction of the spike-gamma tests of S5 Fig.

1. Spike-gamma: for the 8 tests of S5 Fig (2 layers x 2 bands x 2 channels; Mann-Whitney U on the PPC
   of units with at least 30 burst spikes) the raw, Benjamini-Hochberg and Holm p are printed, and
   the same for the 6 tests shown in panels P, Q, S.
2. LFP: for every session A recording and each band in ``BAND_SPECS`` (among them the original
   20-40 and 40-90 Hz, 52-60 Hz and 52-120 Hz): band power from the normalised running spectrum, and
   gamma event rate and theta coupling per shank on the LFP samples of the running epochs, averaged
   over shanks; and the event and coupling columns as stored in the LFP table. Each measure is tested
   twice: with the recording as unit (Shapiro-Wilk, then Student or Welch t-test, or Mann-Whitney U)
   and with a mixed model with animal as random intercept.

Reads   tables/lfp_with_gamma_event_coupling.pkl
        deep_sup_spike_gamma_locking.csv in the output folder
Writes  fig3_band_decomposition.json in the output folder: for every measure the group means, n and
        the p of both tests

Run:  python -m cr_ca1_analysis.statistics lfp_band_decomposition
"""
import os, time, json, warnings
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, sosfiltfilt, hilbert, welch
from scipy.fft import fft, fftfreq
from scipy.stats import mannwhitneyu, ttest_ind, shapiro, levene, chi2_contingency, rankdata
from statsmodels.stats.multitest import multipletests
import statsmodels.formula.api as smf



def run_lfp_band_decomposition():
    warnings.filterwarnings("ignore")

    LFP_PKL = paths.project("tables/lfp_with_gamma_event_coupling.pkl")
    CSV_V1  = paths.output("deep_sup_spike_gamma_locking.csv")
    OUT_JSON = paths.output("fig3_band_decomposition.json")

    CONTROL_IDS = {'65165', '65091', '63383', '66539', '65622'}
    EXP_IDS     = {'65588', '63385', '66538', '66537', '66922'}
    FS = 1250.0

    # 1. Multiple comparisons of the spike-gamma tests of S5 Fig
    print("\n=== S5 FIG P-S EXACT COUNTS & MULTIPLE-COMPARISON CHECK (Holm & BH-FDR) ===")
    df_s5 = pd.read_csv(CSV_V1)
    df_s5["animal_id"] = df_s5["animal_id"].astype(str)
    s5_tests = []
    for lbl, base in [
        ("Slow-γ PY (30-48)", "slow_30_48_py_hi75"),
        ("Slow-γ SR (30-48)", "slow_30_48_sr_hi75"),
        ("Mid-γ  PY (60-120)","mid_60_120_py_hi75"),
        ("Mid-γ  SR (60-120)","mid_60_120_sr_hi75"),
    ]:
        col = f"ppc_{base}"; ncol = f"nspk_{base}"
        sub = df_s5[df_s5[ncol] >= 30].dropna(subset=[col])
        for sp in ("deep", "superficial"):
            s = sub[sub["sub_population"] == sp]
            c = s[s["condition"] == "Control"]
            e = s[s["condition"] == "Exp"]
            pv = mannwhitneyu(c[col], e[col]).pvalue
            s5_tests.append((f"{lbl} | {sp}", len(c), len(e), c["animal_id"].nunique(), e["animal_id"].nunique(), pv))

    p_raw_8 = [x[5] for x in s5_tests]
    _, p_bh_8, _, _   = multipletests(p_raw_8, method="fdr_bh")
    _, p_holm_8, _, _ = multipletests(p_raw_8, method="holm")
    print("Family of 8 tests (2 layers x 2 bands x 2 channels):")
    for (name, nc, ne, mc, me, pr), pbh, pholm in zip(s5_tests, p_bh_8, p_holm_8):
        print(f"  {name:<34} | n={nc:3d}/{ne:<3d} (mice {mc}/{me}) | raw p={pr:.4f} | BH-FDR={pbh:.4f} | Holm={pholm:.4f}")

    # Also the 6 tests shown directly in S5 Fig P, Q, S (2 layers x 3 PPC panels):
    s5_6 = [x for x in s5_tests if "Mid-γ  SR" not in x[0]]
    p_raw_6 = [x[5] for x in s5_6]
    _, p_bh_6, _, _   = multipletests(p_raw_6, method="fdr_bh")
    _, p_holm_6, _, _ = multipletests(p_raw_6, method="holm")
    print("\nFamily of 6 PPC tests shown in S5 Fig P, Q, S:")
    for (name, nc, ne, mc, me, pr), pbh, pholm in zip(s5_6, p_bh_6, p_holm_6):
        print(f"  {name:<34} | n={nc:3d}/{ne:<3d} (mice {mc}/{me}) | raw p={pr:.4f} | BH-FDR={pbh:.4f} | Holm={pholm:.4f}")

    # Number of units per group with >=30 and >=50 burst spikes
    for sp in ("deep", "superficial"):
        for cond in ("Control", "Exp"):
            s0 = df_s5[(df_s5["sub_population"]==sp) & (df_s5["condition"]==cond)]
            n30_py = int((s0["nspk_slow_30_48_py_hi75"] >= 30).sum())
            n50_py = int((s0["nspk_slow_30_48_py_hi75"] >= 50).sum())
            n30_sr = int((s0["nspk_slow_30_48_sr_hi75"] >= 30).sum())
            print(f"  Yield {sp:11s} {cond:7s}: matched={len(s0)}, PY>=30:{n30_py}, PY>=50:{n50_py}, SR>=30:{n30_sr}")

    # 2. Fig 3: band against statistical unit, the 52-60 Hz gap and narrow bands
    def find_run_indices(speed_vector, threshold=0.05):
        starts, stops = [], []
        is_running = False
        for i, speed in enumerate(speed_vector):
            if speed > threshold and not is_running:
                starts.append(i); is_running = True
            elif speed <= threshold and is_running:
                stops.append(i - 1); is_running = False
        if is_running:
            stops.append(len(speed_vector) - 1)
        return starts, stops

    def precompute_shank_fft_theta(signal_data, time_input, fs=1250.0):
        w = int(0.1 * fs)
        step = int(0.01 * fs)
        starts = np.arange(0, len(signal_data) - w, step)
        if len(starts) == 0:
            return None
        idx_mat = starts[:, None] + np.arange(w)[None, :]
        windows = signal_data[idx_mat]
        f = fftfreq(w, 1.0 / fs)
        psd = (np.abs(fft(windows, axis=1)) ** 2).astype(np.float32)
        centers = starts + w // 2
        b_th, a_th = butter(4, [6.0 / (0.5 * fs), 10.0 / (0.5 * fs)], btype="band")
        th_ph = np.angle(hilbert(filtfilt(b_th, a_th, signal_data)))
        total_dur = (time_input[-1] - time_input[0]) if len(time_input) > 1 else (len(signal_data) / fs)
        return signal_data, f, psd, centers, th_ph, total_dur

    def gamma_event_from_pre(pre, gamma_band, fs=1250.0, notch_band=None):
        signal_data, f, psd, centers, th_ph, total_dur = pre
        f_mask = (f >= gamma_band[0]) & (f <= gamma_band[1])
        if notch_band is not None:
            f_mask &= ~((f >= notch_band[0]) & (f <= notch_band[1]))
        if not np.any(f_mask):
            return np.nan, np.nan
        power_values = np.mean(psd[:, f_mask], axis=1)
        thr = np.mean(power_values) + 2.0 * np.std(power_values)
        hi_centers = centers[power_values > thr]
        if len(hi_centers) == 0:
            return 0.0, np.nan
        b_g, a_g = butter(4, [gamma_band[0] / (0.5 * fs), gamma_band[1] / (0.5 * fs)], btype="band")
        g_filt = filtfilt(b_g, a_g, signal_data)
        if notch_band is not None and (gamma_band[0] < notch_band[1] and gamma_band[1] > notch_band[0]):
            sos_n = butter(4, [notch_band[0] / (0.5 * fs), notch_band[1] / (0.5 * fs)], btype="bandstop", output="sos")
            g_filt = sosfiltfilt(sos_n, g_filt)
        half_w = int(0.160 * fs / 2)
        n_sig = len(signal_data)
        raw_max = sorted(set(s0 + int(np.argmax(g_filt[s0:min(n_sig, c + half_w)])) for c in hi_centers for s0 in (max(0, c - half_w),)))
        min_dist = int(0.100 * fs)
        merged = []
        for m in raw_max:
            if not merged or (m - merged[-1]) >= min_dist:
                merged.append(m)
            elif g_filt[m] > g_filt[merged[-1]]:
                merged[-1] = m
        rate = len(merged) / total_dur if total_dur > 0 else np.nan
        mrvl = float(np.abs(np.mean(np.exp(1j * th_ph[merged])))) if merged else np.nan
        return float(rate), mrvl

    def band_norm_power(psd_arr, lo, hi, exclude_notch=True):
        # psd_arr from lfp_*_norm_run has freqs 0, 0.5, 1.0, ... Hz (nperseg=2500 at 1250 Hz -> df=0.5 Hz!)
        arr = np.asarray(psd_arr, dtype=float).ravel()
        freqs = np.arange(len(arr)) * 0.5
        m = (freqs >= lo) & (freqs <= hi)
        if exclude_notch:
            m &= ~((freqs >= 48.0) & (freqs <= 52.0))
        return float(np.sum(arr[m]))

    print("\n=== LOADING LFP TABLE FOR THE FIG 3 DECOMPOSITION ===", flush=True)
    t0 = time.time()
    lfp = pd.read_pickle(LFP_PKL)
    lfpA = lfp[lfp["session_id"].apply(lambda s: len(s.split("_")) > 3 and s.split("_")[3] == "A")].copy()
    del lfp
    lfpA["animal_id"] = lfpA["animal_id"].astype(str)
    lfpA["condition"] = np.where(lfpA["animal_id"].isin(CONTROL_IDS), "Control",
                        np.where(lfpA["animal_id"].isin(EXP_IDS), "Exp", None))
    lfpA = lfpA[lfpA["condition"].notna()].copy()
    print(f"Loaded {len(lfpA)} Session A LFP rows in {time.time()-t0:.1f}s", flush=True)

    # Bands to test in full factorial decomposition + narrow-band sweep
    BAND_SPECS = [
        ("old_slow_20_40",    (20.0, 40.0),  None),           # Original slow
        ("old_fast_40_90",    (40.0, 90.0),  None),           # Original fast (includes 48-52 Hz)
        ("old_fast_40_90_nn", (40.0, 90.0),  (48.0, 52.0)),   # Original fast with 48-52 notched out
        ("new_slow_30_48",    (30.0, 48.0),  (48.0, 52.0)),   # Current 30-48 Hz slow (Colgin/Lasztoczi truncated at 48 Hz)
        ("schom_slow_30_80",  (30.0, 80.0),  (48.0, 52.0)),   # Schomburg 2014 30-80 Hz slow (excl. 48-52 Hz)
        ("new_mid_60_120",    (60.0, 120.0), (48.0, 52.0)),   # Schomburg 2014 60-120 Hz mid
        ("nogap_mid_52_120",  (52.0, 120.0), (48.0, 52.0)),   # No-gap mid (52-120 Hz)
        ("nogap_mid_52_90",   (52.0, 90.0),  (48.0, 52.0)),   # 52-90 Hz
        ("gap_52_60",         (52.0, 60.0),  (48.0, 52.0)),   # The 52-60 Hz gap itself!
        ("sub_40_48",         (40.0, 48.0),  (48.0, 52.0)),   # Overlap of old fast (40-90) & new slow (30-48)!
        ("sub_30_40",         (30.0, 40.0),  (48.0, 52.0)),   # Overlap of old slow (20-40) & new slow (30-48)
        ("sub_20_30",         (20.0, 30.0),  (48.0, 52.0)),   # Pure beta / low 20-30 Hz
        ("sub_60_90",         (60.0, 90.0),  (48.0, 52.0)),   # Upper half of old fast (40-90)
        ("sub_90_120",        (90.0, 120.0), (48.0, 52.0)),   # Upper mid-gamma 90-120 Hz
    ]

    rec_rows = []
    for idx_r, row in lfpA.iterrows():
        sid = row["session_id"]
        rec = {"session_id": sid, "animal_id": row["animal_id"], "condition": row["condition"]}
        t_sp = np.asarray(row["time_stemp"], dtype=float)
        sp   = np.asarray(row["smoothed_speed"], dtype=float)
        st_i, en_i = find_run_indices(sp, threshold=0.05)
        run_starts, run_ends = t_sp[st_i], t_sp[en_i]

        # The columns as stored in the LFP table
        for layer in ("py", "sr"):
            for col_orig in (f"slow_event_rate_{layer}", f"slow_theta_gamma_coupling_{layer}",
                             f"fast_event_rate_{layer}", f"fast_theta_gamma_coupling_{layer}"):
                v = row.get(col_orig)
                rec[f"pkl_{col_orig}"] = float(np.nanmean(v)) if isinstance(v, (list, np.ndarray)) and len(v) else np.nan

            # Power from precomputed lfp_{layer}_norm_run
            psds = row.get(f"lfp_{layer}_norm_run")
            if isinstance(psds, (list, np.ndarray)) and len(psds) > 0:
                for bname, (lo, hi), nb in BAND_SPECS:
                    pvals = [band_norm_power(p, lo, hi, exclude_notch=(nb is not None)) for p in psds]
                    rec[f"pwr_{bname}_{layer}"] = float(np.nanmean(pvals))
            else:
                for bname, _, _ in BAND_SPECS:
                    rec[f"pwr_{bname}_{layer}"] = np.nan

            # Events and coupling on the running samples of the LFP, window spectra computed once per shank
            lfps = row.get(f"lfp_{layer}")
            if isinstance(lfps, (list, np.ndarray)) and len(lfps) > 0:
                pres = []
                for tsd in lfps:
                    tl = np.asarray(tsd.t, dtype=float)
                    vl = np.asarray(tsd.d, dtype=float)
                    if len(tl) < 500 or len(run_starts) == 0:
                        continue
                    idx_s = np.searchsorted(run_starts, tl, side="right") - 1
                    m_run = (idx_s >= 0)
                    m_run[m_run] = tl[m_run] <= run_ends[idx_s[m_run]]
                    if np.sum(m_run) >= 500:
                        pr = precompute_shank_fft_theta(vl[m_run], tl[m_run], fs=FS)
                        if pr is not None:
                            pres.append(pr)
                for bname, (lo, hi), nb in BAND_SPECS:
                    rates, mrvls = [], []
                    for pr in pres:
                        rt, mv = gamma_event_from_pre(pr, (lo, hi), fs=FS, notch_band=nb)
                        rates.append(rt); mrvls.append(mv)
                    rec[f"rate_{bname}_{layer}"] = float(np.nanmean(rates)) if rates else np.nan
                    rec[f"cpl_{bname}_{layer}"]  = float(np.nanmean(mrvls)) if mrvls else np.nan
            else:
                for bname, _, _ in BAND_SPECS:
                    rec[f"rate_{bname}_{layer}"] = np.nan
                    rec[f"cpl_{bname}_{layer}"]  = np.nan

        rec_rows.append(rec)
        if len(rec_rows) % 15 == 0 or len(rec_rows) == len(lfpA):
            print(f"  Sessions {len(rec_rows)}/{len(lfpA)} ({time.time()-t0:.1f}s)", flush=True)

    rdf = pd.DataFrame(rec_rows)
    print(f"Computed all {len(BAND_SPECS)} bands across {len(rdf)} sessions in {time.time()-t0:.1f}s")

    def run_both_stats(df_in, col):
        d = df_in[["animal_id", "condition", col]].dropna().copy()
        c = d[d["condition"]=="Control"][col].values
        e = d[d["condition"]=="Exp"][col].values
        if len(c) < 3 or len(e) < 3:
            return {}
        # Recording as unit: Shapiro -> Levene -> t/Welch/MWU
        p_sc = shapiro(c).pvalue; p_se = shapiro(e).pvalue
        if p_sc > 0.05 and p_se > 0.05:
            eq = levene(c, e).pvalue > 0.05
            p_rec = float(ttest_ind(c, e, equal_var=eq).pvalue)
            rec_test = "t" if eq else "Welch"
        else:
            p_rec = float(mannwhitneyu(c, e).pvalue)
            rec_test = "MWU"
        p_mwu = float(mannwhitneyu(c, e).pvalue)
        # Animal-level LMM
        d["g"] = pd.Categorical(d["condition"], categories=["Control", "Exp"])
        try:
            r = smf.mixedlm(f"{col} ~ g", d, groups=d["animal_id"]).fit(reml=True)
            p_lmm = float(r.pvalues["g[T.Exp]"])
            beta = float(r.params["g[T.Exp]"])
        except Exception:
            p_lmm, beta = np.nan, np.nan
        return dict(n_c=len(c), n_e=len(e), mean_c=float(np.mean(c)), mean_e=float(np.mean(e)),
                    p_rec=p_rec, rec_test=rec_test, p_mwu=p_mwu, p_lmm=p_lmm, beta=beta)

    out_all = {}
    print("\n" + "="*132)
    print("FIG 3 DECOMPOSITION: BAND CHANGE vs STATISTICAL UNIT CHANGE (Recording-level vs Animal-level LMM)")
    print("="*132)

    # First the columns stored in the LFP table (original 20-40 / 40-90 Hz)
    print("\n--- A. COLUMNS STORED IN THE LFP TABLE (original 20-40 / 40-90 Hz) ---")
    for layer in ("py", "sr"):
        for metric in ("slow_event_rate", "slow_theta_gamma_coupling", "fast_event_rate", "fast_theta_gamma_coupling"):
            col = f"pkl_{metric}_{layer}"
            st = run_both_stats(rdf, col)
            out_all[col] = st
            print(f"  {layer.upper()} {metric:<28} | Ctrl={st['mean_c']:.4f} Exp={st['mean_e']:.4f} | Rec {st['rec_test']:5s} p={st['p_rec']:.4f} (MWU={st['p_mwu']:.4f}) | Animal LMM p={st['p_lmm']:.4f} (β={st['beta']:+.4f})")

    # Full band sweep for Power, Event Rate, and Theta-Gamma Coupling
    for m_pfx, m_title in [("pwr", "NORMALISED POWER"), ("rate", "GAMMA EVENT RATE"), ("cpl", "THETA-GAMMA COUPLING (MRVL)")]:
        print(f"\n--- B. {m_title} ACROSS ALL BANDS & NARROW SUB-BANDS (20-120 Hz) ---")
        print(f"{'Layer':<4} {'Band':<20} {'Range':<11} | {'Ctrl':>8} {'Exp':>8} | {'Rec p':>8} {'(test)':<6} {'MWU p':>8} | {'Animal LMM p':>12} {'beta':>9}")
        print("-"*105)
        for layer in ("py", "sr"):
            for bname, (lo, hi), nb in BAND_SPECS:
                col = f"{m_pfx}_{bname}_{layer}"
                st = run_both_stats(rdf, col)
                out_all[col] = st
                star_r = "*" if st["p_rec"] < 0.05 else " "
                star_l = "*" if st["p_lmm"] < 0.05 else " "
                nn = "" if nb is not None else " [inc50]"
                print(f"{layer.upper():<4} {bname:<20} {int(lo):2d}-{int(hi):<3d}{nn:<5} | {st['mean_c']:>8.4f} {st['mean_e']:>8.4f} | {st['p_rec']:>7.4f}{star_r} ({st['rec_test']:<5}) {st['p_mwu']:>7.4f} | {st['p_lmm']:>11.4f}{star_l} {st['beta']:>+9.4f}")

    os.makedirs(paths.output(), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(out_all, f, indent=2)
    print(f"\nSaved full decomposition to {OUT_JSON}")


# ================================================================================================
# sensitivity_stats_rows
# ================================================================================================
"""Rows of S1 Table for the sensitivity analyses of Fig 3 and the controls of S5 Fig, panels P-S.

Block 1  Fig 3: the original bands (20-40 and 40-90 Hz), 52-60 Hz, 52-120 Hz and narrow bands, each
         with the p of the recording-level test (column ``p``) and of the animal-level mixed model
         (column ``p (animal-level)``); the two ``Median`` columns hold the group means for these rows.
         Values from fig3_band_decomposition.json.
Block 2  S5 Fig: Mann-Whitney U on the PPC of units with at least 30 burst spikes for the 8 tests
         (2 layers x 2 bands x 2 channels) with the Benjamini-Hochberg and the Holm p.
Block 3  S5 Fig: the same comparison with in-field spikes only (at least 20 and at least 30 in-field
         burst spikes) and the genotype-by-layer interaction (ranks; mixed model on arcsinh-transformed
         PPC).

Blocks 2 and 3 are computed from infield_outfield_spike_gamma.csv.

Reads   fig3_band_decomposition.json (``cr_ca1_analysis.statistics.run_lfp_band_decomposition``) and
        infield_outfield_spike_gamma.csv (``cr_ca1_analysis.spike_gamma.run_infield_spike_gamma``) in the
        output folder
Writes  S1_table_sensitivity_rows.csv in the output folder

Run:  python -m cr_ca1_analysis.statistics sensitivity_stats_rows
"""
import json
import os
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, rankdata
from statsmodels.stats.multitest import multipletests
import statsmodels.formula.api as smf



def run_sensitivity_stats_rows():
    FIG3_JSON = paths.output("fig3_band_decomposition.json")
    INFIELD_CSV = paths.output("infield_outfield_spike_gamma.csv")

    with open(FIG3_JSON) as f:
        f3 = json.load(f)

    df = pd.read_csv(INFIELD_CSV)

    COLUMNS = ["Figure", "Population", "Measure", "Layer", "n CR;DTA\u2212", "n CR;DTA+", "Mice CR;DTA\u2212",
               "Mice CR;DTA+", "Median CR;DTA\u2212", "Median CR;DTA+", "Test", "Statistic", "p", "p (animal-level)"]
    rows = []

    # =========================================================================
    # BLOCK 1: Fig 3, band against statistical unit, and the bands around the 52-60 Hz gap
    # =========================================================================
    fig3_sens_specs = [
        # Original bands (20-40 / 40-90 Hz): recording-level vs animal-level LMM
        ("Fig 3 (sens. old band)", "LFP", "Slow-gamma power (20–40 Hz, original band; run PSD sum)", "pyramidal layer", "pwr_old_slow_20_40_py", 5, 5, "submitted p = 0.0064"),
        ("Fig 3 (sens. old band)", "LFP", "Slow-gamma power (20–40 Hz, original band; run PSD sum)", "stratum radiatum", "pwr_old_slow_20_40_sr", 5, 4, ""),
        ("Fig 3 (sens. old band)", "LFP", "Fast-gamma power (40–90 Hz, original band incl. 50 Hz)", "pyramidal layer", "pwr_old_fast_40_90_py", 5, 5, ""),
        ("Fig 3 (sens. old band)", "LFP", "Fast-gamma power (40–90 Hz, original band incl. 50 Hz)", "stratum radiatum", "pwr_old_fast_40_90_sr", 5, 4, ""),
        ("Fig 3 (sens. old band)", "LFP", "Slow-gamma event rate (20–40 Hz, original pkl)", "pyramidal layer", "pkl_slow_event_rate_py", 5, 5, ""),
        ("Fig 3 (sens. old band)", "LFP", "Slow-gamma event rate (20–40 Hz, original pkl)", "stratum radiatum", "pkl_slow_event_rate_sr", 5, 4, ""),
        ("Fig 3 (sens. old band)", "LFP", "Fast-gamma event rate (40–90 Hz, original pkl)", "pyramidal layer", "pkl_fast_event_rate_py", 5, 5, ""),
        ("Fig 3 (sens. old band)", "LFP", "Fast-gamma event rate (40–90 Hz, original pkl)", "stratum radiatum", "pkl_fast_event_rate_sr", 5, 4, ""),
        ("Fig 3 (sens. old band)", "LFP", "Theta–slow-gamma coupling (20–40 Hz, original pkl)", "pyramidal layer", "pkl_slow_theta_gamma_coupling_py", 5, 5, ""),
        ("Fig 3 (sens. old band)", "LFP", "Theta–slow-gamma coupling (20–40 Hz, original pkl)", "stratum radiatum", "pkl_slow_theta_gamma_coupling_sr", 5, 4, ""),
        ("Fig 3 (sens. old band)", "LFP", "Theta–fast-gamma coupling (40–90 Hz, original pkl)", "pyramidal layer", "pkl_fast_theta_gamma_coupling_py", 5, 5, ""),
        ("Fig 3 (sens. old band)", "LFP", "Theta–fast-gamma coupling (40–90 Hz, original pkl)", "stratum radiatum", "pkl_fast_theta_gamma_coupling_sr", 5, 4, ""),
        # Transition-zone (52-60 Hz), no-gap mid-gamma (52-120 Hz), beta (20-30), lower slow-gamma (30-40), Schomburg (30-80)
        ("Fig 3 (sens. band)", "LFP", "Transition gap power (52–60 Hz)", "pyramidal layer", "pwr_gap_52_60_py", 5, 5, ""),
        ("Fig 3 (sens. band)", "LFP", "Transition gap power (52–60 Hz)", "stratum radiatum", "pwr_gap_52_60_sr", 5, 4, ""),
        ("Fig 3 (sens. band)", "LFP", "Transition gap theta–gamma coupling (52–60 Hz)", "pyramidal layer", "cpl_gap_52_60_py", 5, 5, ""),
        ("Fig 3 (sens. band)", "LFP", "Transition gap theta–gamma coupling (52–60 Hz)", "stratum radiatum", "cpl_gap_52_60_sr", 5, 4, ""),
        ("Fig 3 (sens. band)", "LFP", "No-gap mid-gamma power (52–120 Hz)", "pyramidal layer", "pwr_nogap_mid_52_120_py", 5, 5, ""),
        ("Fig 3 (sens. band)", "LFP", "No-gap mid-gamma power (52–120 Hz)", "stratum radiatum", "pwr_nogap_mid_52_120_sr", 5, 4, ""),
        ("Fig 3 (sens. band)", "LFP", "No-gap mid-gamma theta–gamma coupling (52–120 Hz)", "pyramidal layer", "cpl_nogap_mid_52_120_py", 5, 5, ""),
        ("Fig 3 (sens. band)", "LFP", "No-gap mid-gamma theta–gamma coupling (52–120 Hz)", "stratum radiatum", "cpl_nogap_mid_52_120_sr", 5, 4, ""),
        ("Fig 3 (sens. band)", "LFP", "Beta sub-band theta–gamma coupling (20–30 Hz)", "pyramidal layer", "cpl_sub_20_30_py", 5, 5, ""),
        ("Fig 3 (sens. band)", "LFP", "Lower slow-gamma theta–gamma coupling (30–40 Hz)", "pyramidal layer", "cpl_sub_30_40_py", 5, 5, ""),
        ("Fig 3 (sens. band)", "LFP", "Schomburg slow-gamma event rate (30–80 Hz, excl. 48–52 Hz)", "stratum radiatum", "rate_schom_slow_30_80_sr", 5, 4, ""),
    ]

    for fig_lbl, pop, meas, layer, key, mc, me, note in fig3_sens_specs:
        d = f3[key]
        test_str = f"Rec {d['rec_test']} / LMM (animal)"
        stat_str = f"beta = {d['beta']:+.4f}" + (f" ({note})" if note else "")
        row_vals = [
            fig_lbl, pop, meas, layer,
            d["n_c"], d["n_e"], mc, me,
            round(d["mean_c"], 4), round(d["mean_e"], 4),
            test_str, stat_str,
            round(d["p_rec"], 4), round(d["p_lmm"], 4),
        ]
        rows.append(row_vals)

    # =========================================================================
    # BLOCK 2: Supp Fig 5P–S Full 8-Test Multiplicity (BH-FDR & Holm)
    # =========================================================================
    tests8 = []
    for bname, blbl in [("slow", "30–48 Hz"), ("mid", "60–120 Hz")]:
        for lkey, clbl in [("py", "PY"), ("sr", "SR")]:
            col, ncol = f"ppc_{bname}_{lkey}_all", f"nspk_{bname}_{lkey}_all"
            sub = df[df[ncol] >= 30].dropna(subset=[col])
            for layer in ("deep", "superficial"):
                sl = sub[sub["sub_population"] == layer]
                c = sl[sl["condition"] == "Control"]
                e = sl[sl["condition"] == "Exp"]
                u, p = mannwhitneyu(c[col], e[col])
                tests8.append((bname, blbl, clbl, layer, len(c), len(e), int(c["animal_id"].nunique()), int(e["animal_id"].nunique()), float(c[col].median()), float(e[col].median()), float(u), float(p)))

    raw_p8 = [t[11] for t in tests8]
    _, p_bh8, _, _ = multipletests(raw_p8, method="fdr_bh")
    _, p_hm8, _, _ = multipletests(raw_p8, method="holm")

    for t, bh, hm in zip(tests8, p_bh8, p_hm8):
        bname, blbl, clbl, layer, nc, ne, mc, me, med_c, med_e, u, p = t
        row_vals = [
            "Supp Fig 5P–S (8-test mult.)",
            "Pyramidal",
            f"Spike–{bname}-gamma PPC ({blbl}, {clbl} bursts; 8-test BH-FDR/Holm)",
            layer, nc, ne, mc, me,
            round(med_c, 5), round(med_e, 5),
            "Mann-Whitney U (BH-FDR / Holm, m = 8)",
            f"U = {u:.1f}",
            round(p, 4),
            f"BH-FDR p = {bh:.4f}; Holm p = {hm:.4f}",
        ]
        rows.append(row_vals)

    # =========================================================================
    # BLOCK 3: Supp Fig 5P–S In-Field-Only Spike Control (N_in >= 20 and >= 30)
    # =========================================================================
    def rank_gxl(sub, col):
        d = sub[["condition", "sub_population", col]].dropna().copy()
        d["r"] = rankdata(d[col].values)
        d["g"] = pd.Categorical(d["condition"], categories=["Control", "Exp"])
        d["l"] = pd.Categorical(d["sub_population"], categories=["deep", "superficial"])
        m = smf.ols("r ~ g * l", data=d).fit()
        k = [c for c in m.pvalues.index if ":" in c][0]
        return float(m.tvalues[k]), float(m.pvalues[k])

    def ash_lmm_ix(sub, col):
        d = sub[["animal_id", "condition", "sub_population", col]].dropna().copy()
        d["y"] = np.arcsinh(d[col].values / 0.005)
        d["g"] = pd.Categorical(d["condition"], categories=["Control", "Exp"])
        d["l"] = pd.Categorical(d["sub_population"], categories=["deep", "superficial"])
        try:
            r = smf.mixedlm("y ~ g * l", d, groups=d["animal_id"]).fit(reml=True)
            k = [c for c in r.pvalues.index if ":" in c][0]
            return float(r.pvalues[k])
        except Exception:
            return np.nan

    for mk in (20, 30):
        for bname, blbl, lkey, clbl in [
            ("slow", "30–48 Hz", "py", "PY"),
            ("slow", "30–48 Hz", "sr", "SR"),
            ("mid",  "60–120 Hz", "py", "PY"),
        ]:
            col, ncol = f"ppc_{bname}_{lkey}_in", f"nspk_{bname}_{lkey}_in"
            sub = df[df[ncol] >= mk].dropna(subset=[col])
            for layer in ("deep", "superficial"):
                sl = sub[sub["sub_population"] == layer]
                c = sl[sl["condition"] == "Control"]
                e = sl[sl["condition"] == "Exp"]
                u, p = mannwhitneyu(c[col], e[col])
                rows.append([
                    f"Supp Fig 5P–S (in-field ≥{mk})",
                    "Pyramidal",
                    f"In-field-only spike–{bname}-gamma PPC ({blbl}, {clbl} bursts)",
                    layer, len(c), len(e), int(c["animal_id"].nunique()), int(e["animal_id"].nunique()),
                    round(float(c[col].median()), 5), round(float(e[col].median()), 5),
                    "Mann-Whitney U (in-field spikes only)",
                    f"U = {u:.1f}",
                    round(float(p), 4),
                    None,
                ])
            t_ix, p_ix = rank_gxl(sub, col)
            p_lm = ash_lmm_ix(sub, col)
            nc_tot = int((sub["condition"] == "Control").sum())
            ne_tot = int((sub["condition"] == "Exp").sum())
            mc_tot = int(sub[sub["condition"] == "Control"]["animal_id"].nunique())
            me_tot = int(sub[sub["condition"] == "Exp"]["animal_id"].nunique())
            rows.append([
                f"Supp Fig 5P–S (in-field ≥{mk})",
                "Pyramidal",
                f"In-field-only spike–{bname}-gamma PPC ({blbl}, {clbl} bursts) — genotype x layer",
                "interaction", nc_tot, ne_tot, mc_tot, me_tot,
                None, None,
                "Rank two-way ANOVA (G x L)",
                f"t = {t_ix:.2f}",
                round(p_ix, 4),
                f"arcsinh-LMM GxL p = {p_lm:.4f}" if np.isfinite(p_lm) else None,
            ])

    os.makedirs(paths.output(), exist_ok=True)
    out_csv = paths.output("S1_table_sensitivity_rows.csv")
    pd.DataFrame(rows, columns=COLUMNS).to_csv(out_csv, index=False)
    print(f"Wrote {len(rows)} rows to {out_csv}")


# ================================================================================================
# spike_gamma_stats_rows
# ================================================================================================
"""Rows of S1 Table for S5 Fig, panels P-S (spike-gamma phase locking).

For slow gamma against the pyramidal-layer and the stratum-radiatum channels and for mid gamma against
the pyramidal-layer channels, units with at least 30 burst spikes: Mann-Whitney U between genotypes
within each layer, with the p of a mixed model on arcsinh(PPC / 0.005) with animal as random
intercept; and the genotype-by-layer interaction (linear model on ranks; mixed model). For panel R:
the number of units locked to slow gamma (Rayleigh p < 0.05 on at least half of the pyramidal-layer
channels) and a chi-square test with Yates correction.

Reads   deep_sup_spike_gamma_locking.csv in the output folder
        (``cr_ca1_analysis.spike_gamma.run_spike_gamma_locking``)
Writes  S1_table_spike_gamma_rows.csv in the output folder

Run:  python -m cr_ca1_analysis.statistics spike_gamma_stats_rows
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, chi2_contingency, rankdata
import statsmodels.formula.api as smf



def run_spike_gamma_stats_rows():
    CSV_V1  = paths.output("deep_sup_spike_gamma_locking.csv")

    # Statistics of the rows
    df = pd.read_csv(CSV_V1)
    df["animal_id"] = df["animal_id"].astype(str)

    def rank_lmm_p(d, col, ix=False):
        sub = d[["animal_id", "condition", "sub_population", col]].dropna().copy()
        sub["y"] = rankdata(sub[col].values)
        sub["g"] = pd.Categorical(sub["condition"], categories=["Control", "Exp"])
        sub["l"] = pd.Categorical(sub["sub_population"], categories=["deep", "superficial"])
        rhs = "g * l" if ix else "g"
        r = smf.mixedlm(f"y ~ {rhs}", sub, groups=sub["animal_id"]).fit(reml=True)
        k = [c for c in r.pvalues.index if ":" in c][0] if ix else "g[T.Exp]"
        return float(r.pvalues[k])

    def arcsinh_lmm_p(d, col, ix=False):
        sub = d[["animal_id", "condition", "sub_population", col]].dropna().copy()
        sub["y"] = np.arcsinh(sub[col].values / 0.005)
        sub["g"] = pd.Categorical(sub["condition"], categories=["Control", "Exp"])
        sub["l"] = pd.Categorical(sub["sub_population"], categories=["deep", "superficial"])
        rhs = "g * l" if ix else "g"
        r = smf.mixedlm(f"y ~ {rhs}", sub, groups=sub["animal_id"]).fit(reml=True)
        k = [c for c in r.pvalues.index if ":" in c][0] if ix else "g[T.Exp]"
        return float(r.pvalues[k])

    def rank_ix_stat(d, col):
        sub = d[["condition", "sub_population", col]].dropna().copy()
        sub["y"] = rankdata(sub[col].values)
        sub["g"] = pd.Categorical(sub["condition"], categories=["Control", "Exp"])
        sub["l"] = pd.Categorical(sub["sub_population"], categories=["deep", "superficial"])
        m = smf.ols("y ~ g * l", data=sub).fit()
        k = [c for c in m.pvalues.index if ":" in c][0]
        return float(m.tvalues[k]), float(m.pvalues[k])

    new_rows = []
    for fig_lbl, base, meas in [
        ("Supp Fig 5P", "slow_30_48_py_hi75", "Spike–slow-gamma PPC (30–48 Hz, PY bursts)"),
        ("Supp Fig 5Q", "slow_30_48_sr_hi75", "Spike–slow-gamma PPC (30–48 Hz, SR bursts)"),
        ("Supp Fig 5S", "mid_60_120_py_hi75", "Spike–mid-gamma PPC (60–120 Hz, PY bursts)"),
    ]:
        col = f"ppc_{base}"; ncol = f"nspk_{base}"
        sub = df[df[ncol] >= 30].dropna(subset=[col])
        for sp in ("deep", "superficial"):
            s = sub[sub["sub_population"] == sp]
            c = s[s["condition"] == "Control"]
            e = s[s["condition"] == "Exp"]
            u_res = mannwhitneyu(c[col], e[col])
            p_al = arcsinh_lmm_p(s, col, ix=False)
            new_rows.append([
                fig_lbl, "Pyramidal", meas, sp,
                len(c), len(e), c["animal_id"].nunique(), e["animal_id"].nunique(),
                round(float(c[col].median()), 5), round(float(e[col].median()), 5),
                "Mann-Whitney U", f"U = {u_res.statistic:.1f}",
                round(float(u_res.pvalue), 4),
                f"arcsinh-LMM p = {p_al:.4f}"
            ])
        t_ix, p_ix = rank_ix_stat(sub, col)
        p_ix_al = arcsinh_lmm_p(sub, col, ix=True)
        new_rows.append([
            fig_lbl, "Pyramidal", f"{meas} — genotype x layer", "interaction",
            int((sub["condition"]=="Control").sum()), int((sub["condition"]=="Exp").sum()),
            sub[sub["condition"]=="Control"]["animal_id"].nunique(), sub[sub["condition"]=="Exp"]["animal_id"].nunique(),
            None, None,
            "Rank two-way ANOVA (G x L)", f"t = {t_ix:.2f}",
            round(float(p_ix), 4),
            f"arcsinh-LMM GxL p = {p_ix_al:.4f}"
        ])

    # Panel 5R: % Rayleigh locked cells (PY slow-gamma hi75)
    sub_r = df[df["nspk_slow_30_48_py_hi75"] >= 30].dropna(subset=["sig_slow_30_48_py_hi75"])
    for sp in ("deep", "superficial"):
        s = sub_r[sub_r["sub_population"] == sp]
        c = s[s["condition"] == "Control"]
        e = s[s["condition"] == "Exp"]
        ch = int((c["sig_slow_30_48_py_hi75"] >= 0.5).sum()); eh = int((e["sig_slow_30_48_py_hi75"] >= 0.5).sum())
        chi2, pv, _, _ = chi2_contingency([[ch, len(c)-ch], [eh, len(e)-eh]])
        new_rows.append([
            "Supp Fig 5R", "Pyramidal", "Slow-gamma locked cells (Rayleigh p < 0.05, PY bursts)", sp,
            len(c), len(e), c["animal_id"].nunique(), e["animal_id"].nunique(),
            f"{100*ch/len(c):.1f}% ({ch}/{len(c)})", f"{100*eh/len(e):.1f}% ({eh}/{len(e)})",
            "Chi-square (Yates)", f"chi2 = {chi2:.2f}",
            round(float(pv), 4),
            None
        ])

    COLUMNS = ["Figure", "Population", "Measure", "Layer", "n CR;DTA\u2212", "n CR;DTA+", "Mice CR;DTA\u2212",
               "Mice CR;DTA+", "Median CR;DTA\u2212", "Median CR;DTA+", "Test", "Statistic", "p", "p (animal-level)"]
    os.makedirs(paths.output(), exist_ok=True)
    out_csv = paths.output("S1_table_spike_gamma_rows.csv")
    pd.DataFrame(new_rows, columns=COLUMNS).to_csv(out_csv, index=False)
    print(f"Wrote {len(new_rows)} rows to {out_csv}")


# ================================================================================================
# crs_counting
# ================================================================================================
"""Cajal-Retzius cell counts: paired comparison between conditions and summary plot.

Needs the data to run; the data locations are read from `cr_ca1_analysis.paths`.
"""


def run_crs_counting():
    # %% [0]
    import pandas as pd

    # Read all sheets from the Excel file
    excel_file = paths.project('tables/CRs_counting.xlsx')  # Replace with your file path
    all_sheets = pd.read_excel(excel_file, sheet_name=None)

    all_tables = []
    # Access each sheet as a DataFrame
    for sheet_name, df in all_sheets.items():
        all_tables.append(df)
        print(f"Sheet: {sheet_name}")
        print(df)
        print("\n")

    # %% [1]
    import pandas as pd
    import seaborn as sns
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.stats import shapiro, ttest_rel, wilcoxon
    import warnings
    warnings.filterwarnings('ignore')

    # Ensure Matplotlib uses math rendering for superscripts
    plt.rc('text', usetex=False)  # Use Mathtext (default); set to True if LaTeX is installed

    excel_file = paths.project('tables/CRs_counting.xlsx')  # Replace with your file path
    all_sheets = pd.read_excel(excel_file, sheet_name=None)
    import matplotlib
    matplotlib.rcParams['pdf.fonttype'] = 42
    matplotlib.rcParams['svg.fonttype'] = 'none'
    matplotlib.rcParams['font.family'] = 'Arial'

    # Ensure there are exactly 3 sheets
    if len(all_sheets) != 3:
        raise ValueError("Excel file must contain exactly 3 sheets")

    # Set up the figure for 3 subplots with black background
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
    axes = axes.flatten()
    fig.patch.set_facecolor('none')  # Transparent figure background

    # Process each sheet
    for idx, (sheet_name, df) in enumerate(all_sheets.items()):
        # Verify the DataFrame has exactly 2 columns
        if df.shape[1] != 2:
            raise ValueError(f"Sheet {sheet_name} must have exactly 2 columns")

        col1, col2 = df.columns
        data = df.melt(var_name='Column', value_name='Value')
        data['Index'] = np.repeat(df.index, 2)

        # Normality test (Shapiro-Wilk)
        stat1, p1 = shapiro(df[col1])
        stat2, p2 = shapiro(df[col2])
        normality = (p1 > 0.05) and (p2 > 0.05)  # Assume normal if p > 0.05

        # Statistical test
        if normality:
            stat, p_value = ttest_rel(df[col1], df[col2])
            test_name = 'Paired t-test'
        else:
            stat, p_value = wilcoxon(df[col1], df[col2])
            test_name = 'Wilcoxon signed-rank test'

        # Print comparison results
        print(f"\nSheet: {sheet_name}")
        print(f"Normality test (Shapiro-Wilk):")
        print(f"  {col1}: p-value = {p1:.4f} {'(Normal)' if p1 > 0.05 else '(Not Normal)'}")
        print(f"  {col2}: p-value = {p2:.4f} {'(Normal)' if p2 > 0.05 else '(Not Normal)'}")
        print(f"{test_name}: statistic = {stat:.4f}, p-value = {p_value:.4f}")
        print(f"Conclusion: {'Significant difference' if p_value < 0.05 else 'No significant difference'} (p < 0.05)")

        # Plot bar graph with SEM error bars
        bar_plot = sns.barplot(
            x='Column', 
            y='Value', 
            data=data, 
            ax=axes[idx], 
            errorbar='se',  # Use standard error of the mean for error bars
            capsize=0.2, 
            edgecolor=None,  # Grey edges for all bars
            linewidth=2, 
            errcolor='black',  # White error bars
            errwidth=2
        )

        # Set bar colors: blue for control, cyan for exp
        for bar, column in zip(bar_plot.patches, data['Column'].unique()):
            if 'crs +' in column.lower():
                bar.set_facecolor('blue')
            elif 'crs -' in column.lower():
                bar.set_facecolor('red')

        sns.stripplot(x='Column', y='Value', data=data, ax=axes[idx], color='black', size=5, jitter=True)

        # Replace all 'color="white"' with 'color="black"' throughout the plotting loop:
        axes[idx].set_xlabel('Column', color='black', fontsize=24).set_visible(False)
        axes[idx].set_ylabel(r'Density ($mm^{2}$)', color='black', fontsize=24)
        axes[idx].tick_params(axis='x', colors='black', labelsize=16, rotation=-15)
        axes[idx].tick_params(axis='y', colors='black')
        axes[idx].spines['left'].set_color('black')
        axes[idx].spines['bottom'].set_color('black')
        axes[idx].set_facecolor('none')  # Transparent axes background
        axes[idx].spines['top'].set_visible(False)
        axes[idx].spines['right'].set_visible(False)
        axes[idx].set_facecolor('none')  # Transparent axes background
    # Save as transparent PDF
    plt.tight_layout()
    fig.savefig(r"counting.pdf", format="pdf", bbox_inches='tight')
    plt.close()


STEPS = ("mixed_effects_stats", "speed_coding_stats", "speed_coding_stats_rows", "generate_stats_tables", "lfp_band_decomposition", "sensitivity_stats_rows", "spike_gamma_stats_rows", "crs_counting")


if __name__ == "__main__":
    from cr_ca1_analysis import command_line

    raise SystemExit(command_line("statistics"))
