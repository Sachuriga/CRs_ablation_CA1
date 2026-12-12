"""Phase locking of pyramidal-cell spikes to gamma oscillations.

Parts of this module, in this order:

    spike_gamma_locking                   step spike_gamma_locking
    infield_spike_gamma                   step infield_spike_gamma
    spike_gamma_examples                  step spike_gamma_examples

A step is run with ``python -m cr_ca1_analysis.spike_gamma <step>``; without a step the steps are listed.
Importing the module runs nothing.
"""
from cr_ca1_analysis import paths


# ================================================================================================
# spike_gamma_locking
# ================================================================================================
"""Spike-gamma phase locking of session A pyramidal units (S5 Fig, panels P-S; S1 Table).

For every session A recording that has both units and LFP: running epochs are the runs of position
samples with smoothed speed > 0.05 m/s. The LFP of every pyramidal-layer and stratum-radiatum channel
of the recording (one per valid shank) is band-passed (theta 6-10 Hz, slow gamma 30-48 Hz, mid gamma
60-120 Hz; fourth-order Butterworth, forward and backward) and its Hilbert phase and envelope are
taken. Each running spike gets the phase of the nearest LFP sample. Two sets of spikes are used: all
running spikes ("all") and the spikes at which the envelope is at or above its 75th percentile over
the running samples ("hi75"). For each unit, band, layer and set: pairwise phase consistency (PPC),
mean resultant length, Rayleigh p and preferred phase per channel, then the mean over channels
(``sig_*`` is the fraction of channels with Rayleigh p < 0.05, ``nspk_*`` the mean number of spikes).

Reads   tables/functional_properties_with_python_measurements_pycirc_infield.pkl
        tables/lfp_with_gamma_event_coupling.pkl
Writes  deep_sup_spike_gamma_locking.csv and .pkl in the output folder, one row per unit
Prints  genotype comparisons within each layer and the genotype-by-layer interaction for units with
        at least 30 spikes, and again with at least 50.

Run:  python -m cr_ca1_analysis.spike_gamma spike_gamma_locking
"""
import os, time, json, warnings
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, hilbert
from scipy.stats import mannwhitneyu, rankdata, chi2_contingency
import statsmodels.formula.api as smf
import pynapple as nap



def find_run_indices(speed_vector, threshold=0.05):
    starts, stops = [], []
    is_running = False
    for i, speed in enumerate(speed_vector):
        if speed > threshold and not is_running:
            starts.append(i)
            is_running = True
        elif speed <= threshold and is_running:
            stops.append(i - 1)
            is_running = False
    if is_running:
        stops.append(len(speed_vector) - 1)
    return starts, stops


def in_intervals_mask(spike_t, starts, ends):
    """Fast vectorized check whether spike_t falls in any [start, end] interval."""
    if len(starts) == 0 or len(spike_t) == 0:
        return np.zeros(len(spike_t), dtype=bool)
    idx = np.searchsorted(starts, spike_t, side="right") - 1
    valid = idx >= 0
    out = np.zeros(len(spike_t), dtype=bool)
    out[valid] = spike_t[valid] <= ends[idx[valid]]
    return out


def run_spike_gamma_locking():
    warnings.filterwarnings("ignore")

    UNIT_PKL = paths.project("tables/functional_properties_with_python_measurements_pycirc_infield.pkl")
    LFP_PKL  = paths.project("tables/lfp_with_gamma_event_coupling.pkl")
    OUT_DIR  = paths.output()

    CONTROL_IDS = {'65165', '65091', '63383', '66539', '65622'}
    EXP_IDS     = {'65588', '63385', '66538', '66537', '66922'}
    FS = 1250.0

    BANDS = {
        "theta":      (6.0, 10.0),
        "slow_30_48": (30.0, 48.0),   # Schomburg et al. 2014 slow gamma (below 48-52 Hz notch)
        "mid_60_120": (60.0, 120.0),  # Schomburg et al. 2014 / Lasztoczi & Klausberger 2014 mid-gamma
    }


    def analytic_band(sig, lo, hi, fs=1250.0):
        sos = butter(4, [lo / (0.5 * fs), hi / (0.5 * fs)], btype="band", output="sos")
        filt = sosfiltfilt(sos, np.asarray(sig, dtype=float))
        ana = hilbert(filt)
        return np.angle(ana), np.abs(ana)

    def phase_stats(phases):
        n = len(phases)
        if n < 2:
            return np.nan, np.nan, np.nan, np.nan, n
        z = np.sum(np.exp(1j * phases))
        r2 = float(np.abs(z) ** 2)
        mrl = float(np.sqrt(r2) / n)
        ppc = float((r2 - n) / (n * (n - 1)))
        pref_deg = float(np.degrees(np.angle(z)) % 360.0)
        # Rayleigh p-value (Berens 2009 / Zar approximation, exact for n >= 10)
        R = n * mrl
        Z = (R ** 2) / n
        p_ray = float(np.exp(np.sqrt(1 + 4 * n + 4 * (n ** 2 - R ** 2)) - (1 + 2 * n)))
        p_ray = min(max(p_ray, 0.0), 1.0)
        return ppc, mrl, pref_deg, p_ray, n


    t0 = time.time()
    print("Loading unit table and LFP table...", flush=True)
    u = pd.read_pickle(UNIT_PKL)
    uA = u[(u["buzaki_py_cell_type"] == "pyramidal") & (u["session"] == "A")].copy()
    uA["animal_id"] = uA["animal_id"].astype(str)
    uA["condition"] = np.where(uA["animal_id"].isin(CONTROL_IDS), "Control",
                      np.where(uA["animal_id"].isin(EXP_IDS), "Exp", None))
    uA = uA[uA["condition"].notna() & uA["sub_population"].isin(["deep", "superficial"])].copy()

    lfp = pd.read_pickle(LFP_PKL)
    lfpA = lfp[lfp["session_id"].apply(lambda s: len(s.split("_")) > 3 and s.split("_")[3] == "A")].copy()
    del lfp
    lfp_map = {row["session_id"]: row for _, row in lfpA.iterrows()}
    print(f"Loaded {len(uA)} Session A pyramidal units & {len(lfp_map)} LFP sessions in {time.time()-t0:.1f}s", flush=True)

    rows_out = []
    matched_sessions = sorted(set(uA["session_id"]) & set(lfp_map.keys()))
    print(f"Processing {len(matched_sessions)} matched sessions...", flush=True)

    for s_idx, sid in enumerate(matched_sessions):
        lr = lfp_map[sid]
        ur = uA[uA["session_id"] == sid]

        # Running intervals (as for Fig 3: speed > 0.05 m/s = 5 cm/s)
        t_sp = np.asarray(lr["time_stemp"], dtype=float)
        sp   = np.asarray(lr["smoothed_speed"], dtype=float)
        st_i, en_i = find_run_indices(sp, threshold=0.05)
        run_starts = t_sp[st_i]
        run_ends   = t_sp[en_i]

        # Precompute analytic phase & amplitude envelope for each layer & shank
        layer_data = {}
        for layer_key, col_name in [("py", "lfp_py"), ("sr", "lfp_sr")]:
            lfp_list = lr.get(col_name)
            shanks_info = []
            if isinstance(lfp_list, (list, np.ndarray)) and len(lfp_list) > 0:
                for tsd in lfp_list:
                    t_lfp = np.asarray(tsd.t, dtype=float)
                    v_lfp = np.asarray(tsd.d, dtype=float)
                    if len(t_lfp) < 1000:
                        continue
                    # Determine which LFP samples are in running epochs (for 75th percentile amp threshold)
                    lfp_run_mask = in_intervals_mask(t_lfp, run_starts, run_ends)
                    bdict = {}
                    for bname, (lo, hi) in BANDS.items():
                        ph, amp = analytic_band(v_lfp, lo, hi, fs=FS)
                        amp_thr75 = np.percentile(amp[lfp_run_mask], 75) if np.any(lfp_run_mask) else np.percentile(amp, 75)
                        amp_thr_2sd = (np.mean(amp[lfp_run_mask]) + 1.5 * np.std(amp[lfp_run_mask])) if np.any(lfp_run_mask) else np.nan
                        bdict[bname] = (ph, amp, amp_thr75, amp_thr_2sd)
                    shanks_info.append((t_lfp, bdict))
            layer_data[layer_key] = shanks_info

        # Evaluate each pyramidal unit in this session
        for _, urow in ur.iterrows():
            spk = np.asarray(urow["spike_times"], dtype=float)
            spk = spk[np.isfinite(spk)]
            run_mask = in_intervals_mask(spk, run_starts, run_ends)
            spk_run = spk[run_mask]

            rec = {
                "session_id": sid,
                "animal_id": urow["animal_id"],
                "condition": urow["condition"],
                "sub_population": urow["sub_population"],
                "unit_name": urow.get("unit_name", ""),
                "shank_group": urow.get("shank_group", np.nan),
                "n_spikes_total": int(len(spk)),
                "n_spikes_run": int(len(spk_run)),
                "mean_firing_rate": float(urow.get("mean_firing_rate", np.nan)),
            }

            for layer_key in ("py", "sr"):
                shanks_info = layer_data[layer_key]
                for bname in BANDS:
                    # Two regimes: all running spikes ("all") and high-amplitude gamma epochs ("hi75", top 25% envelope)
                    for reg in ("all", "hi75"):
                        ppcs, mrls, rays, ns = [], [], [], []
                        pref_vecs = []
                        for t_lfp, bdict in shanks_info:
                            ph, amp, thr75, _ = bdict[bname]
                            # Restrict spikes to valid LFP range
                            valid_s = spk_run[(spk_run >= t_lfp[0]) & (spk_run <= t_lfp[-1])]
                            if len(valid_s) < 2:
                                continue
                            # Nearest LFP sample index (exact within 0.4 ms at 1250 Hz)
                            idx = np.searchsorted(t_lfp, valid_s)
                            idx = np.clip(idx, 0, len(t_lfp) - 1)
                            # Pick closer of idx and idx-1
                            prev = np.maximum(idx - 1, 0)
                            use_prev = np.abs(t_lfp[prev] - valid_s) < np.abs(t_lfp[idx] - valid_s)
                            idx = np.where(use_prev, prev, idx)

                            if reg == "hi75":
                                keep = amp[idx] >= thr75
                                idx = idx[keep]
                            if len(idx) < 2:
                                continue
                            s_ph = ph[idx]
                            ppc, mrl, pref, p_ray, n_s = phase_stats(s_ph)
                            ppcs.append(ppc); mrls.append(mrl); rays.append(p_ray); ns.append(n_s)
                            pref_vecs.append(np.exp(1j * np.radians(pref)))

                        key_base = f"{bname}_{layer_key}_{reg}"
                        rec[f"ppc_{key_base}"]  = float(np.nanmean(ppcs)) if ppcs else np.nan
                        rec[f"mrl_{key_base}"]  = float(np.nanmean(mrls)) if mrls else np.nan
                        rec[f"sig_{key_base}"]  = float(np.nanmean([p < 0.05 for p in rays])) if rays else np.nan
                        rec[f"nspk_{key_base}"] = float(np.nanmean(ns)) if ns else 0.0
                        rec[f"pref_{key_base}"] = float(np.degrees(np.angle(np.mean(pref_vecs))) % 360.0) if pref_vecs else np.nan

            rows_out.append(rec)

        if (s_idx + 1) % 15 == 0 or s_idx == len(matched_sessions) - 1:
            print(f"  Sessions {s_idx+1}/{len(matched_sessions)} ({time.time()-t0:.1f}s)", flush=True)

    res_df = pd.DataFrame(rows_out)
    os.makedirs(OUT_DIR, exist_ok=True)
    res_df.to_csv(os.path.join(OUT_DIR, "deep_sup_spike_gamma_locking.csv"), index=False)
    res_df.to_pickle(os.path.join(OUT_DIR, "deep_sup_spike_gamma_locking.pkl"))
    print(f"\nSaved {len(res_df)} units to deep_sup_spike_gamma_locking.csv")

    # =========================================================
    # STATISTICAL SUMMARY (N_spikes >= 30 primary, plus N >= 50 check)
    # =========================================================
    def rank_two_way_interaction_p(df_sub, col):
        d = df_sub[["condition", "sub_population", col]].dropna().copy()
        d["r"] = rankdata(d[col].values)
        d["g"] = pd.Categorical(d["condition"], categories=["Control", "Exp"])
        d["l"] = pd.Categorical(d["sub_population"], categories=["deep", "superficial"])
        m = smf.ols("r ~ g * l", data=d).fit()
        k = [c for c in m.pvalues.index if ":" in c][0]
        return float(m.pvalues[k])

    def lmm_p_beta(df_sub, col, interaction=False):
        d = df_sub[["animal_id", "condition", "sub_population", col]].dropna().copy()
        d["g"] = pd.Categorical(d["condition"], categories=["Control", "Exp"])
        d["l"] = pd.Categorical(d["sub_population"], categories=["deep", "superficial"])
        try:
            if interaction:
                r = smf.mixedlm(f"{col} ~ g * l", d, groups=d["animal_id"]).fit(reml=True)
                k = [c for c in r.pvalues.index if ":" in c][0]
            else:
                r = smf.mixedlm(f"{col} ~ g", d, groups=d["animal_id"]).fit(reml=True)
                k = "g[T.Exp]"
            return float(r.pvalues[k]), float(r.params[k])
        except Exception:
            return np.nan, np.nan

    def run_report(min_spk, label):
        print("\n" + "="*115)
        print(f"SPIKE-LFP PHASE LOCKING (DEEP vs SUPERFICIAL CA1 PYRAMIDAL CELLS) — {label} (min_spikes >= {min_spk})")
        print("="*115)
        tests = [
            ("Slow-gamma 30-48 (SR)  [all run]",  "slow_30_48_sr_all"),
            ("Slow-gamma 30-48 (SR)  [hi75 γ]",   "slow_30_48_sr_hi75"),
            ("Slow-gamma 30-48 (PY)  [all run]",  "slow_30_48_py_all"),
            ("Slow-gamma 30-48 (PY)  [hi75 γ]",   "slow_30_48_py_hi75"),
            ("Mid-gamma  60-120 (PY) [all run]",  "mid_60_120_py_all"),
            ("Mid-gamma  60-120 (PY) [hi75 γ]",   "mid_60_120_py_hi75"),
            ("Mid-gamma  60-120 (SR) [all run]",  "mid_60_120_sr_all"),
            ("Mid-gamma  60-120 (SR) [hi75 γ]",   "mid_60_120_sr_hi75"),
            ("Theta      6-10  (PY)  [all run]",  "theta_py_all"),
        ]
        for metric_type, mlabel in [("ppc", "PPC (rate-unbiased, PRIMARY)"), ("mrl", "MRL (vector length)")]:
            print(f"\n--- Metric: {mlabel} ---")
            print(f"{'Band / Layer / Epoch':<34} | {'Deep Ctrl/Exp med':>17} {'MWU p':>7} {'LMM p':>7} {'n(C/E)':>8} | {'Sup Ctrl/Exp med':>17} {'MWU p':>7} {'LMM p':>7} {'n(C/E)':>8} | {'G×L rnk':>7} {'G×L LMM':>7}")
            print("-" * 145)
            for tname, kbase in tests:
                col = f"{metric_type}_{kbase}"
                ncol = f"nspk_{kbase}"
                sub = res_df[res_df[ncol] >= min_spk].dropna(subset=[col]).copy()
                parts = {}
                for sp in ("deep", "superficial"):
                    s = sub[sub["sub_population"] == sp]
                    c = s[s["condition"] == "Control"][col].values
                    e = s[s["condition"] == "Exp"][col].values
                    mwu_p = mannwhitneyu(c, e).pvalue if (len(c) >= 3 and len(e) >= 3) else np.nan
                    lmm_p, _ = lmm_p_beta(s, col, interaction=False) if (len(c) >= 3 and len(e) >= 3) else (np.nan, np.nan)
                    parts[sp] = (np.median(c) if len(c) else np.nan, np.median(e) if len(e) else np.nan, mwu_p, lmm_p, len(c), len(e))
                ix_rnk = rank_two_way_interaction_p(sub, col) if len(sub) > 10 else np.nan
                ix_lmm, _ = lmm_p_beta(sub, col, interaction=True) if len(sub) > 10 else (np.nan, np.nan)
                d_mc, d_me, d_mp, d_lp, d_nc, d_ne = parts["deep"]
                s_mc, s_me, s_mp, s_lp, s_nc, s_ne = parts["superficial"]
                st = lambda p: "*" if pd.notna(p) and p < 0.05 else " "
                print(
                    f"{tname:<34} | {d_mc:>7.4f}/{d_me:<7.4f} {d_mp:>6.4f}{st(d_mp)}{d_lp:>6.4f}{st(d_lp)} {d_nc:>3}/{d_ne:<3} "
                    f"| {s_mc:>7.4f}/{s_me:<7.4f} {s_mp:>6.4f}{st(s_mp)}{s_lp:>6.4f}{st(s_lp)} {s_nc:>3}/{s_ne:<3} "
                    f"| {ix_rnk:>6.4f}{st(ix_rnk)}{ix_lmm:>6.4f}{st(ix_lmm)}"
                )

        # Deep against superficial within the control animals
        print("\n--- SANITY CHECK: Deep vs Superficial within Control (WT) mice ---")
        ctrl = res_df[res_df["condition"] == "Control"]
        for tname, kbase in tests:
            col = f"ppc_{kbase}"
            ncol = f"nspk_{kbase}"
            s = ctrl[ctrl[ncol] >= min_spk].dropna(subset=[col])
            d = s[s["sub_population"] == "deep"][col].values
            sp_v = s[s["sub_population"] == "superficial"][col].values
            p = mannwhitneyu(d, sp_v).pvalue if (len(d) >= 3 and len(sp_v) >= 3) else np.nan
            # Also preferred phase circular mean
            pcol = f"pref_{kbase}"
            d_ph = np.degrees(np.angle(np.mean(np.exp(1j * np.radians(s[s["sub_population"] == "deep"][pcol].dropna()))))) % 360
            s_ph = np.degrees(np.angle(np.mean(np.exp(1j * np.radians(s[s["sub_population"] == "superficial"][pcol].dropna()))))) % 360
            print(f"  {tname:<34}: Deep med PPC={np.median(d):.4f} (pref={d_ph:5.1f}°, n={len(d)}) vs Sup med PPC={np.median(sp_v):.4f} (pref={s_ph:5.1f}°, n={len(sp_v)}) | MWU p={p:.4f}")

    run_report(30, "PRIMARY")
    run_report(50, "SENSITIVITY")


# ================================================================================================
# infield_spike_gamma
# ================================================================================================
"""Spike-gamma phase locking of in-field and of out-of-field spikes (control for S5 Fig, panels P-S).

For every session A pyramidal unit the place fields are found again from the running positions
(speed > 0.05 m/s; rate map with 0.05 m bins and 0.05 m smoothing; fields by
``separate_fields_by_laplace`` with threshold 0.1 and at least 4 bins). Each running spike is given to
the bin of the nearest running position sample and is in-field if that bin belongs to a field. The
pairwise phase consistency (PPC) for slow gamma (30-48 Hz) and mid gamma (60-120 Hz) in the pyramidal
layer and in stratum radiatum is then computed, as in ``spike_gamma_locking``, from the spikes at
which the band envelope is at or above its 75th percentile over the running samples, for three sets:
all running spikes ("all"), in-field spikes ("in") and out-of-field spikes ("out").

Reads   tables/functional_properties_with_python_measurements_pycirc_infield.pkl
        tables/lfp_with_gamma_event_coupling.pkl
        tables/speed_analysis_results.pkl (positions)
Writes  infield_outfield_spike_gamma.csv in the output folder, one row per unit
Prints  the agreement of the recomputed in-field and out-of-field rates with those of the unit table,
        the genotype comparisons for the three sets with at least 20 and at least 30 spikes, and the
        paired comparison (Wilcoxon) of in-field and out-of-field slow-gamma PPC within cells.

Run:  python -m cr_ca1_analysis.spike_gamma infield_spike_gamma
"""
import os, sys, time, warnings
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, hilbert
from scipy.stats import mannwhitneyu, wilcoxon, rankdata, spearmanr
import statsmodels.formula.api as smf
import cr_ca1_analysis.spatial as mapp
from cr_ca1_analysis.spatial import separate_fields_by_laplace



def run_infield_spike_gamma():
    warnings.filterwarnings("ignore")


    UNIT_PKL  = paths.project("tables/functional_properties_with_python_measurements_pycirc_infield.pkl")
    LFP_PKL   = paths.project("tables/lfp_with_gamma_event_coupling.pkl")
    SPEED_PKL = paths.project("tables/speed_analysis_results.pkl")
    OUT_CSV   = paths.output("infield_outfield_spike_gamma.csv")

    CONTROL_IDS = {'65165', '65091', '63383', '66539', '65622'}
    EXP_IDS     = {'65588', '63385', '66538', '66537', '66922'}
    FS = 1250.0
    BOX_SIZE = [1.0, 1.0]
    BIN_SIZE = 0.05
    SMOOTHING = 0.05
    FIELD_THRESHOLD = 0.1
    MIN_FIELD_BINS = 4
    MIN_SPEED = 0.05



    def analytic_band(sig, lo, hi, fs=1250.0):
        sos = butter(4, [lo / (0.5 * fs), hi / (0.5 * fs)], btype="band", output="sos")
        ana = hilbert(sosfiltfilt(sos, np.asarray(sig, dtype=float)))
        return np.angle(ana), np.abs(ana)

    def phase_ppc(phases):
        n = len(phases)
        if n < 2:
            return np.nan, np.nan, n
        z = np.sum(np.exp(1j * phases))
        r2 = float(np.abs(z) ** 2)
        ppc = float((r2 - n) / (n * (n - 1)))
        mrl = float(np.sqrt(r2) / n)
        return ppc, mrl, n

    t0 = time.time()
    print("Loading unit, speed_analysis_results, and LFP tables...", flush=True)
    u = pd.read_pickle(UNIT_PKL)
    uA = u[(u["buzaki_py_cell_type"] == "pyramidal") & (u["session"] == "A")].copy()
    uA["animal_id"] = uA["animal_id"].astype(str)
    uA["condition"] = np.where(uA["animal_id"].isin(CONTROL_IDS), "Control",
                      np.where(uA["animal_id"].isin(EXP_IDS), "Exp", None))
    uA = uA[uA["condition"].notna() & uA["sub_population"].isin(["deep", "superficial"])].copy()

    sp_df = pd.read_pickle(SPEED_PKL)
    sp_df = sp_df[sp_df["session"] == "A"].copy()
    sp_map = {row["filename"]: row for _, row in sp_df.iterrows()}

    lfp = pd.read_pickle(LFP_PKL)
    lfpA = lfp[lfp["session_id"].apply(lambda s: len(s.split("_")) > 3 and s.split("_")[3] == "A")].copy()
    del lfp
    lfp_map = {row["session_id"]: row for _, row in lfpA.iterrows()}

    matched = sorted(set(uA["session_id"]) & set(lfp_map.keys()) & set(sp_map.keys()))
    print(f"Matched {len(matched)} sessions across unit + speed_xy + LFP ({time.time()-t0:.1f}s)", flush=True)

    rows = []
    sm_smooth = mapp.SpatialMap(box_size=BOX_SIZE, bin_size=BIN_SIZE, smoothing=SMOOTHING)
    sm_raw    = mapp.SpatialMap(box_size=BOX_SIZE, bin_size=BIN_SIZE, smoothing=0)
    n_bins = int(round(1.0 / BIN_SIZE))  # 20

    for s_i, sid in enumerate(matched):
        lr = lfp_map[sid]
        sr = sp_map[sid]
        ur = uA[uA["session_id"] == sid]

        t_pos = np.asarray(lr["time_stemp"], dtype=float)
        sp_lfp = np.asarray(lr["smoothed_speed"], dtype=float)
        x_pos = np.asarray(sr["x"], dtype=float)
        y_pos = np.asarray(sr["y"], dtype=float)
        if len(x_pos) != len(t_pos):
            n_m = min(len(x_pos), len(t_pos))
            t_pos, sp_lfp, x_pos, y_pos = t_pos[:n_m], sp_lfp[:n_m], x_pos[:n_m], y_pos[:n_m]

        run_pos_mask = np.isfinite(x_pos) & np.isfinite(y_pos) & (sp_lfp > MIN_SPEED)
        t_run = t_pos[run_pos_mask]
        x_run = x_pos[run_pos_mask]
        y_run = y_pos[run_pos_mask]

        st_i, en_i = find_run_indices(sp_lfp, threshold=MIN_SPEED)
        run_starts, run_ends = t_pos[st_i], t_pos[en_i]

        # Precompute slow (30-48) and mid (60-120) phase & envelope for PY and SR
        layer_data = {}
        for lkey, cname in [("py", "lfp_py"), ("sr", "lfp_sr")]:
            llist = lr.get(cname)
            out_sh = []
            if isinstance(llist, (list, np.ndarray)) and len(llist) > 0:
                for tsd in llist:
                    tl = np.asarray(tsd.t, dtype=float)
                    vl = np.asarray(tsd.d, dtype=float)
                    if len(tl) < 1000: continue
                    rm = in_intervals_mask(tl, run_starts, run_ends)
                    b = {}
                    for bname, (lo, hi) in [("slow", (30.0, 48.0)), ("mid", (60.0, 120.0))]:
                        ph, amp = analytic_band(vl, lo, hi, FS)
                        thr75 = np.percentile(amp[rm], 75) if np.any(rm) else np.percentile(amp, 75)
                        b[bname] = (ph, amp, thr75)
                    out_sh.append((tl, b))
            layer_data[lkey] = out_sh

        for _, urow in ur.iterrows():
            spk = np.asarray(urow["spike_times"], dtype=float)
            spk = spk[np.isfinite(spk)]
            spk_run = spk[in_intervals_mask(spk, run_starts, run_ends)]

            # Reconstruct exact place field mask from (x_run, y_run, t_run, spk_run)
            try:
                rmap = sm_smooth.rate_map(x_run, y_run, t_run, spk_run)
                labels = separate_fields_by_laplace(rmap, threshold=FIELD_THRESHOLD, minimum_field_area=MIN_FIELD_BINS)
                infield_mask = labels >= 1
                # Recomputed in/out rates for exact verification against table!
                spk_m = sm_raw.spike_map(x_run, y_run, t_run, spk_run, mask_zero_occupancy=False)
                occ_m = sm_raw.occupancy_map(x_run, y_run, t_run, mask_zero_occupancy=False)
                vis = occ_m > 0
                outf_mask = vis & (~infield_mask)
                re_in_rate = float(spk_m[infield_mask].sum() / occ_m[infield_mask].sum()) if (infield_mask.sum() and occ_m[infield_mask].sum() > 0) else np.nan
                re_out_rate = float(spk_m[outf_mask].sum() / occ_m[outf_mask].sum()) if (outf_mask.sum() and occ_m[outf_mask].sum() > 0) else np.nan
            except Exception:
                infield_mask = np.zeros((n_bins, n_bins), dtype=bool)
                re_in_rate = re_out_rate = np.nan

            # Classify each running spike as in-field vs out-of-field by nearest running position bin!
            # Check orientation of SpatialMap bin indexing (row = y, col = x or row = x, col = y — verify by matching re_in_rate!)
            if len(spk_run) > 0 and infield_mask.sum() > 0:
                p_idx = np.clip(np.searchsorted(t_run, spk_run), 0, len(t_run) - 1)
                prev = np.maximum(p_idx - 1, 0)
                p_idx = np.where(np.abs(t_run[prev] - spk_run) < np.abs(t_run[p_idx] - spk_run), prev, p_idx)
                sx = np.clip(np.floor(x_run[p_idx] / BIN_SIZE).astype(int), 0, n_bins - 1)
                sy = np.clip(np.floor(y_run[p_idx] / BIN_SIZE).astype(int), 0, n_bins - 1)
                # In SpatialMap (numpy histogram2d(y, x)): shape is (ny, nx) -> indexed as [sy, sx]
                # the orientation whose in-field spike count is closer to spk_m[infield_mask].sum() is used
                in_yx = infield_mask[sy, sx]
                in_xy = infield_mask[sx, sy]
                expected_in_n = spk_m[infield_mask].sum()
                is_in = in_yx if abs(in_yx.sum() - expected_in_n) <= abs(in_xy.sum() - expected_in_n) else in_xy
                spk_in  = spk_run[is_in]
                spk_out = spk_run[~is_in]
            else:
                spk_in  = np.array([], dtype=float)
                spk_out = np.array([], dtype=float)

            rec = {
                "session_id": sid, "animal_id": urow["animal_id"], "condition": urow["condition"],
                "sub_population": urow["sub_population"], "unit_name": str(urow["unit_name"]),
                "orig_in_rate": float(urow.get("in_field_rate", np.nan)),
                "re_in_rate": re_in_rate,
                "orig_out_rate": float(urow.get("out_field_rate", np.nan)),
                "re_out_rate": re_out_rate,
                "n_spk_in": int(len(spk_in)), "n_spk_out": int(len(spk_out)),
            }

            for lkey in ("py", "sr"):
                sh_list = layer_data[lkey]
                for bname in ("slow", "mid"):
                    for zone, spk_z in [("all", spk_run), ("in", spk_in), ("out", spk_out)]:
                        ppcs, ns = [], []
                        for tl, b in sh_list:
                            if len(spk_z) < 2: continue
                            vs = spk_z[(spk_z >= tl[0]) & (spk_z <= tl[-1])]
                            if len(vs) < 2: continue
                            idx = np.clip(np.searchsorted(tl, vs), 0, len(tl) - 1)
                            prev = np.maximum(idx - 1, 0)
                            idx = np.where(np.abs(tl[prev] - vs) < np.abs(tl[idx] - vs), prev, idx)
                            ph, amp, thr75 = b[bname]
                            idx = idx[amp[idx] >= thr75]
                            if len(idx) < 2: continue
                            ppc, _, n_s = phase_ppc(ph[idx])
                            ppcs.append(ppc); ns.append(n_s)
                        kb = f"{bname}_{lkey}_{zone}"
                        rec[f"ppc_{kb}"]  = float(np.nanmean(ppcs)) if ppcs else np.nan
                        rec[f"nspk_{kb}"] = float(np.nanmean(ns)) if ns else 0.0
            rows.append(rec)

    df = pd.DataFrame(rows)
    os.makedirs(paths.output(), exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    # Verify place-field reconstruction accuracy!
    v = df.dropna(subset=["orig_in_rate", "re_in_rate"])
    r_in  = spearmanr(v["orig_in_rate"], v["re_in_rate"]).statistic
    r_out = spearmanr(v["orig_out_rate"].dropna(), v.loc[v["orig_out_rate"].notna(), "re_out_rate"]).statistic
    print(f"\nPlace-field reconstruction check (n={len(v)}): Spearman r(in_rate)={r_in:.4f}, r(out_rate)={r_out:.4f}")

    # Statistical summary: IN-FIELD ONLY vs OUT-OF-FIELD ONLY vs ALL!
    def rank_gxl(sub, col):
        d = sub[["condition", "sub_population", col]].dropna().copy()
        d["r"] = rankdata(d[col].values)
        d["g"] = pd.Categorical(d["condition"], categories=["Control", "Exp"])
        d["l"] = pd.Categorical(d["sub_population"], categories=["deep", "superficial"])
        m = smf.ols("r ~ g * l", data=d).fit()
        return float(m.pvalues[[c for c in m.pvalues.index if ":" in c][0]])

    def ash_lmm(sub, col, ix=False):
        d = sub[["animal_id", "condition", "sub_population", col]].dropna().copy()
        d["y"] = np.arcsinh(d[col].values / 0.005)
        d["g"] = pd.Categorical(d["condition"], categories=["Control", "Exp"])
        d["l"] = pd.Categorical(d["sub_population"], categories=["deep", "superficial"])
        try:
            r = smf.mixedlm("y ~ g * l" if ix else "y ~ g", d, groups=d["animal_id"]).fit(reml=True)
            k = [c for c in r.pvalues.index if ":" in c][0] if ix else "g[T.Exp]"
            return float(r.pvalues[k])
        except Exception:
            return np.nan

    for min_k in (20, 30):
        print(f"\n{'='*130}")
        print(f"IN-FIELD ONLY vs OUT-OF-FIELD ONLY SPIKE-GAMMA LOCKING (hi75 bursts, min_spikes >= {min_k})")
        print(f"{'='*130}")
        for bname, lkey in [("slow", "py"), ("slow", "sr"), ("mid", "py")]:
            for zone in ("all", "in", "out"):
                kb = f"{bname}_{lkey}_{zone}"
                col, ncol = f"ppc_{kb}", f"nspk_{kb}"
                sub = df[df[ncol] >= min_k].dropna(subset=[col])
                d = sub[sub["sub_population"]=="deep"]; s = sub[sub["sub_population"]=="superficial"]
                dc, de = d[d["condition"]=="Control"][col], d[d["condition"]=="Exp"][col]
                sc, se = s[s["condition"]=="Control"][col], s[s["condition"]=="Exp"][col]
                dp = mannwhitneyu(dc, de).pvalue if (len(dc)>=3 and len(de)>=3) else np.nan
                sp = mannwhitneyu(sc, se).pvalue if (len(sc)>=3 and len(se)>=3) else np.nan
                ix_r = rank_gxl(sub, col) if len(sub) > 15 else np.nan
                ix_l = ash_lmm(sub, col, ix=True) if len(sub) > 15 else np.nan
                print(f"  {bname.upper():4s} {lkey.upper():2s} [{zone:3s}] | Deep({len(dc):3d}/{len(de):<3d}): {dc.median():.4f}->{de.median():.4f} p={dp:.4f} "
                      f"| Sup({len(sc):3d}/{len(se):<3d}): {sc.median():.4f}->{se.median():.4f} p={sp:.4f} | GxL rank={ix_r:.4f} ash-LMM={ix_l:.4f}")

    # Paired check: within the SAME superficial cell, is slow-gamma PPC higher OUT-OF-FIELD than IN-FIELD?
    print("\n=== PAIRED IN-FIELD vs OUT-OF-FIELD SLOW-GAMMA PPC WITHIN SAME CELL (N_in>=20 & N_out>=20) ===")
    for lkey in ("py", "sr"):
        ci, co = f"ppc_slow_{lkey}_in", f"ppc_slow_{lkey}_out"
        ni, no = f"nspk_slow_{lkey}_in", f"nspk_slow_{lkey}_out"
        sub = df[(df[ni] >= 20) & (df[no] >= 20)].dropna(subset=[ci, co])
        for sp in ("deep", "superficial"):
            for cond in ("Control", "Exp"):
                s = sub[(sub["sub_population"]==sp) & (sub["condition"]==cond)]
                if len(s) >= 5:
                    pw = wilcoxon(s[ci], s[co]).pvalue
                    print(f"  {lkey.upper()} {sp:11s} {cond:7s} (n={len(s):3d}): IN med={s[ci].median():.4f} vs OUT med={s[co].median():.4f} | Wilcoxon p={pw:.4f}")


# ================================================================================================
# spike_gamma_examples
# ================================================================================================
"""Example cells for the phase histograms of S5 Fig, panels L-O.

Candidates are taken from the table of ``spike_gamma_locking`` (units with at least 150 slow-gamma
burst spikes in the pyramidal layer; up to four per layer and genotype, by the rules in the code). For
each candidate the slow-gamma (30-48 Hz) phases of its burst spikes are recomputed on single
pyramidal-layer channels, the channel whose PPC is closest to the tabled mean over channels is kept,
and a 0.5 s running window with 5-10 spikes is chosen for a trace.

Reads   deep_sup_spike_gamma_locking.csv in the output folder
        tables/functional_properties_with_python_measurements_pycirc_infield.pkl
        tables/lfp_with_gamma_event_coupling.pkl
Writes  spike_gamma_examples_cache.pkl in the output folder: a dict keyed by
        (layer, genotype, session, unit) with the phases, the statistics and the window

Run:  python -m cr_ca1_analysis.spike_gamma spike_gamma_examples
"""
import os, re, pickle, time
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, hilbert



def run_spike_gamma_examples():
    UNIT_PKL = paths.project("tables/functional_properties_with_python_measurements_pycirc_infield.pkl")
    LFP_PKL  = paths.project("tables/lfp_with_gamma_event_coupling.pkl")
    CSV_V1   = paths.output("deep_sup_spike_gamma_locking.csv")
    OUT_PKL  = paths.output("spike_gamma_examples_cache.pkl")

    FS = 1250.0



    def phase_stats(phases):
        n = len(phases)
        z = np.sum(np.exp(1j * phases))
        r2 = float(np.abs(z) ** 2)
        mrl = float(np.sqrt(r2) / n)
        ppc = float((r2 - n) / (n * (n - 1)))
        pref_deg = float(np.degrees(np.angle(z)) % 360.0)
        R = n * mrl
        p_ray = float(min(max(np.exp(np.sqrt(1 + 4 * n + 4 * (n ** 2 - R ** 2)) - (1 + 2 * n)), 0.0), 1.0))
        return ppc, mrl, pref_deg, p_ray, n

    # 1. Candidates per (layer, condition) from the table of spike_gamma_locking
    df = pd.read_csv(CSV_V1)
    df["animal_id"] = df["animal_id"].astype(str)
    sub = df[df["nspk_slow_30_48_py_hi75"] >= 150].copy()

    targets = []
    for sp in ("deep", "superficial"):
        for cond in ("Control", "Exp"):
            s = sub[(sub["sub_population"] == sp) & (sub["condition"] == cond)].copy()
            if sp == "superficial" and cond == "Control":
                # Typical weak/flat superficial control cell (near median 0.0013, high spike count for clean flat histogram)
                s = s[s["ppc_slow_30_48_py_hi75"].between(-0.0005, 0.0020)].sort_values("nspk_slow_30_48_py_hi75", ascending=False)
            elif sp == "superficial" and cond == "Exp":
                # Strong, clean superficial Exp cells (prefer different animals if available + moderate firing rate 1-4 Hz)
                s = s[(s["ppc_slow_30_48_py_hi75"] >= 0.015) & (s["mean_firing_rate"].between(0.8, 5.0))].sort_values("ppc_slow_30_48_py_hi75", ascending=False)
            else:
                # Typical moderate deep cells (near ~0.008-0.016, clean locking, similar between Ctrl and Exp)
                s = s[(s["ppc_slow_30_48_py_hi75"].between(0.006, 0.018)) & (s["mean_firing_rate"].between(0.8, 4.0))].sort_values("nspk_slow_30_48_py_hi75", ascending=False)
            for _, r in s.head(4).iterrows():
                targets.append((sp, cond, r["session_id"], str(r["unit_name"]), int(r["shank_group"]), float(r["mean_firing_rate"]), float(r["ppc_slow_30_48_py_hi75"])))

    print(f"\nSelected {len(targets)} candidate cells across {len(set(t[2] for t in targets))} sessions:")
    for t in targets:
        print(" ", t)

    # 2. Unit table and LFP table of the sessions needed
    t0 = time.time()
    need_sids = set(t[2] for t in targets)
    u = pd.read_pickle(UNIT_PKL)
    uA = u[(u["buzaki_py_cell_type"] == "pyramidal") & (u["session"] == "A") & (u["session_id"].isin(need_sids))].copy()
    uA["unit_name_str"] = uA["unit_name"].astype(str)

    lfp = pd.read_pickle(LFP_PKL)
    lfp_sub = lfp[lfp["session_id"].isin(need_sids)].copy()
    del lfp
    lfp_map = {row["session_id"]: row for _, row in lfp_sub.iterrows()}
    print(f"Loaded target sessions in {time.time()-t0:.1f}s", flush=True)

    sos_slow = butter(4, [30.0 / (0.5 * FS), 48.0 / (0.5 * FS)], btype="band", output="sos")

    cache = {}
    for sp, cond, sid, uname, sh_g, fr, ppc_v1 in targets:
        lr = lfp_map[sid]
        ur = uA[(uA["session_id"] == sid) & (uA["unit_name_str"] == uname)].iloc[0]
        spk = np.asarray(ur["spike_times"], dtype=float)
        spk = spk[np.isfinite(spk)]

        t_sp = np.asarray(lr["time_stemp"], dtype=float)
        sp_v = np.asarray(lr["smoothed_speed"], dtype=float)
        st_i, en_i = find_run_indices(sp_v, threshold=0.05)
        run_starts, run_ends = t_sp[st_i], t_sp[en_i]
        spk_run = spk[in_intervals_mask(spk, run_starts, run_ends)]

        # Use the first available PY shank (or pick shank with cleanest representation matching ppc_v1)
        lfp_list = lr["lfp_py"]
        best_sh = None
        best_err = 1e9
        best_data = None
        for k, tsd in enumerate(lfp_list):
            t_lfp = np.asarray(tsd.t, dtype=float)
            v_raw = np.asarray(tsd.d, dtype=float)
            v_slow = sosfiltfilt(sos_slow, v_raw)
            ana = hilbert(v_slow)
            ph = np.angle(ana)
            amp = np.abs(ana)
            run_lfp = in_intervals_mask(t_lfp, run_starts, run_ends)
            thr75 = np.percentile(amp[run_lfp], 75)

            valid_s = spk_run[(spk_run >= t_lfp[0]) & (spk_run <= t_lfp[-1])]
            idx = np.clip(np.searchsorted(t_lfp, valid_s), 0, len(t_lfp) - 1)
            prev = np.maximum(idx - 1, 0)
            idx = np.where(np.abs(t_lfp[prev] - valid_s) < np.abs(t_lfp[idx] - valid_s), prev, idx)
            hi_mask = amp[idx] >= thr75
            idx_hi = idx[hi_mask]
            spk_hi = valid_s[hi_mask]
            ppc, mrl, pref, p_ray, n_s = phase_stats(ph[idx_hi])
            err = abs(ppc - ppc_v1)
            if err < best_err:
                best_err = err
                best_sh = k
                best_data = (t_lfp, v_raw, v_slow, ph, amp, thr75, idx_hi, spk_hi, ppc, mrl, pref, p_ray, n_s, run_lfp)

        t_lfp, v_raw, v_slow, ph, amp, thr75, idx_hi, spk_hi, ppc, mrl, pref, p_ray, n_s, run_lfp = best_data
        pref_rad = np.radians(pref)

        # Find the cleanest 0.50 s running window containing high-amplitude slow-gamma bursts AND 5-10 spikes!
        # For Exp/locked cells: pick window where spikes align nicely with pref phase!
        # For Sup Control (flat): pick window with clear slow-gamma bursts and 5-9 spikes scattered across phases!
        win_half = 0.25  # total 0.50 s
        best_win_score = -1e9
        best_center = spk_hi[len(spk_hi)//2]
        # Sample up to 300 candidate burst spikes as window centers
        step_c = max(1, len(spk_hi) // 300)
        for t_c in spk_hi[::step_c]:
            # Ensure continuous LFP & running window
            i0 = np.searchsorted(t_lfp, t_c - win_half)
            i1 = np.searchsorted(t_lfp, t_c + win_half)
            if i1 - i0 < int(0.48 * FS) or i1 - i0 > int(0.52 * FS):
                continue
            if np.max(np.diff(t_lfp[i0:i1])) > 0.005:  # no gaps
                continue
            if np.mean(run_lfp[i0:i1]) < 0.9:
                continue
            in_w = spk_run[(spk_run >= t_c - win_half) & (spk_run <= t_c + win_half)]
            if not (5 <= len(in_w) <= 10):
                continue
            # Phases of spikes in this window
            w_idx = np.clip(np.searchsorted(t_lfp, in_w), 0, len(t_lfp) - 1)
            w_ph = ph[w_idx]
            w_amp_frac = np.mean(amp[w_idx] >= thr75)
            if w_amp_frac < 0.6:
                continue
            # Mean cosine alignment to cell's preferred phase
            align = float(np.mean(np.cos(w_ph - pref_rad)))
            burst_strength = float(np.mean(amp[i0:i1]) / thr75)
            if sp == "superficial" and cond == "Control":
                # Want clearly visible burst oscillation + spikes distributed across different phases (low |R| in window)
                win_R = float(np.abs(np.mean(np.exp(1j * w_ph))))
                sc = burst_strength * 2.0 - win_R * 3.0 + (0.5 if 6 <= len(in_w) <= 8 else 0.0)
            else:
                # Want clear slow-gamma burst + spikes visibly hitting the preferred phase!
                sc = burst_strength * 1.5 + align * 3.0 + (0.5 if 6 <= len(in_w) <= 8 else 0.0)
            if sc > best_win_score:
                best_win_score = sc
                best_center = t_c

        i0 = np.searchsorted(t_lfp, best_center - win_half)
        i1 = np.searchsorted(t_lfp, best_center + win_half)
        t_seg = t_lfp[i0:i1] - (best_center - win_half)
        raw_seg = v_raw[i0:i1]
        slow_seg = v_slow[i0:i1]
        amp_seg = amp[i0:i1]
        spk_seg = spk_run[(spk_run >= best_center - win_half) & (spk_run <= best_center + win_half)] - (best_center - win_half)
        spk_seg_idx = np.clip(np.searchsorted(t_seg, spk_seg), 0, len(t_seg) - 1)

        key = (sp, cond, sid, uname)
        cache[key] = {
            "sub_population": sp, "condition": cond, "session_id": sid, "unit_name": uname,
            "animal_id": sid.split("_")[0], "shank_group": sh_g, "mean_firing_rate": fr,
            "ppc_v1": ppc_v1, "ppc_ch": ppc, "mrl_ch": mrl, "pref_deg": pref, "p_ray": p_ray, "n_hi": n_s,
            "phases_hi": ph[idx_hi].astype(np.float32),
            "t_seg": t_seg.astype(np.float32),
            "raw_seg": raw_seg.astype(np.float32),
            "slow_seg": slow_seg.astype(np.float32),
            "amp_seg": amp_seg.astype(np.float32),
            "thr75": float(thr75),
            "spk_seg": spk_seg.astype(np.float32),
            "spk_seg_slow_val": slow_seg[spk_seg_idx].astype(np.float32),
            "spk_seg_ph": ph[i0:i1][spk_seg_idx].astype(np.float32),
        }
        print(f"  Cached {sp:11s} {cond:7s} {sid[:18]} u={uname:>3} | ppc={ppc:.4f} (v1={ppc_v1:.4f}) p_ray={p_ray:.2e} n_hi={n_s} | win_spks={len(spk_seg)}")

    with open(OUT_PKL, "wb") as f:
        pickle.dump(cache, f)
    print(f"\nSaved {len(cache)} cached examples to {OUT_PKL}")


STEPS = ("spike_gamma_locking", "infield_spike_gamma", "spike_gamma_examples")


if __name__ == "__main__":
    from cr_ca1_analysis import command_line

    raise SystemExit(command_line("spike_gamma"))
