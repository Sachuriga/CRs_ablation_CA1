"""Fig 3: local field potential in CA1 of session A.

A    normalised running power spectrum of the pyramidal layer, 0-125 Hz, 48-52 Hz masked
B-D  band power: theta (4-12 Hz, pyramidal layer), slow gamma (30-48 Hz, stratum radiatum),
     mid gamma (60-120 Hz, pyramidal layer)
E, F grand-average theta-cycle spectrograms of the two genotypes: above, mid gamma (60-120 Hz) in the
     pyramidal layer; below, 24-46 Hz in stratum radiatum against the pyramidal-layer theta phase
G, H theta coupling (vector length) of slow-gamma events in stratum radiatum and of mid-gamma events
     in the pyramidal layer
I, J grand-average phase-amplitude comodulograms (phase-locking value), split as E and F
K, L rate of slow-gamma events in stratum radiatum and of mid-gamma events in the pyramidal layer

Each p is that of a mixed model with animal as random intercept (band power log-transformed).

Reads   tables/lfp_with_gamma_event_coupling.pkl      (``cr_ca1_analysis.lfp.run_lfp``)
        tables/lfp_sessionA_schomburg_30_48__60_120.pkl  (``cr_ca1_analysis.lfp.run_gamma_table_session_a``)
        fig3_grand_avg_sessionA.npz in the output folder (``cr_ca1_analysis.lfp.run_theta_cycle_grand_average``,
        then ``cr_ca1_analysis.lfp.run_sr_gamma_on_py_theta``)
Writes  lfp_300dpi.png, lfp.png (600 dpi) and lfp.pdf in the output folder

Run:  python -m cr_ca1_figures.fig3
"""
import ast
import os
import shutil
import warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pandas.api.types import is_scalar
import statsmodels.formula.api as smf

from cr_ca1_analysis import paths


def main():
    matplotlib.use("Agg")

    warnings.filterwarnings("ignore")
    np.random.seed(42)

    # ---------------------------------------------------------------------------
    # Style
    # ---------------------------------------------------------------------------
    FONT_SIZE = 8
    TITLE_SIZE = 9
    TICK_SIZE = 7
    TEXT_KWARGS = {"fontsize": FONT_SIZE, "color": "black"}
    PALETTE = {"Control": "blue", "Experimental": "red", "Exp": "red"}

    plt.rcParams.update({
        "font.size": FONT_SIZE,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "sans-serif"],
        "axes.labelsize": FONT_SIZE,
        "axes.titlesize": TITLE_SIZE,
        "axes.titleweight": "bold",
        "axes.titlepad": 6,
        "xtick.labelsize": TICK_SIZE,
        "ytick.labelsize": TICK_SIZE,
        "legend.fontsize": TICK_SIZE,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    CONTROL_IDS = ["65165", "65091", "63383", "66539", "65622"]
    EXP_IDS = ["65588", "63385", "66538", "66537", "66922"]
    COMMON_FREQS = np.linspace(1, 151, 75)
    FS = 1250

    # ---------------------------------------------------------------------------
    # Load data (read-only)
    # ---------------------------------------------------------------------------
    df1 = pd.read_pickle(paths.project("tables/lfp_with_gamma_event_coupling.pkl"))
    df = df1[df1["session_id"].apply(lambda s: s.split("_")[3] == "A")].copy()
    sch = pd.read_pickle(paths.project("tables/lfp_sessionA_schomburg_30_48__60_120.pkl")).set_index("session_id")
    for c in [
        "slow_event_rate_sr", "slow_theta_gamma_coupling_sr",
        "fast_event_rate_sr", "fast_theta_gamma_coupling_sr",
        "slow_event_rate_py", "slow_theta_gamma_coupling_py",
        "fast_event_rate_py", "fast_theta_gamma_coupling_py",
    ]:
        df[c] = df["session_id"].map(sch[c])

    def sum_band_power_from_cell(cell, band):
        if isinstance(cell, list) and len(cell) > 0:
            data = np.array(cell[0]).flatten()
        elif isinstance(cell, np.ndarray):
            data = cell.flatten()
        else:
            return np.nan
        if len(data) == 0:
            return np.nan
        freqs = np.linspace(0, 625, len(data))
        mask = (freqs >= band[0]) & (freqs <= band[1]) & ~((freqs >= 48) & (freqs <= 52))
        return float(np.nansum(data[mask])) if np.any(mask) else 0.0

    for col in ["lfp_py_norm_run", "lfp_sr_norm_run"]:
        df[f"{col}_theta_sum"]      = df[col].apply(lambda x: sum_band_power_from_cell(x, (4.0, 12.0)))
        df[f"{col}_slow_gamma_sum"] = df[col].apply(lambda x: sum_band_power_from_cell(x, (30.0, 48.0)))
        df[f"{col}_fast_gamma_sum"] = df[col].apply(lambda x: sum_band_power_from_cell(x, (60.0, 120.0)))

    def collapse_cell_safe(x):
        if is_scalar(x) or isinstance(x, pd.Timestamp):
            return x
        if isinstance(x, str) and x[:1] in "[({" and x[-1:] in "])}":
            try:
                x = ast.literal_eval(x)
            except Exception:
                return x
        if isinstance(x, (list, tuple, set, np.ndarray, pd.Series)):
            vals = [float(v) for v in x if pd.notna(v)]
            return float(np.mean(vals)) if vals else np.nan
        return x

    def prepare_scalar_data(df_in, cols):
        out = []
        for _, row in df_in.iterrows():
            aid = str(row["animal_id"])
            cond = "Control" if aid in CONTROL_IDS else ("Exp" if aid in EXP_IDS else None)
            if cond is None:
                continue
            rec = {"animal_id": aid, "condition": cond}
            for c in cols:
                rec[c] = collapse_cell_safe(row[c])
            out.append(rec)
        return pd.DataFrame(out)

    def lfp_mixedlm_p(d_in, var_name):
        d = d_in[["animal_id", "condition", var_name]].copy()
        d["y"] = pd.to_numeric(d[var_name], errors="coerce")
        d = d.dropna(subset=["y"])
        if ("sum" in var_name) or ("power" in var_name.lower()):
            d = d[d["y"] > 0]
            d["y"] = np.log(d["y"])
        d["g"] = pd.Categorical(d["condition"], categories=["Control", "Exp"])
        r = smf.mixedlm("y ~ g", d, groups=d["animal_id"]).fit(reml=True)
        return float(r.pvalues.get("g[T.Exp]", np.nan))

    # Load precomputed Session A grand-average heatmaps
    ga = np.load(paths.output("fig3_grand_avg_sessionA.npz"))
    sf = ga["spec_freqs"]
    f_pha = ga["f_pha_vec"]
    f_amp = ga["f_amp_vec"]

    def roll_spec(s):
        s_r = np.roll(s, 9, axis=1)  # col 0 = -180 (trough), col 9 = 0 (peak), col 18 = +180 (trough)
        return np.hstack([s_r, s_r[:, :1]])

    ph_deg = np.linspace(-180, 180, 19)
    sr_c_sp, sr_e_sp = roll_spec(ga["SR_PYth_Control_spec"]), roll_spec(ga["SR_PYth_Exp_spec"])
    py_c_sp, py_e_sp = roll_spec(ga["PY_Control_spec"]), roll_spec(ga["PY_Exp_spec"])
    sr_c_plv, sr_e_plv = ga["SR_PYth_Control_plv"], ga["SR_PYth_Exp_plv"]
    py_c_plv, py_e_plv = ga["PY_Control_plv"], ga["PY_Exp_plv"]

    # ---------------------------------------------------------------------------
    # Plotting helpers
    # ---------------------------------------------------------------------------
    def plot_lfp_lines(ax, df_in):
        rows = []
        for _, row in df_in.iterrows():
            aid = str(row["animal_id"])
            cond = "Control" if aid in CONTROL_IDS else ("Experimental" if aid in EXP_IDS else None)
            if cond is None:
                continue
            pv = row["lfp_py_norm_run"]
            data = np.array(pv[0]).flatten() if (isinstance(pv, list) and len(pv) > 0) else np.array(pv).flatten()
            if len(data) == 0 or np.all(np.isnan(data)):
                continue
            f_src = np.linspace(0, FS / 2, len(data))
            interp_p = np.interp(COMMON_FREQS, f_src, data, left=np.nan, right=np.nan)
            for fi, p in zip(COMMON_FREQS, interp_p):
                if 48 <= fi <= 52:
                    continue
                rows.append({"condition": cond, "frequency": fi, "power": p})
        pdf = pd.DataFrame(rows)
        sns.lineplot(
            data=pdf, x="frequency", y="power", hue="condition",
            palette={"Control": PALETTE["Control"], "Experimental": PALETTE["Exp"]},
            ax=ax, legend=False, linewidth=1.2, errorbar="se",
            err_kws={"alpha": 0.15, "linewidth": 0},
        )
        ax.set_yscale("log")
        ax.set_xlabel("Frequency (Hz)", **TEXT_KWARGS)
        ax.set_ylabel("Power (log)", **TEXT_KWARGS)
        ax.set_xlim(0, 125)
        ax.set_ylim(5e-5, 10 ** -0.8)
        ax.grid(axis="y", which="major", linestyle="--", alpha=0.3, lw=0.6)
        ax.axvspan(30, 48, color="gray", alpha=0.12, zorder=0, linewidth=0)
        ax.axvspan(60, 120, color="gray", alpha=0.18, zorder=0, linewidth=0)
        ax.axvspan(48, 52, color="white", alpha=0.95, zorder=4, linewidth=0)
        y_txt = 10 ** (np.log10(ax.get_ylim()[1]) - 0.4)
        ax.text(39, y_txt, r"Slow $\gamma$", ha="center", va="center", fontsize=TICK_SIZE, alpha=0.85)
        ax.text(90, y_txt, r"Mid $\gamma$", ha="center", va="center", fontsize=TICK_SIZE, alpha=0.85)
        # Compact legend in upper right
        ax.plot([], [], color="blue", lw=1.4, label="CR;DTA−")
        ax.plot([], [], color="red", lw=1.4, label="CR;DTA+")
        ax.legend(frameon=False, loc="lower left", fontsize=TICK_SIZE, handlelength=1.4)
        sns.despine(ax=ax)

    def plot_scalar_comparison(ax, d_in, var_name, ylabel):
        order = ["Control", "Exp"]
        xmap = {"Control": 0, "Exp": 1}
        d = d_in.dropna(subset=[var_name]).copy()
        sns.boxplot(
            data=d, x="condition", y=var_name, ax=ax, order=order, hue="condition",
            legend=False, palette={"Control": PALETTE["Control"], "Exp": PALETTE["Exp"]},
            width=0.45, linewidth=0.8, showfliers=False,
            boxprops={"alpha": 0.25, "zorder": 1}, whiskerprops={"alpha": 0.5}, capprops={"alpha": 0.5},
        )
        for g in order:
            sub = d[d["condition"] == g]
            for a in sorted(sub["animal_id"].unique()):
                yy = pd.to_numeric(sub[sub["animal_id"] == a][var_name], errors="coerce").dropna().values
                if len(yy) == 0:
                    continue
                xx = np.random.normal(xmap[g], 0.07, len(yy))
                ax.scatter(xx, yy, s=4, color=PALETTE[g], alpha=0.40, linewidth=0, zorder=2)
                ax.scatter(xmap[g], np.mean(yy), s=30, color=PALETTE[g], edgecolor="white", linewidth=0.6, zorder=4)
            am = sub.groupby("animal_id")[var_name].mean().values
            if len(am) > 0:
                ax.errorbar(
                    xmap[g], np.mean(am), yerr=np.std(am) / np.sqrt(len(am)),
                    fmt="_", color="k", capsize=3, markersize=11, zorder=5, elinewidth=1.0,
                )
        ax.set_ylabel(ylabel, **TEXT_KWARGS)
        ax.set_xlabel("")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["CR;DTA−", "CR;DTA+"], rotation=45, ha="right", fontsize=TICK_SIZE)
        sns.despine(ax=ax)
        ax.set_ylim(bottom=0)
        p_val = lfp_mixedlm_p(d, var_name)
        print(f"  Scalar {var_name:32s}: LMM p = {p_val:.4f} (n={len(d)} rec, {d['animal_id'].nunique()} mice)")
        ax.set_title(f"p = {p_val:.3f}", fontsize=TICK_SIZE, fontweight="bold" if p_val < 0.05 else "normal")
        if p_val < 0.05:
            y_min, y_max = d[var_name].min(), d[var_name].max()
            y_rng = y_max - y_min
            bar_h = y_rng * 0.05
            top_y = y_max + bar_h * 2
            sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*"
            ax.plot([0, 0, 1, 1], [y_max + bar_h, top_y, top_y, y_max + bar_h], color="black", lw=0.8, zorder=10)
            ax.text(0.5, top_y + bar_h * 0.15, sig, ha="center", va="bottom", fontsize=FONT_SIZE, color="black")
            ax.set_ylim(bottom=0, top=top_y + bar_h * 3)

    # ---------------------------------------------------------------------------
    # Assemble Fig 3
    # ---------------------------------------------------------------------------
    fig = plt.figure(figsize=(9.8, 11.6))
    outer = gridspec.GridSpec(
        3, 1, figure=fig,
        height_ratios=[1.0, 1.28, 1.28],
        hspace=0.40,
        left=0.08, right=0.98, top=0.955, bottom=0.055,
    )

    # --- Row 0: A (PSD) + B, C, D (Band Power) ---
    gs0 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[1.45, 2.05], wspace=0.26)
    ax_psd = fig.add_subplot(gs0[0])
    gs_pow = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs0[1], wspace=0.62)
    ax_b, ax_c, ax_d = [fig.add_subplot(gs_pow[i]) for i in range(3)]

    plot_lfp_lines(ax_psd, df)
    pow_vars = ["lfp_py_norm_run_theta_sum", "lfp_sr_norm_run_slow_gamma_sum", "lfp_py_norm_run_fast_gamma_sum"]
    pow_lbls = ["Theta (pyr.)", r"Slow $\gamma$ (SR)", r"Mid $\gamma$ (pyr.)"]
    pow_df = prepare_scalar_data(df, pow_vars)
    for ax_i, v, l in zip((ax_b, ax_c, ax_d), pow_vars, pow_lbls):
        plot_scalar_comparison(ax_i, pow_df, v, l)

    # Split-band grand-average heatmaps, one colour bar per band
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("white")

    m_hi_s = (sf >= 60) & (sf <= 120)
    m_lo_s = (sf >= 24) & (sf <= 46)   # below the 48-52 Hz gap
    m_hi_a = (f_amp >= 60) & (f_amp <= 120)
    m_lo_a = (f_amp >= 24) & (f_amp <= 46)

    # --- Row 1: E, F (Split-band Grand-Avg Theta-Cycle Spectrograms) + spacer + G, H (Coupling) ---
    gs1 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], width_ratios=[2.15, 0.32, 1.08], wspace=0.08)
    gs_ef = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=gs1[0], width_ratios=[1.0, 1.0, 0.065], height_ratios=[1.05, 1.0], wspace=0.14, hspace=0.15)
    ax_e_hi = fig.add_subplot(gs_ef[0, 0])
    ax_f_hi = fig.add_subplot(gs_ef[0, 1])
    cax_sp_hi = fig.add_subplot(gs_ef[0, 2])
    ax_e_lo = fig.add_subplot(gs_ef[1, 0])
    ax_f_lo = fig.add_subplot(gs_ef[1, 1])
    cax_sp_lo = fig.add_subplot(gs_ef[1, 2])

    for ax_hi, sp_hi, ttl, is_left in [
        (ax_e_hi, py_c_sp, "CR;DTA− (grand avg)", True),
        (ax_f_hi, py_e_sp, "CR;DTA+ (grand avg)", False),
    ]:
        im_hi = ax_hi.pcolormesh(ph_deg, sf[m_hi_s], sp_hi[m_hi_s], shading="gouraud", cmap=cmap, vmin=0.55, vmax=1.55, rasterized=True)
        ax_hi.set_title(ttl, fontsize=FONT_SIZE, fontweight="bold", pad=5)
        ax_hi.set_ylim(60, 120)
        ax_hi.set_yticks([60, 90, 120])
        ax_hi.set_xticks([-150, 0, 150])
        ax_hi.set_xticklabels([])
        ax_hi.spines["top"].set_visible(True)
        ax_hi.spines["right"].set_visible(True)
        if is_left:
            ax_hi.set_ylabel("Mid-γ (Hz)\n[pyr.]", fontsize=TICK_SIZE)
        else:
            ax_hi.set_yticklabels([])
        ax_hi.text(-168, 113, r"Mid $\gamma$ (pyr.)", color="white", fontsize=6.5, va="top", ha="left", fontweight="bold", alpha=0.95)

    cb_sp_hi = plt.colorbar(im_hi, cax=cax_sp_hi)
    cb_sp_hi.set_label("Norm. power", fontsize=6.5, labelpad=3)
    cb_sp_hi.ax.tick_params(labelsize=6.5)
    cb_sp_hi.outline.set_linewidth(0.6)

    for ax_lo, sp_lo, is_left in [
        (ax_e_lo, sr_c_sp, True),
        (ax_f_lo, sr_e_sp, False),
    ]:
        im_lo = ax_lo.pcolormesh(ph_deg, sf[m_lo_s], sp_lo[m_lo_s], shading="gouraud", cmap=cmap, vmin=0.80, vmax=1.20, rasterized=True)
        ax_lo.axhline(30, color="white", ls="--", lw=0.7, alpha=0.85)
        ax_lo.set_ylim(24, 46)
        ax_lo.set_yticks([24, 30, 38, 46])
        ax_lo.set_xticks([-150, 0, 150])
        ax_lo.set_xticklabels(["−150", "0 (peak)", "150"], fontsize=TICK_SIZE)
        ax_lo.set_xlabel("PY Theta Phase (deg)", **TEXT_KWARGS)
        ax_lo.spines["top"].set_visible(True)
        ax_lo.spines["right"].set_visible(True)
        if is_left:
            ax_lo.set_ylabel("Slow-γ (Hz)\n[SR]", fontsize=TICK_SIZE)
        else:
            ax_lo.set_yticklabels([])
        ax_lo.text(-168, 44.5, r"Slow $\gamma$ (SR)", color="white", fontsize=6.5, va="top", ha="left", fontweight="bold", alpha=0.95)

    cb_sp_lo = plt.colorbar(im_lo, cax=cax_sp_lo)
    cb_sp_lo.set_label("Norm. power", fontsize=6.5, labelpad=3)
    cb_sp_lo.ax.tick_params(labelsize=6.5)
    cb_sp_lo.outline.set_linewidth(0.6)

    gs_gh = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs1[2], wspace=0.65)
    ax_g, ax_h = fig.add_subplot(gs_gh[0]), fig.add_subplot(gs_gh[1])

    # --- Row 2: I, J (Split-band Grand-Avg PAC Comodulograms) + spacer + K, L (Event Rates) ---
    gs2 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[2], width_ratios=[2.15, 0.32, 1.08], wspace=0.08)
    gs_ij = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=gs2[0], width_ratios=[1.0, 1.0, 0.065], height_ratios=[1.05, 1.0], wspace=0.14, hspace=0.15)
    ax_i_hi = fig.add_subplot(gs_ij[0, 0])
    ax_j_hi = fig.add_subplot(gs_ij[0, 1])
    cax_pac_hi = fig.add_subplot(gs_ij[0, 2])
    ax_i_lo = fig.add_subplot(gs_ij[1, 0])
    ax_j_lo = fig.add_subplot(gs_ij[1, 1])
    cax_pac_lo = fig.add_subplot(gs_ij[1, 2])

    for ax_hi, plv_hi, ttl, is_left in [
        (ax_i_hi, py_c_plv, "CR;DTA− (grand avg)", True),
        (ax_j_hi, py_e_plv, "CR;DTA+ (grand avg)", False),
    ]:
        im_phi = ax_hi.pcolormesh(f_pha, f_amp[m_hi_a], plv_hi[m_hi_a], shading="gouraud", cmap=cmap, vmin=0.0, vmax=0.45, rasterized=True)
        ax_hi.set_title(ttl, fontsize=FONT_SIZE, fontweight="bold", pad=5)
        ax_hi.set_ylim(60, 120)
        ax_hi.set_yticks([60, 90, 120])
        ax_hi.set_xlim(2, 18)
        ax_hi.set_xticks([4, 8, 12, 16])
        ax_hi.set_xticklabels([])
        ax_hi.spines["top"].set_visible(True)
        ax_hi.spines["right"].set_visible(True)
        if is_left:
            ax_hi.set_ylabel("Mid-γ (Hz)\n[pyr.]", fontsize=TICK_SIZE)
        else:
            ax_hi.set_yticklabels([])
        ax_hi.text(2.5, 114, r"Mid $\gamma$ (pyr.)", color="white", fontsize=6.5, va="top", ha="left", fontweight="bold", alpha=0.95)

    cb_pac_hi = plt.colorbar(im_phi, cax=cax_pac_hi)
    cb_pac_hi.set_label("PLV", fontsize=6.5, labelpad=3)
    cb_pac_hi.ax.tick_params(labelsize=6.5)
    cb_pac_hi.outline.set_linewidth(0.6)

    for ax_lo, plv_lo, is_left in [
        (ax_i_lo, sr_c_plv, True),
        (ax_j_lo, sr_e_plv, False),
    ]:
        im_plo = ax_lo.pcolormesh(f_pha, f_amp[m_lo_a], plv_lo[m_lo_a], shading="gouraud", cmap=cmap, vmin=0.0, vmax=0.26, rasterized=True)
        ax_lo.axhline(30, color="white", ls="--", lw=0.7, alpha=0.85)
        ax_lo.set_ylim(24, 46)
        ax_lo.set_yticks([24, 30, 38, 46])
        ax_lo.set_xlim(2, 18)
        ax_lo.set_xticks([4, 8, 12, 16])
        ax_lo.set_xlabel("PY Phase Frequency (Hz)", **TEXT_KWARGS)
        ax_lo.spines["top"].set_visible(True)
        ax_lo.spines["right"].set_visible(True)
        if is_left:
            ax_lo.set_ylabel("Slow-γ (Hz)\n[SR]", fontsize=TICK_SIZE)
        else:
            ax_lo.set_yticklabels([])
        ax_lo.text(2.5, 44.5, r"Slow $\gamma$ (SR)", color="white", fontsize=6.5, va="top", ha="left", fontweight="bold", alpha=0.95)

    cb_pac_lo = plt.colorbar(im_plo, cax=cax_pac_lo)
    cb_pac_lo.set_label("PLV", fontsize=6.5, labelpad=3)
    cb_pac_lo.ax.tick_params(labelsize=6.5)
    cb_pac_lo.outline.set_linewidth(0.6)

    gs_kl = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs2[2], wspace=0.65)
    ax_k, ax_l = fig.add_subplot(gs_kl[0]), fig.add_subplot(gs_kl[1])

    sc_vars = ["slow_theta_gamma_coupling_sr", "fast_theta_gamma_coupling_py", "slow_event_rate_sr", "fast_event_rate_py"]
    sc_df = prepare_scalar_data(df, sc_vars)
    plot_scalar_comparison(ax_g, sc_df, "slow_theta_gamma_coupling_sr", r"Slow-$\gamma$ vector length (SR)")
    plot_scalar_comparison(ax_h, sc_df, "fast_theta_gamma_coupling_py", r"Mid-$\gamma$ vector length (pyr.)")
    plot_scalar_comparison(ax_k, sc_df, "slow_event_rate_sr", r"Slow-$\gamma$ rate (events/s, SR)")
    plot_scalar_comparison(ax_l, sc_df, "fast_event_rate_py", r"Mid-$\gamma$ rate (events/s, pyr.)")

    # ---------------------------------------------------------------------------
    # Panel letters A-L, above the titles
    # ---------------------------------------------------------------------------
    for ax in fig.axes:
        ax.patch.set_visible(False)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    tb = lambda a: inv.transform_bbox(a.get_tightbbox(rend))

    rows_panels = [
        [(ax_psd, "A"), (ax_b, "B"), (ax_c, "C"), (ax_d, "D")],
        [(ax_e_hi, "E"), (ax_f_hi, "F"), (ax_g, "G"), (ax_h, "H")],
        [(ax_i_hi, "I"), (ax_j_hi, "J"), (ax_k, "K"), (ax_l, "L")],
    ]
    x_first = min(tb(r[0][0]).x0 for r in rows_panels) - 0.012
    for rp in rows_panels:
        y_top = max(a.get_position().y1 for a, _ in rp) + 0.014
        for k, (a, lab) in enumerate(rp):
            if k == 0:
                x_pos = x_first
            elif lab in ("F", "J"):
                x_pos = a.get_position().x0 - 0.010
            else:
                x_pos = tb(a).x0 - 0.012
            fig.text(x_pos, y_top, lab, fontsize=10, fontweight="bold", ha="left", va="bottom", family="Arial")

    # Save
    os.makedirs(paths.output(), exist_ok=True)
    preview_png = paths.output("lfp_300dpi.png")
    plt.savefig(preview_png, dpi=300, facecolor="white", bbox_inches="tight")
    plt.savefig(paths.output("lfp.png"), dpi=600, facecolor="white", bbox_inches="tight")
    plt.savefig(paths.output("lfp.pdf"), transparent=True, dpi=600, bbox_inches="tight")
    print("Saved Fig 3 to", paths.output("lfp.png"), "and .pdf")


if __name__ == "__main__":
    main()
