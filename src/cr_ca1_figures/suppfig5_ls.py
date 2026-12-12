"""S5 Fig, panels L-S: spike-gamma phase locking of deep and superficial CA1 pyramidal cells.

L-O  phase histograms of the slow-gamma (30-48 Hz) burst spikes of four example cells (the keys in
     ``EXAMPLES``), with PPC, Rayleigh p and the number of spikes.
P, Q slow-gamma PPC against the pyramidal-layer and the stratum-radiatum channels; S mid-gamma
     (60-120 Hz) PPC against the pyramidal-layer channels. Units with at least 30 burst spikes.
     Above each layer: the Benjamini-Hochberg q of the Mann-Whitney U test over the family of 8 tests
     (2 layers x 2 bands x 2 channels); above the panel: the genotype-by-layer interaction on ranks
     (and, for P, of the mixed model on arcsinh-transformed PPC).
R    percentage of units locked to pyramidal-layer slow gamma (Rayleigh p < 0.05 on at least half of
     the channels), chi-square test.

Reads   deep_sup_spike_gamma_locking.csv (``cr_ca1_analysis.spike_gamma.run_spike_gamma_locking``) and
        spike_gamma_examples_cache.pkl (``cr_ca1_analysis.spike_gamma.run_spike_gamma_examples``) in the
        output folder
Writes  suppfig5_ls.pdf, .svg, .png and suppfig5_ls_600.png in the output folder. If the figure with
        panels A-K is in the output folder (suppfig5_in_out_field.pdf, written by
        ``cr_ca1_figures.suppfig5``; .svg and .png if they have been made), the two are joined, A-K
        above L-S, into suppfig5_full.pdf, .svg, .png and suppfig5_full_300dpi.png.

Run:  python -m cr_ca1_figures.suppfig5_ls
"""
import os, re, pickle, shutil, warnings
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, chi2_contingency, rankdata
from statsmodels.stats.multitest import multipletests
import statsmodels.formula.api as smf
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
from PIL import Image
from PyPDF2 import PdfReader, PdfWriter, PageObject, Transformation

from cr_ca1_analysis import paths


def main():
    matplotlib.use("Agg")

    warnings.filterwarnings("ignore")

    OUT       = paths.output()
    ORIG_PDF  = os.path.join(OUT, "suppfig5_in_out_field.pdf")
    ORIG_SVG  = os.path.join(OUT, "suppfig5_in_out_field.svg")
    ORIG_PNG  = os.path.join(OUT, "suppfig5_in_out_field.png")
    CSV_V1    = os.path.join(OUT, "deep_sup_spike_gamma_locking.csv")
    CACHE_PKL = os.path.join(OUT, "spike_gamma_examples_cache.pkl")

    BLUE = "#0000ff"
    RED  = "#ff0000"
    DARK = "#222222"
    GRAY = "#777777"
    DIV  = "#d8d8d8"

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.5,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "axes.edgecolor": DARK,
        "text.color": DARK,
        "axes.labelcolor": DARK,
        "xtick.color": DARK,
        "ytick.color": DARK,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })

    df = pd.read_csv(CSV_V1)
    df["animal_id"] = df["animal_id"].astype(str)
    with open(CACHE_PKL, "rb") as f:
        cache = pickle.load(f)

    # Four example phase histograms from four mice:
    #   L: Deep CR;DTA- (65091 u42: PPC=8.3e-3, p=0.0005, n=800)
    #   M: Deep CR;DTA+ (65588 u58: PPC=9.3e-3, p=0.0001, n=885)
    #   N: Sup  CR;DTA- (65165 u29: PPC=1.8e-3 [near Ctrl med 1.3e-3], p=0.085, n=808)
    #   O: Sup  CR;DTA+ (66538 u2:  PPC=27.3e-3, p=2.8e-9, n=680)
    EXAMPLES = [
        ("L", "CR;DTA\u2212 deep cell",        BLUE, ("deep",        "Control", "65091_2023-08-04_14-07-54_A_phy_k_manual.nwb", "42")),
        ("M", "CR;DTA+ deep cell",             RED,  ("deep",        "Exp",     "65588_2024-03-04_15-44-37_A_phy_k_manual.nwb", "58")),
        ("N", "CR;DTA\u2212 superficial cell", BLUE, ("superficial", "Control", "65165_2023-07-10_15-08-59_A_phy_k_manual.nwb", "29")),
        ("O", "CR;DTA+ superficial cell",      RED,  ("superficial", "Exp",     "66538_2024-12-16_14-08-36_A_phy_k_manual.nwb", "2")),
    ]

    def fmt_p_s5(p, sym="p"):
        if p < 0.0001:
            return f"{sym} < 0.0001"
        if p < 0.002:
            return f"{sym} = {p:.4f}"
        if p < 0.05:
            return f"{sym} = {p:.3f}"
        return f"{sym} = {p:.2f}"

    # BH-FDR q-values over the 8 tests: 2 layers x 2 bands x 2 channels (>=30 burst spikes)
    _BH8_KEYS = []
    _BH8_RAW = []
    for _base in ("slow_30_48_py_hi75", "slow_30_48_sr_hi75", "mid_60_120_py_hi75", "mid_60_120_sr_hi75"):
        _sub = df[df[f"nspk_{_base}"] >= 30].dropna(subset=[f"ppc_{_base}"])
        for _sp in ("deep", "superficial"):
            _c = _sub[(_sub["sub_population"] == _sp) & (_sub["condition"] == "Control")][f"ppc_{_base}"].values
            _e = _sub[(_sub["sub_population"] == _sp) & (_sub["condition"] == "Exp")][f"ppc_{_base}"].values
            _BH8_KEYS.append((_base, _sp))
            _BH8_RAW.append(float(mannwhitneyu(_c, _e).pvalue))
    _, _BH8_Q, _, _ = multipletests(_BH8_RAW, method="fdr_bh")
    BH8_Q_MAP = dict(zip(_BH8_KEYS, _BH8_Q))
    print("8-test BH-FDR q-values for S5 Fig P/Q/S:")
    for k, r_p, q_v in zip(_BH8_KEYS, _BH8_RAW, _BH8_Q):
        print(f"  {k[0]:20s} {k[1]:11s}: raw p = {r_p:.4f} -> BH-FDR q = {q_v:.4f}")

    def fmt_p_sci(p):
        if p < 1e-4:
            exp = int(np.floor(np.log10(p)))
            mant = p / (10 ** exp)
            return f"p = {mant:.1f}\u00d710$^{{{exp}}}$"
        if p < 0.001:
            return f"p = {p:.4f}"
        if p < 0.05:
            return f"p = {p:.3f}"
        return f"p = {p:.2f}"

    def rank_gxl_p(sub, col):
        d = sub[["condition", "sub_population", col]].dropna().copy()
        d["r"] = rankdata(d[col].values)
        d["g"] = pd.Categorical(d["condition"], categories=["Control", "Exp"])
        d["l"] = pd.Categorical(d["sub_population"], categories=["deep", "superficial"])
        m = smf.ols("r ~ g * l", data=d).fit()
        k = [c for c in m.pvalues.index if ":" in c][0]
        return float(m.pvalues[k])

    def arcsinh_lmm_gxl_p(sub, col):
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

    # Histograms L-O and population panels P-S, 7.0 in wide (504 pt)
    BOT_W = 7.0
    BOT_H = 4.25
    fig = plt.figure(figsize=(BOT_W, BOT_H), facecolor="white")

    gs_outer = gridspec.GridSpec(
        2, 1, figure=fig,
        height_ratios=[0.74, 1.05],
        hspace=0.68,
        left=0.092, right=0.978, top=0.895, bottom=0.140
    )

    # Subtle horizontal divider separating In/Out-field (A-K) from Spike-Gamma coupling (L-S)
    fig.lines.append(mlines.Line2D([0.025, 0.975], [0.985, 0.985], color="#dcdcdc", lw=0.8, transform=fig.transFigure))

    # ------------------------------------------------------------------
    # ROW 4: EXAMPLE PHASE HISTOGRAMS L, M, N, O
    # ------------------------------------------------------------------
    gs_ex = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs_outer[0], wspace=0.20)

    for col_i, (letter, title, col_hex, key) in enumerate(EXAMPLES):
        ex = cache[key]
        ax_hs = fig.add_subplot(gs_ex[col_i])

        ax_hs.text(-0.22 if col_i == 0 else -0.14, 1.24, letter, transform=ax_hs.transAxes,
                   fontsize=9.5, fontweight="bold", color="black", va="top", ha="left")
        ax_hs.set_title(title, fontsize=7.5, fontweight="bold", color=col_hex, pad=8)

        ph_deg = np.degrees(ex["phases_hi"]) % 360.0
        bins = np.linspace(0, 360, 19)  # 18 bins of 20 deg
        counts, _ = np.histogram(ph_deg, bins=bins)
        pct = 100.0 * counts / len(ph_deg)
        centers1 = 0.5 * (bins[:-1] + bins[1:])
        centers2 = np.concatenate([centers1, centers1 + 360.0])
        pct2 = np.concatenate([pct, pct])

        ax_hs.bar(centers2, pct2, width=18.5, color=col_hex, alpha=0.55, edgecolor="white", lw=0.35, zorder=2)
        # Uniform chance line (100 / 18 = 5.56%)
        ax_hs.axhline(100.0 / 18.0, color=GRAY, ls="--", lw=0.65, zorder=3)

        # First-harmonic modulation curve over the bars
        x_fit = np.linspace(0, 720, 300)
        y_fit = (100.0 / 18.0) * (1.0 + 2.0 * ex["mrl_ch"] * np.cos(np.radians(x_fit - ex["pref_deg"])))
        ax_hs.plot(x_fit, y_fit, color=col_hex, lw=1.1, alpha=0.90, zorder=4)

        # Smooth slow-gamma reference cycle at top (0 deg = peak, 180 deg = trough)
        y_top = 13.8
        y_cos = 12.45 + 0.72 * np.cos(np.radians(x_fit))
        ax_hs.plot(x_fit, y_cos, color="#555555", lw=0.75, zorder=4)

        if ex["p_ray"] < 0.05:
            pref = ex["pref_deg"]
            for p_sh in (pref, pref + 360.0):
                ax_hs.scatter([p_sh], [13.45], marker="v", s=13, color=col_hex, zorder=5)

        stat_txt = f"PPC = {ex['ppc_ch']*1e3:.1f}\u00d710$^{{-3}}$, {fmt_p_sci(ex['p_ray'])}"
        ax_hs.text(0.50, 0.825, stat_txt, transform=ax_hs.transAxes,
                   ha="center", va="top", fontsize=5.6,
                   color=col_hex if ex["p_ray"] < 0.01 else GRAY,
                   fontweight="bold" if (col_i == 3) else "normal")
        ax_hs.text(0.97, 0.705, f"n = {ex['n_hi']}", transform=ax_hs.transAxes,
                   ha="right", va="top", fontsize=5.4, color=GRAY)

        ax_hs.set_xlim(0, 720)
        ax_hs.set_ylim(0, y_top)
        ax_hs.set_xticks([0, 180, 360, 540, 720])
        ax_hs.set_xticklabels(["0", "180", "360", "540", "720"], fontsize=6.2)
        ax_hs.set_yticks([0, 4, 8])
        ax_hs.set_yticklabels(["0", "4", "8"] if col_i == 0 else [], fontsize=6.6)
        ax_hs.spines["top"].set_visible(False)
        ax_hs.spines["right"].set_visible(False)
        ax_hs.set_xlabel("Slow-\u03b3 phase (\u00b0)", fontsize=6.8, labelpad=2.5)
        if col_i == 0:
            ax_hs.set_ylabel("Burst spikes (%)", fontsize=7.0, labelpad=3)

    # ------------------------------------------------------------------
    # ROW 5: POPULATION PANELS P, Q, R, S (styled as panels H-K)
    # ------------------------------------------------------------------
    gs_pop = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs_outer[1], wspace=0.42)
    rng = np.random.default_rng(42)

    def plot_s5_strip(ax, letter, base, ylabel, ymax_m, yticks_m, show_lmm_gxl=False):
        col = f"ppc_{base}"; ncol = f"nspk_{base}"
        sub = df[df[ncol] >= 30].dropna(subset=[col]).copy()
        sub["val_m"] = sub[col].values * 1e3

        x_pos = {("deep", "Control"): 0.0, ("deep", "Exp"): 1.0, ("superficial", "Control"): 2.9, ("superficial", "Exp"): 3.9}
        ymin_m = -5.0

        ax.text(-0.34, 1.25, letter, transform=ax.transAxes,
                fontsize=9.5, fontweight="bold", color="black", va="top", ha="left")
        ax.axvline(1.95, color=DIV, lw=0.7, zorder=0)
        ax.axhline(0.0, color="#cccccc", ls=":", lw=0.6, zorder=0)

        counts_lbl = {}
        for sp in ("deep", "superficial"):
            for cond, hex_c in (("Control", BLUE), ("Exp", RED)):
                vals = sub[(sub["sub_population"] == sp) & (sub["condition"] == cond)]["val_m"].values
                counts_lbl[(sp, cond)] = len(vals)
                x0 = x_pos[(sp, cond)]
                in_m = vals <= ymax_m
                v_in = np.clip(vals[in_m], ymin_m, ymax_m)
                n_clip = int(np.sum(~in_m))
                xx = x0 + rng.normal(0, 0.105, len(v_in))
                ax.scatter(xx, v_in, s=11, color=hex_c, alpha=0.52, edgecolor="white", lw=0.3, zorder=2)

                if n_clip > 0:
                    xc = x0 + rng.normal(0, 0.08, n_clip)
                    ax.scatter(xc, np.full(n_clip, ymax_m * 0.995), marker="^", s=13,
                               color=hex_c, alpha=0.82, edgecolor="white", lw=0.25, zorder=4, clip_on=False)
                    ax.text(x0, ymax_m * 1.045, f"+{n_clip}", ha="center", va="bottom",
                            fontsize=5.8, color=GRAY)

                q25, med, q75 = np.percentile(vals, [25, 50, 75])
                ax.plot([x0, x0], [max(q25, ymin_m), min(q75, ymax_m)], color="black", lw=1.25, zorder=5)
                ax.plot([x0 - 0.24, x0 + 0.24], [med, med], color="black", lw=2.0, zorder=6)
                if cond == "Control":
                    ax.text(x0 - 0.27, med, f"{med:.1f}", ha="right", va="center",
                            fontsize=5.9, fontweight="bold", color=DARK, zorder=7)
                else:
                    ax.text(x0 + 0.27, med, f"{med:.1f}", ha="left", va="center",
                            fontsize=5.9, fontweight="bold", color=DARK, zorder=7)

            cv = sub[(sub["sub_population"] == sp) & (sub["condition"] == "Control")][col].values
            ev = sub[(sub["sub_population"] == sp) & (sub["condition"] == "Exp")][col].values
            pv = mannwhitneyu(cv, ev).pvalue
            qv = BH8_Q_MAP[(base, sp)]
            xm = 0.50 if sp == "deep" else 3.40
            ax.text(xm, ymax_m * 1.135, fmt_p_s5(qv, sym="q"), ha="center", va="bottom",
                    fontsize=6.8, fontweight="bold" if qv < 0.05 else "normal",
                    color=RED if qv < 0.05 else GRAY)

        ix_r = rank_gxl_p(sub, col)
        ix_lmm = arcsinh_lmm_gxl_p(sub, col) if show_lmm_gxl else np.nan
        if show_lmm_gxl and pd.notna(ix_lmm):
            ix_txt = f"G\u00d7L: p = {ix_r:.3f} (LMM {ix_lmm:.3f})"
        else:
            ix_txt = f"G\u00d7L: p = {ix_r:.3f}" if ix_r < 0.05 else f"G\u00d7L: p = {ix_r:.2f}"
        ax.text(1.95, ymax_m * 1.245, ix_txt, ha="center", va="bottom", fontsize=5.9,
                color=DARK if ix_r < 0.05 else GRAY, fontweight="bold" if ix_r < 0.05 else "normal")

        ax.set_xlim(-0.92, 4.82)
        ax.set_ylim(ymin_m, ymax_m * 1.03)
        ax.set_yticks(yticks_m)
        ax.set_yticklabels([str(int(y)) for y in yticks_m], fontsize=6.8)
        ax.set_xticks([0.0, 1.0, 2.9, 3.9])
        ax.set_xticklabels(["\u2212", "+", "\u2212", "+"], fontsize=7.5)
        ax.set_ylabel(ylabel, fontsize=7.2, labelpad=3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        tr = ax.get_xaxis_transform()
        ax.text(0.50, -0.17, "deep", ha="center", va="top", transform=tr, fontsize=7.0, fontweight="bold", color=DARK)
        ax.text(3.40, -0.17, "superficial", ha="center", va="top", transform=tr, fontsize=7.0, fontweight="bold", color=DARK)
        ax.text(0.50, -0.28, f"{counts_lbl[('deep','Control')]} / {counts_lbl[('deep','Exp')]}", ha="center", va="top", transform=tr, fontsize=6.0, color=GRAY)
        ax.text(3.40, -0.28, f"{counts_lbl[('superficial','Control')]} / {counts_lbl[('superficial','Exp')]}", ha="center", va="top", transform=tr, fontsize=6.0, color=GRAY)
        if letter == "P":
            ax.text(-0.92, -0.095, "CR;DTA", ha="right", va="top", transform=tr, fontsize=6.2, color=GRAY)

    def plot_s5_locked_pct(ax, letter, base, ylabel):
        scol = f"sig_{base}"; ncol = f"nspk_{base}"
        sub = df[df[ncol] >= 30].dropna(subset=[scol]).copy()

        x_pos = {("deep", "Control"): 0.0, ("deep", "Exp"): 1.0, ("superficial", "Control"): 2.9, ("superficial", "Exp"): 3.9}
        ax.text(-0.34, 1.25, letter, transform=ax.transAxes,
                fontsize=9.5, fontweight="bold", color="black", va="top", ha="left")
        ax.axvline(1.95, color=DIV, lw=0.7, zorder=0)

        counts_lbl = {}
        for sp in ("deep", "superficial"):
            tab = []
            for cond, hex_c in (("Control", BLUE), ("Exp", RED)):
                vals = sub[(sub["sub_population"] == sp) & (sub["condition"] == cond)][scol].values
                hit = int(np.sum(vals >= 0.5))
                tot = len(vals)
                pct = 100.0 * hit / tot
                se = 100.0 * np.sqrt((pct/100.0) * (1.0 - pct/100.0) / tot)
                counts_lbl[(sp, cond)] = tot
                tab.append([hit, tot - hit])
                x0 = x_pos[(sp, cond)]
                ax.bar(x0, pct, width=0.64, color=hex_c, alpha=0.62, edgecolor=DARK, lw=0.7, zorder=2)
                ax.errorbar(x0, pct, yerr=se, fmt="none", ecolor="black", lw=1.0, capsize=2.2, zorder=4)
                ax.text(x0, pct + se + 2.2, f"{pct:.0f}%", ha="center", va="bottom",
                        fontsize=6.4, fontweight="bold", color=DARK)
            pv = chi2_contingency(tab)[1]
            xm = 0.50 if sp == "deep" else 3.40
            ax.text(xm, 73.5, fmt_p_s5(pv), ha="center", va="bottom",
                    fontsize=6.8, fontweight="bold" if pv < 0.05 else "normal",
                    color=RED if pv < 0.05 else GRAY)

        ax.text(1.95, 81.5, "Rayleigh p < 0.05 (PY)", ha="center", va="bottom", fontsize=5.9, color=GRAY)
        ax.set_xlim(-0.92, 4.82)
        ax.set_ylim(0, 68)
        ax.set_yticks([0, 20, 40, 60])
        ax.set_yticklabels(["0", "20", "40", "60"], fontsize=6.8)
        ax.set_xticks([0.0, 1.0, 2.9, 3.9])
        ax.set_xticklabels(["\u2212", "+", "\u2212", "+"], fontsize=7.5)
        ax.set_ylabel(ylabel, fontsize=7.2, labelpad=3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        tr = ax.get_xaxis_transform()
        ax.text(0.50, -0.17, "deep", ha="center", va="top", transform=tr, fontsize=7.0, fontweight="bold", color=DARK)
        ax.text(3.40, -0.17, "superficial", ha="center", va="top", transform=tr, fontsize=7.0, fontweight="bold", color=DARK)
        ax.text(0.50, -0.28, f"{counts_lbl[('deep','Control')]} / {counts_lbl[('deep','Exp')]}", ha="center", va="top", transform=tr, fontsize=6.0, color=GRAY)
        ax.text(3.40, -0.28, f"{counts_lbl[('superficial','Control')]} / {counts_lbl[('superficial','Exp')]}", ha="center", va="top", transform=tr, fontsize=6.0, color=GRAY)

    axP = fig.add_subplot(gs_pop[0])
    axQ = fig.add_subplot(gs_pop[1])
    axR = fig.add_subplot(gs_pop[2])
    axS = fig.add_subplot(gs_pop[3])

    plot_s5_strip(axP, "P", "slow_30_48_py_hi75", "Slow-\u03b3 PPC (PY, \u00d710$^{-3}$)", ymax_m=40, yticks_m=[0, 10, 20, 30, 40], show_lmm_gxl=True)
    plot_s5_strip(axQ, "Q", "slow_30_48_sr_hi75", "Slow-\u03b3 PPC (SR, \u00d710$^{-3}$)", ymax_m=50, yticks_m=[0, 10, 20, 30, 40, 50], show_lmm_gxl=False)
    plot_s5_locked_pct(axR, "R", "slow_30_48_py_hi75", "Slow-\u03b3 locked cells (%)")
    plot_s5_strip(axS, "S", "mid_60_120_py_hi75", "Mid-\u03b3 PPC (PY, \u00d710$^{-3}$)",  ymax_m=40, yticks_m=[0, 10, 20, 30, 40], show_lmm_gxl=False)

    bot_pdf = os.path.join(OUT, "suppfig5_ls.pdf")
    bot_svg = os.path.join(OUT, "suppfig5_ls.svg")
    bot_png = os.path.join(OUT, "suppfig5_ls.png")
    bot_png600 = os.path.join(OUT, "suppfig5_ls_600.png")
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(bot_pdf, facecolor="white")
    fig.savefig(bot_svg, facecolor="white")
    fig.savefig(bot_png, dpi=300, facecolor="white")
    fig.savefig(bot_png600, dpi=600, facecolor="white")
    plt.close(fig)

    # 1) Joined PDF, panels A-K above L-S
    w_top = h_top = H_tot = None
    if os.path.exists(ORIG_PDF):
        r_top = PdfReader(ORIG_PDF).pages[0]
        r_bot = PdfReader(bot_pdf).pages[0]
        w_top, h_top = float(r_top.mediabox.width), float(r_top.mediabox.height)
        w_bot, h_bot = float(r_bot.mediabox.width), float(r_bot.mediabox.height)
        H_tot = h_top + h_bot

        merged_page = PageObject.create_blank_page(width=w_top, height=H_tot)
        r_top.add_transformation(Transformation().translate(0, h_bot))
        merged_page.merge_page(r_top)
        merged_page.merge_page(r_bot)

        out_pdf = os.path.join(OUT, "suppfig5_full.pdf")
        writer = PdfWriter()
        writer.add_page(merged_page)
        with open(out_pdf, "wb") as f:
            writer.write(f)

    # 2) Joined SVG
    if os.path.exists(ORIG_SVG) and w_top is not None:
        with open(ORIG_SVG, "r") as f:
            s_top = f.read()
        with open(bot_svg, "r") as f:
            s_bot = f.read()

        def extract_svg_inner(txt):
            return re.search(r'<svg[^>]*>(.*)</svg>', txt, flags=re.S).group(1)

        inner_top = extract_svg_inner(s_top)
        inner_bot = extract_svg_inner(s_bot)
        inner_bot = re.sub(r'\bid="([^"]+)"', r'id="b_\1"', inner_bot)
        inner_bot = re.sub(r'url\(#([^)]+)\)', r'url(#b_\1)', inner_bot)
        inner_bot = re.sub(r'href="#([^"]+)"', r'href="#b_\1"', inner_bot)

        out_svg = os.path.join(OUT, "suppfig5_full.svg")
        merged_svg = (
            '<?xml version="1.0" encoding="utf-8" standalone="no"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
            f'width="{w_top:.1f}pt" height="{H_tot:.1f}pt" viewBox="0 0 {w_top:.1f} {H_tot:.1f}" version="1.1">\n'
            f'<rect width="{w_top:.1f}" height="{H_tot:.1f}" fill="#ffffff"/>\n'
            f'<g id="top_in_out_field">{inner_top}</g>\n'
            f'<g id="bot_spike_gamma" transform="translate(0, {h_top:.2f})">{inner_bot}</g>\n'
            '</svg>\n'
        )
        with open(out_svg, "w") as f:
            f.write(merged_svg)

    # 3) Joined PNG at 600 dpi and a copy at half the size
    if os.path.exists(ORIG_PNG):
        im_top = Image.open(ORIG_PNG).convert("RGB")
        im_bot600 = Image.open(bot_png600).convert("RGB")
        if im_bot600.width != im_top.width:
            im_bot600 = im_bot600.resize((im_top.width, int(round(im_bot600.height * im_top.width / im_bot600.width))), Image.LANCZOS)
        im_full600 = Image.new("RGB", (im_top.width, im_top.height + im_bot600.height), (255, 255, 255))
        im_full600.paste(im_top, (0, 0))
        im_full600.paste(im_bot600, (0, im_top.height))
        out_png600 = os.path.join(OUT, "suppfig5_full.png")
        im_full600.save(out_png600, dpi=(600, 600))

        im_prev = im_full600.resize((im_full600.width // 2, im_full600.height // 2), Image.LANCZOS)
        im_prev.save(os.path.join(OUT, "suppfig5_full_300dpi.png"), dpi=(300, 300))

    print(f"S5 Fig, panels L-S, written to {bot_pdf}")


if __name__ == "__main__":
    main()
