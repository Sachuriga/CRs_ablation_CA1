"""S3 Fig panels C-D: silicon-probe targeting drawn on author-traced CCFv3 outlines.

C  dorsal (horizontal) view of the right dorsal hippocampus - CA1 and dentate gyrus outlines - with
   the six shank sites at their stereotaxic coordinates (Methods: shank 1 AP -1.8 / ML 1.1; shank 6
   AP -2.5 / ML 1.8 from bregma; 200 um spacing). Inset: whole-brain silhouette with the field of
   view. Bar chart: single units recorded per shank, split into deep and superficial.
D  coronal outlines at the two reference planes, with the corresponding shank track.

Every line is traced by this code from the CCFv3 label volume (see cr_ca1_figures.suppfig3_outlines);
no Allen Institute image is reproduced. PLOS: 19.05 cm wide, Arial 8-12 pt, 300 dpi RGB TIFF (LZW).

Usage: python -m cr_ca1_figures.suppfig3_cd [--cm W H] [--out BASENAME]
       --cm   overall size in centimetres (default 19.05 x 6.40, the PLOS full width)
       --out  output basename, written to the output folder
"""
import argparse
import pathlib

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image

from cr_ca1_analysis import paths

UNITS = paths.project("tables/4depth.pkl")
DEFAULT_OUT = "S3Fig_CD_probe_targeting"

COL = {"deep": "#DAA400", "superficial": "#5C406B"}
C_BRAIN, C_CA1, C_SUB, C_TRACK = "0.55", "#2F6F8F", "0.72", "0.15"
CM = 1 / 2.54

# Methods: the two reference points that define the implant axis, and the probe geometry.
SHANK1 = (-1.8, 1.1)          # (AP, ML) in mm from bregma
SHANK6 = (-2.5, 1.8)
N_SHANK, PITCH_UM = 6, 200.0

VIEW = dict(ml=(-0.15, 4.35), ap=(-4.35, -0.20))      # panel C field of view, mm

def shank_coords():
    """Six shank sites, interpolated between the two reference points."""
    a, b = np.array(SHANK1), np.array(SHANK6)
    pts = a + np.linspace(0, 1, N_SHANK)[:, None] * (b - a)
    span = np.hypot(*(b - a)) * 1000.0
    print(f"reference points {span:.0f} um apart; {N_SHANK - 1} x {PITCH_UM:.0f} um = "
          f"{(N_SHANK - 1) * PITCH_UM:.0f} um nominal (discrepancy {span - (N_SHANK - 1) * PITCH_UM:+.0f} um)")
    return pts                                        # (6, 2) as (AP, ML)


def load_units():
    d = pd.read_pickle(UNITS)
    d = d[d["sub_population"].isin(("deep", "superficial"))].copy()
    d["shank"] = pd.to_numeric(d["shank_group"], errors="coerce").astype(int)
    n = (d.groupby(["shank", "sub_population"]).size().unstack(fill_value=0)
         .reindex(range(N_SHANK), fill_value=0)
         .reindex(columns=["deep", "superficial"], fill_value=0))
    print(f"{len(d)} units | {d['animal_id'].nunique()} mice | per shank:\n{n.to_string()}")
    return n, len(d), d["animal_id"].nunique()


def groups(store, tag, name):
    return [store[k] for k in sorted(store.files) if k.startswith(f"{tag}_{name}_")]


def draw(ax, store, tag, name, color, lw, fill=None, z=1, right_only=False):
    for c in groups(store, tag, name):
        if right_only and np.nanmedian(c[:, 0]) < 0:
            continue
        if fill is not None:
            ax.fill(c[:, 0], c[:, 1], color=fill, lw=0, zorder=z - 0.5)
        ax.plot(c[:, 0], c[:, 1], color=color, lw=lw, solid_joinstyle="round", zorder=z)


def main():
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    })
    ap = argparse.ArgumentParser()
    ap.add_argument("--cm", nargs=2, type=float, default=[19.05, 6.4], metavar=("W", "H"))
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()
    out = pathlib.Path(paths.output(args.out))

    store = np.load(paths.output("ccf_outlines.npz"))
    pts, (n, n_units, n_mice) = shank_coords(), load_units()

    W, H = args.cm
    SX, SY = W / 19.05, H / 6.4        # the layout below is written for the full-width default
    fig = plt.figure(figsize=(W * CM, H * CM))

    def axes_cm(x, y_top, w, h, equal=True):
        x, w = x * SX, w * SX
        y_top, h = y_top * SY, h * SY
        ax = fig.add_axes([x / W, 1 - (y_top + h) / H, w / W, h / H])
        if equal:
            ax.set_aspect("equal")
        return ax

    # ------------------------------------------------------- C: dorsal view, zoomed
    axc = axes_cm(1.15, 0.60, 5.2, 4.95)
    draw(axc, store, "dor", "dg", C_SUB, 0.6, fill="0.94", z=1)
    draw(axc, store, "dor", "ca1", C_CA1, 1.0, fill="#E7F0F5", z=2, right_only=True)

    axc.plot(pts[:, 1], pts[:, 0], color=C_TRACK, lw=0.9, zorder=5, solid_capstyle="round")
    axc.scatter(pts[:, 1], pts[:, 0], s=92, facecolor="white", edgecolor=C_TRACK,
                linewidth=0.9, zorder=7)
    for i, (ap, ml) in enumerate(pts):
        axc.text(ml, ap, str(i + 1), ha="center", va="center", fontsize=8, zorder=8)
    axc.annotate("shank 1\n(AP −1.8, ML 1.1)", (pts[0, 1], pts[0, 0]),
                 textcoords="offset points", xytext=(-6, 13), ha="center", va="bottom",
                 fontsize=8, color="0.25", linespacing=1.3)
    axc.annotate("shank 6\n(AP −2.5, ML 1.8)", (pts[5, 1], pts[5, 0]),
                 textcoords="offset points", xytext=(7, -14), ha="center", va="top",
                 fontsize=8, color="0.25", linespacing=1.3)
    axc.text(2.55, -1.12, "CA1", fontsize=8, color=C_CA1, ha="center", va="bottom")
    axc.text(3.30, -3.80, "DG", fontsize=8, color="0.45", ha="left", va="center")

    axc.set_xlim(*VIEW["ml"])
    axc.set_ylim(*VIEW["ap"])
    axc.set_xticks([0, 1, 2, 3, 4])
    axc.set_yticks([-1, -2, -3, -4])
    axc.set_yticklabels(["−1", "−2", "−3", "−4"])
    axc.set_xlabel("ML from bregma (mm)", fontsize=8, labelpad=1.5)
    axc.set_ylabel("AP from bregma (mm)", fontsize=8, labelpad=1.5)
    axc.tick_params(length=2.2, pad=1.5, labelsize=8)
    for s in ("top", "right"):
        axc.spines[s].set_visible(False)

    # orientation inset: whole brain seen from above, with the field of view
    axi = fig.add_axes([(1.15 + 4.05) * SX / W, 1 - (0.60 + 1.26) * SY / H,
                        1.15 * SX / W, 1.24 * SY / H])
    axi.set_aspect("equal")
    axi.set_axis_off()
    draw(axi, store, "dor", "brain", "0.5", 0.5, fill="0.95", z=1)
    axi.add_patch(Rectangle((VIEW["ml"][0], VIEW["ap"][0]),
                            np.ptp(VIEW["ml"]), np.ptp(VIEW["ap"]),
                            fill=False, ec=C_CA1, lw=0.7, zorder=4))
    axi.plot(0, 0, marker="+", ms=4, mew=0.8, color="k", zorder=5)
    axi.text(-0.6, 1.0, "bregma", fontsize=8, ha="right", va="bottom", color="0.3")
    axi.set_xlim(-6.0, 6.0)
    axi.set_ylim(-8.2, 5.8)

    # ------------------------------------------------------- C: units per shank
    axb = axes_cm(7.55, 1.15, 2.15, 3.55, equal=False)
    idx = np.arange(N_SHANK)
    axb.bar(idx, n["deep"], color=COL["deep"], width=0.74, lw=0)
    axb.bar(idx, n["superficial"], bottom=n["deep"], color=COL["superficial"], width=0.74, lw=0)
    axb.set_xticks(idx, [str(i + 1) for i in idx])
    axb.set_xlabel("shank", fontsize=8, labelpad=1.5)
    axb.set_ylabel("single units", fontsize=8, labelpad=1.5)
    axb.tick_params(length=2.2, pad=1.5, labelsize=8)
    axb.set_ylim(0, max(n.sum(axis=1)) * 1.08)
    for s in ("top", "right"):
        axb.spines[s].set_visible(False)
    axb.legend(handles=[Line2D([], [], marker="s", ls="", ms=4.5, mfc=COL[k], mec="none", label=k)
                        for k in ("deep", "superficial")],
               fontsize=8, frameon=False, loc="lower left", bbox_to_anchor=(-0.16, 1.00),
               handletextpad=0.3, labelspacing=0.2, borderpad=0)
    axb.text(1.0, -0.265, f"{n_units} units, {n_mice} mice", transform=axb.transAxes,
             fontsize=8, color="0.35", ha="right", va="top")

    # ------------------------------------------------------- D: coronal planes
    for j, (tag, ap_mm, shank_i) in enumerate([("cor-1p80", -1.8, 0), ("cor-2p50", -2.5, 5)]):
        ax = axes_cm(10.45 + j * 4.38, 0.80, 4.25, 4.60)
        ax.set_axis_off()
        draw(ax, store, tag, "brain", C_BRAIN, 0.7, fill="0.965", z=1)
        draw(ax, store, tag, "dg", C_SUB, 0.6, z=2)
        draw(ax, store, tag, "ca3", C_SUB, 0.6, z=2)
        draw(ax, store, tag, "ca1", C_CA1, 1.0, z=3)

        ml = pts[shank_i, 1]
        near = np.concatenate([c for c in groups(store, tag, "ca1") if np.nanmedian(c[:, 0]) > 0])
        sel = near[np.abs(near[:, 0] - ml) < 0.22]
        dv_bot = float(sel[:, 1].max()) if len(sel) else 2.1
        ax.plot([ml, ml], [-0.45, dv_bot], color=C_TRACK, lw=1.4, solid_capstyle="butt", zorder=6)
        ax.plot([ml], [dv_bot], marker="v", ms=3.2, color=C_TRACK, mec="none", zorder=7)
        ax.text(ml + 0.3, -0.45, f"shank {shank_i + 1}", fontsize=8, ha="left", va="center",
                color="0.2")

        ax.set_xlim(-6.1, 6.1)
        ax.set_ylim(7.4, -1.05)
        ax.text(-5.9, -0.9, f"AP {ap_mm:+.1f} mm".replace("-", "\u2212"), fontsize=8,
                ha="left", va="top", color="0.3")
        if j == 0:
            ax.plot([-5.9, -4.9], [6.95, 6.95], color="k", lw=1.2, solid_capstyle="butt")
            ax.text(-5.4, 6.66, "1 mm", fontsize=8, ha="center", va="bottom")
            # name every structure that is drawn, on the hemisphere without the shank track
            ax.text(-2.9, 0.70, "CA1", fontsize=8, color=C_CA1, ha="center", va="bottom")
            ax.text(-3.30, 2.25, "CA3", fontsize=8, color="0.45", ha="right", va="center")
            ax.text(-1.25, 2.95, "DG", fontsize=8, color="0.45", ha="center", va="top")

    # ------------------------------------------------------- panel letters
    for letter, x in [("C", 0.10), ("D", 9.70)]:
        fig.text(x * SX / W, 1 - 0.28 * SY / H, letter, fontsize=10, fontweight="bold",
                 va="top", ha="left")

    for ext in ("pdf", "svg"):
        fig.savefig(out.with_suffix("." + ext))
    fig.savefig(out.with_suffix(".png"), dpi=400)
    fig.savefig(out.with_suffix(".tiff"), dpi=300, pil_kwargs={"compression": "tiff_lzw"})
    Image.open(out.with_suffix(".tiff")).convert("RGB").save(
        out.with_suffix(".tiff"), compression="tiff_lzw", dpi=(300, 300))
    print(f"\nwrote {out}.{{pdf,svg,png,tiff}} | {W:.2f} x {H:.2f} cm | "
          f"{Image.open(out.with_suffix('.tiff')).size} px")


if __name__ == "__main__":
    main()
