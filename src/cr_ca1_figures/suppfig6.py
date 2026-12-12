"""S6 Fig: firing rate and speed coding of CA1 interneurons and pyramidal cells, session A.

  A, B   speed tuning of three narrow-spiking interneurons per genotype (A, CR;DTA-; B, CR;DTA+):
         the cells nearest to the 25th, 50th and 75th percentile of the group's speed scores.
         Dots, instantaneous firing rate against running speed (a random 8% of the samples);
         line and band, median and interquartile range in 6 cm/s windows centred every 2 cm/s
  C      speed-score distributions of narrow-spiking interneurons and pyramidal cells, with the
         definition of a speed cell, |speed score| > 0.3
  D      percentage of speed cells per cell type
  E-M    firing rate, speed score and percentage of speed cells by genotype, for narrow-spiking
         interneurons (E-G), wide-spiking interneurons (H-J) and pyramidal cells (K-M).
         Lines, median and interquartile range; triangles, cells above the axis

The tests are those of `cr_ca1_analysis.statistics.run_speed_coding_stats_rows` (cell level): Student t
when both groups pass Shapiro-Wilk, otherwise Mann-Whitney U; chi-square with Yates correction for
the speed-cell percentages, not computed when an expected count is below 5.

Writes `suppfig6_interneuron_speed_coding.png`, `.pdf` and `.svg` to the output folder and prints
the statistics.

Needs the data to run; the data locations are read from `cr_ca1_analysis.paths`.
"""
import os

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MaxNLocator

from cr_ca1_analysis import paths
import cr_ca1_analysis.statistics as S
import cr_ca1_analysis.statistics as R

STEM = paths.output("suppfig6_interneuron_speed_coding")

CTRL, EXP = "#0000FF", "#FF0000"
DARK, GREY = "#222222", "#777777"
GROUPS = [("control", CTRL, "CR;DTA−"), ("exp", EXP, "CR;DTA+")]
SEED = 0
MS2CMS = 100.0                  # speed is stored in m/s
SAMPLE_FRACTION = 0.08          # of the samples of an example cell that are drawn
WINDOW_CENTRES = (2, 45, 2)     # cm/s: first, end, step
WINDOW_HALF_WIDTH = 3.0         # cm/s
EXAMPLE_PERCENTILES = [25, 50, 75]
JITTER = 0.18
RATE_AXIS_TOP = {"narrow_spike_interneurons": 80.0, "wide_spike_interneurons": 10.0, "pyramidal": 6.0}


def style():
    plt.rcParams.update({
        "font.size": 7, "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def fmt_p(p):
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.3f}" if p < 0.01 else f"p = {p:.2f}"


def p_title(ax, p):
    """The p of the comparison above a panel; bold and red when below 0.05."""
    if p < 0.05:
        ax.set_title(fmt_p(p), fontsize=6.5, color=EXP, fontweight="bold", pad=9)
    else:
        ax.set_title(fmt_p(p), fontsize=6.5, color=GREY, pad=9)


def example_cells(sub):
    """Rows of the cells nearest to the 25th, 50th and 75th percentile of the speed scores."""
    r = pd.to_numeric(sub["speed_score"], errors="coerce")
    return [sub.loc[(r - np.percentile(r, q)).abs().idxmin()] for q in EXAMPLE_PERCENTILES]


def tuning_curve(speed, rate):
    """25th, 50th and 75th percentile of the rate in windows of running speed."""
    centres = np.arange(*WINDOW_CENTRES)
    quartiles = np.full((len(centres), 3), np.nan)
    for i, c in enumerate(centres):
        inside = (speed >= c - WINDOW_HALF_WIDTH) & (speed <= c + WINDOW_HALF_WIDTH)
        if inside.any():
            quartiles[i] = np.percentile(rate[inside], [25, 50, 75])
    return centres, quartiles


def example_panel(ax, row, color, rng):
    speed = np.asarray(row["speed_collect"], dtype=float)
    rate = np.asarray(row["speed_fr"], dtype=float)
    n = min(len(speed), len(rate))
    speed, rate = speed[:n] * MS2CMS, rate[:n]

    shown = rng.choice(n, size=int(n * SAMPLE_FRACTION), replace=False)
    ax.scatter(speed[shown], rate[shown], s=1.0, color=color, alpha=0.12, linewidths=0,
               rasterized=True)
    centres, quartiles = tuning_curve(speed, rate)
    ax.fill_between(centres, quartiles[:, 0], quartiles[:, 2], color=DARK, alpha=0.15, linewidth=0)
    ax.plot(centres, quartiles[:, 1], color=DARK, lw=1.2)

    ax.set_xlim(0, 45)
    ax.set_ylim(0, np.percentile(rate, 99))
    ax.set_xticks([0, 20, 40])
    ax.yaxis.set_major_locator(MaxNLocator(3))
    ax.set_xlabel("speed (cm/s)", fontsize=6, labelpad=1)
    ax.set_title(f"r = {row['speed_score']:.2f}", fontsize=6.5, color=DARK, pad=2)


def definition_panel(ax, narrow, pyramidal):
    """Speed-score densities of the two cell types and the cut that defines a speed cell."""
    bins = np.linspace(-0.6, 1.0, 41)
    ax.axvspan(S.FIXED_CUT, 1.0, color="#f0f0f0", lw=0)
    top = 0
    for sub, color in [(narrow, DARK), (pyramidal, "#9a9a9a")]:
        density, edges = np.histogram(pd.to_numeric(sub["speed_score"], errors="coerce").dropna(),
                                      bins=bins, density=True)
        ax.stairs(density, edges, color=color, lw=1.5)
        top = max(top, density.max())
    for x in (-S.FIXED_CUT, S.FIXED_CUT):
        ax.axvline(x, color=DARK, lw=0.8, dashes=(3, 2))
    ax.set_xlim(-0.6, 1.0)
    ax.set_ylim(0, 1.05 * top)
    ax.set_xlabel("speed score (r)")
    ax.set_ylabel("density")
    ax.text(0.73, 2.30, "narrow-spiking\ninterneurons", fontsize=6.5, color=DARK, ha="left", va="center",
            linespacing=1.1)
    ax.text(-0.085, 3.35, "pyramidal\ncells", fontsize=6.5, color="#9a9a9a", ha="right", va="center",
            linespacing=1.1)
    ax.text(0.86, 0.95, f"speed cells\n|r| > {S.FIXED_CUT}", transform=ax.get_xaxis_transform(),
            fontsize=6.5, color=DARK, ha="center", va="top")


def percent_label(ax, x, k, n, offset):
    ax.text(x, 100 * k / n + offset, f"{100 * k / n:.0f}%\n{k}/{n}", fontsize=6, color=DARK,
            ha="center", va="bottom")


def cell_type_panel(ax, populations):
    """Percentage of speed cells in each cell type, both genotypes together."""
    for x, (sub, color) in enumerate(zip(populations, ["#555555", "#999999", "#c8c8c8"])):
        k, n = int(sub["is_speed"].sum()), len(sub)
        ax.bar(x, 100 * k / n, width=0.6, color=color)
        percent_label(ax, x, k, n, 2)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["narrow\nIN", "wide\nIN", "pyramidal"], fontsize=6.5)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("speed cells (%)")


def genotype_axis(ax):
    ax.set_xlim(-0.6, 1.6)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([label for _, _, label in GROUPS], fontsize=6.5)


def strip_panel(ax, sub, column, ylabel, ylim, yticks, rng):
    """Every cell as a jittered dot; median and interquartile range; the p of the cell-level test."""
    for x, (values, (_, color, _)) in enumerate(zip(R.by_genotype(sub, column), GROUPS)):
        jitter = rng.uniform(-JITTER, JITTER, len(values))
        above = values > ylim[1]
        ax.scatter(x + jitter[~above], values[~above], s=7, color=color, alpha=0.45,
                   edgecolor="white", linewidth=0.25, zorder=2, clip_on=False)
        if above.any():
            ax.scatter(x + jitter[above], np.full(above.sum(), ylim[1]), marker="^", s=10, color=color,
                       alpha=0.8, edgecolor="white", linewidth=0.25, zorder=2, clip_on=False)
            ax.text(x, 1.04, f"+{above.sum()}", transform=ax.get_xaxis_transform(), fontsize=5.5,
                    color=GREY, ha="center", va="bottom")
        q1, median, q3 = np.percentile(values, [25, 50, 75])
        ax.plot([x - 0.28, x + 0.28], [median, median], color=DARK, lw=2, solid_capstyle="round", zorder=3)
        ax.plot([x, x], [q1, q3], color=DARK, lw=1, zorder=3)
    genotype_axis(ax)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.set_ylabel(ylabel)
    test, statistic, p = R.two_group_test(*R.by_genotype(sub, column))
    p_title(ax, p)
    return test, statistic, p


def speed_cell_panel(ax, sub):
    """Percentage of speed cells by genotype, with the chi-square test where it can be computed."""
    for x, ((k, n), (_, color, _)) in enumerate(zip(R.speed_cell_counts(sub), GROUPS)):
        ax.bar(x, 100 * k / n, width=0.55, color=color, alpha=0.85)
        percent_label(ax, x, k, n, 3)
    genotype_axis(ax)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("speed cells (%)")
    statistic, p = R.speed_cell_test(sub)
    if statistic is None:
        ax.set_title("too few speed cells to test", fontsize=6.5, color=GREY, pad=9)
    else:
        p_title(ax, p)
    return statistic, p


def panel_letters(fig, rows, letters):
    """A letter above the upper left corner of each panel, text around the axes included.

    The letters of a row stand at one height; those of the first column at one distance from the edge.
    """
    renderer = fig.canvas.get_renderer()
    to_figure = fig.transFigure.inverted()
    boxes = [[ax.get_tightbbox(renderer).transformed(to_figure) for ax in row] for row in rows]
    first_column = min(row[0].x0 for row in boxes)
    letters = iter(letters)
    for row in boxes:
        top = max(box.y1 for box in row)
        for k, box in enumerate(row):
            left = first_column if k == 0 else box.x0
            fig.text(left - 0.006, top + 0.003, next(letters), fontsize=9, fontweight="bold", ha="left",
                     va="bottom")


def main():
    matplotlib.use("Agg")
    style()
    df = R.load_cells()
    by_type = {cell_type: df[df["cell_type"] == cell_type] for cell_type, _ in R.POPULATIONS}
    narrow = by_type["narrow_spike_interneurons"]
    rng = np.random.default_rng(SEED)
    report = []

    fig = plt.figure(figsize=(7.0, 9.0))
    outer = GridSpec(3, 1, figure=fig, left=0.10, right=0.97, top=0.93, bottom=0.04,
                     height_ratios=[0.8, 0.95, 3.2], hspace=0.45)

    # A, B: example cells
    gs = outer[0].subgridspec(1, 6, wspace=0.45)
    for block, (group, color, label) in enumerate(GROUPS):
        cells = example_cells(narrow[narrow["group_ani"] == group])
        for k, row in enumerate(cells):
            ax = fig.add_subplot(gs[0, 3 * block + k])
            example_panel(ax, row, color, rng)
            if k == 0:
                ax.text(0.0, 1.32, f"{label}  narrow-spiking interneurons", transform=ax.transAxes,
                        fontsize=7, fontweight="bold", color=color, ha="left", va="baseline")
            if block == 0 and k == 0:
                ax.set_ylabel("firing rate (Hz)")
        report.append(f"Examples, {label}: speed scores "
                      + ", ".join(f"{row['speed_score']:.2f}" for row in cells)
                      + f" (percentiles {EXAMPLE_PERCENTILES} of the group)")

    # C, D: definition of a speed cell
    gs = outer[1].subgridspec(1, 2, width_ratios=[1.7, 1], wspace=0.35)
    definition_panel(fig.add_subplot(gs[0, 0]), narrow, by_type["pyramidal"])
    cell_type_panel(fig.add_subplot(gs[0, 1]), [by_type[cell_type] for cell_type, _ in R.POPULATIONS])
    for cell_type, name in R.POPULATIONS:
        sub = by_type[cell_type]
        report.append(f"{name}: {int(sub['is_speed'].sum())}/{len(sub)} speed cells "
                      f"(|speed score| > {S.FIXED_CUT})")

    # E-M: genotype comparisons, one row per cell type
    gs = outer[2].subgridspec(3, 3, wspace=0.5, hspace=1.05)
    for i, (cell_type, name) in enumerate(R.POPULATIONS):
        sub = by_type[cell_type]
        (_, n_c), (_, n_e) = R.speed_cell_counts(sub)
        top = RATE_AXIS_TOP[cell_type]
        ax = fig.add_subplot(gs[i, 0])
        test, statistic, p = strip_panel(ax, sub, "mean_firing_rate", "firing rate (Hz)", (0, top),
                                         np.linspace(0, top, 5), rng)
        ax.text(-0.42, 1.36, f"{name}  (n = {n_c} / {n_e} cells, {sub['animal_id'].nunique()} mice)",
                transform=ax.transAxes, fontsize=7, fontweight="bold", color=DARK, ha="left",
                va="bottom")
        report.append(f"{name}, firing rate: {test}, statistic = {statistic:.6g}, p = {p:.6g}")

        ax = fig.add_subplot(gs[i, 1])
        ax.axhline(S.FIXED_CUT, color=DARK, lw=0.7, dashes=(3, 2), zorder=1)
        test, statistic, p = strip_panel(ax, sub, "speed_score", "speed score (r)", (-0.7, 1.0),
                                         [-0.5, 0.0, 0.5, 1.0], rng)
        report.append(f"{name}, speed score: {test}, statistic = {statistic:.6g}, p = {p:.6g}")

        statistic, p = speed_cell_panel(fig.add_subplot(gs[i, 2]), sub)
        (k_c, _), (k_e, _) = R.speed_cell_counts(sub)
        report.append(f"{name}, speed cells: {k_c}/{n_c} vs {k_e}/{n_e}, "
                      + ("too few speed cells to test" if statistic is None else
                         f"chi-square with Yates correction = {statistic:.6g}, p = {p:.6g}"))

    axes = fig.axes
    for ax in axes:
        ax.patch.set_visible(False)
    panel_letters(fig, [axes[0:1] + axes[3:4], axes[6:8], axes[8:11], axes[11:14], axes[14:17]], "ABCDEFGHIJKLM")

    os.makedirs(os.path.dirname(STEM), exist_ok=True)
    fig.savefig(STEM + ".png", dpi=600)
    fig.savefig(STEM + ".pdf")
    fig.savefig(STEM + ".svg")
    print("wrote", STEM + ".png / .pdf / .svg\n")
    for line in report:
        print(line)


if __name__ == "__main__":
    main()
