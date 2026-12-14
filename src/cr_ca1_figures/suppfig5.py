"""Supplementary Figure 5, panels A-K: firing inside and outside the place field.

A-C  schematic firing rate against position, no data: the control field (A),
     prediction 1 "more excitable" (B) and prediction 2 "less spatially
     specific" (C).
D-G  two example superficial place cells, the control cell in blue (D, E) and the
     experimental cell in red (F, G). D, F: rate map (20 x 20 bins, speed-filtered,
     smoothed) with the detected field outlined, below it the in-field rate and the
     in / out-of-field ratio. E, G: path of the animal (grey line), spikes inside the
     field (grey dots) and outside it (coloured dots), the field as a dashed outline,
     below it the number of out-of-field spikes, the time spent out of the field
     and their ratio, the out-of-field rate.
H  in-field mean rate (Hz)            I  in-field peak rate (Hz)
J  out-of-field rate (Hz)             K  in / out-of-field ratio

H-K: every pyramidal cell with at least one detected place field is one dot, blue for
CR;DTA- and red for CR;DTA+, in the deep and in the superficial layer; the horizontal
bar is the median, the vertical line the interquartile range, both over all cells of
the group. Cells above the top of the axis are drawn as triangles at the axis top and
counted as "+n" above it. Above each pair: the two-sided Mann-Whitney U p value of
control against experimental (red and bold when p < 0.05).

Reads   tables/functional_properties_with_python_measurements_pycirc_infield.pkl
        (all panels D-K; D-G take the spike times of the two example cells from it)
        nwb/63383_2024-07-25_12-57-40_A_phy_k_manual.nwb   position, panels D, E
        nwb/63385_2024-07-30_14-48-28_A_phy_k_manual.nwb   position, panels F, G
        The NWB files are looked for in the data folder. When one of them is missing,
        panels D-G are drawn as empty frames with the text "NWB files not found";
        the other panels do not depend on them.
Writes  suppfig5_in_out_field.pdf, .svg and .png in the output folder.

Run:  python -m cr_ca1_figures.suppfig5
"""
from cr_ca1_analysis import paths


def main():
    """Draw panels A-K of Supplementary Figure 5 and save them."""
    import os
    import numpy as np
    import pandas as pd
    from scipy.stats import mannwhitneyu
    import matplotlib.pyplot as plt
    from matplotlib.transforms import blended_transform_factory

    CONTROL_IDS = ["65165", "65091", "63383", "66539", "65622"]
    POSITIONS = [0.0, 1.0, 2.556, 3.556]
    LAYERS = [("deep", 0.5, [0, 1]), ("superficial", 3.056, [2, 3])]
    XLIM = (-0.611, 4.278)
    PANELS = [
        ("H", "in_field_rate", "in-field mean rate (Hz)", 0.09, 20.0,
         [0, 4, 8, 12, 16, 20], "%.1f"),
        ("I", "field_peak_rate", "in-field peak rate (Hz)", 0.33, 25.0,
         [0, 5, 10, 15, 20, 25], "%.1f"),
        ("J", "out_field_rate", "out-of-field rate (Hz)", 0.57, 2.5,
         [0.0, 0.5, 1.0, 1.5, 2.0, 2.5], "%.2f"),
        ("K", "in_out_ratio", "in / out-of-field ratio", 0.81, 80.0,
         [0, 20, 40, 60, 80], "%.1f"),
    ]
    LETTERS = [("A", 0.0338, 0.9756), ("B", 0.3758, 0.9756), ("C", 0.6969, 0.9756),
               ("D", 0.0338, 0.6840), ("E", 0.2904, 0.6840), ("F", 0.5676, 0.6840),
               ("G", 0.7751, 0.6840), ("H", 0.0338, 0.3707), ("I", 0.2740, 0.3707),
               ("J", 0.5100, 0.3707), ("K", 0.7538, 0.3707)]
    COLORS = {"control": "#0000FF", "exp": "#FF0000"}
    JITTER = 0.19
    # Example cells of panels D-G: session, unit_name, group, heading, left edge of the two axes.
    EXAMPLES = [
        ("63383_2024-07-25_12-57-40_A_phy_k_manual.nwb", 2, "control",
         "CR;DTA\u2212  superficial place cell", 0.09, 0.2976362),
        ("63385_2024-07-30_14-48-28_A_phy_k_manual.nwb", 28, "exp",
         "CR;DTA+  superficial place cell", 0.5736036, 0.7812398),
    ]
    HALF_BAR = 0.289

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "sans-serif"],
        "font.size": 7,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "svg.fonttype": "path",
    })

    df = pd.read_pickle(paths.project(
        "tables/functional_properties_with_python_measurements_pycirc_infield.pkl"))
    units = df
    df = df[(df["buzaki_py_cell_type"] == "pyramidal") & (df["session"] == "A")].copy()
    df["animal_id"] = df["animal_id"].astype(str)
    df["group_ani"] = np.where(df["animal_id"].isin(CONTROL_IDS), "control", "exp")
    fd = df[df["in_out_ratio"].notna() & df["sub_population"].isin(["deep", "superficial"])]

    fig = plt.figure(figsize=(7.0, 7.6))

    # Panels A-C: schematic firing rate against position, not data.
    xx = np.linspace(0, 1, 600)
    field = np.exp(-(xx - 0.5) ** 2 / (2 * 0.065 ** 2))
    control = 0.5 + 5 * field
    schematic = {}
    for letter, left, ylabel in (("A", 0.0900, "firing rate (Hz)"),
                                 ("B", 0.4111, None), ("C", 0.7322, None)):
        ax = fig.add_axes([left, 0.7707, 0.2378, 0.1593])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 11.6)
        ax.set_yticks([0, 5, 10])
        ax.set_xticks([])
        ax.set_xlabel("position", fontsize=7)
        if ylabel is not None:
            ax.set_ylabel(ylabel, fontsize=7)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.patch.set_visible(False)
        ax.axvspan(0.38, 0.62, facecolor="#e8e8e8", edgecolor="none", zorder=0)
        schematic[letter] = ax

    schematic["A"].plot(xx, control, color="#0000FF", linewidth=2)
    fig.text(0.1914, 0.9218, "in-field", ha="left", va="baseline", fontsize=6.0,
             color="#777777", fontweight="normal")
    fig.text(0.2617, 0.9218, "out-of-field", ha="left", va="baseline", fontsize=6.0,
             color="#777777", fontweight="normal")
    fig.text(0.0948, 0.7316, "schematic, not to scale", ha="left", va="baseline",
             fontsize=5.5, color="#777777", fontweight="normal")
    fig.text(0.1865, 0.9464, "Control", ha="left", va="baseline", fontsize=7.0,
             color="#222222", fontweight="normal")

    pred1 = 0.9 + 9 * field
    schematic["B"].plot(xx, pred1, color="#777777", linewidth=2)
    schematic["B"].fill_between(xx, control, pred1, color="#777777", alpha=0.25)
    schematic["B"].plot(xx, control, color="#0000FF", linewidth=1,
                        linestyle=(0, (2, 2)))
    fig.text(0.5125, 0.9218, "in-field", ha="left", va="baseline", fontsize=6.0,
             color="#777777", fontweight="normal")
    fig.text(0.5827, 0.9218, "out-of-field", ha="left", va="baseline", fontsize=6.0,
             color="#777777", fontweight="normal")
    fig.text(0.4864, 0.7297, "not observed", ha="left", va="baseline", fontsize=7.0,
             color="#777777", fontweight="bold")
    fig.text(0.4443, 0.9602, "Prediction 1: more excitable", ha="left", va="baseline",
             fontsize=7.0, color="#777777", fontweight="normal")
    fig.text(0.4621, 0.9464, "(everything scales up)", ha="left", va="baseline",
             fontsize=7.0, color="#777777", fontweight="normal")

    pred2 = control + 1.2 / (1 + np.exp(-(np.abs(xx - 0.5) - 0.130) / 0.0225))
    schematic["C"].plot(xx, pred2, color="#FF0000", linewidth=2)
    ml = xx <= 0.378
    mr = xx >= 0.622
    schematic["C"].fill_between(xx[ml], control[ml], pred2[ml], color="#FF0000", alpha=0.3)
    schematic["C"].fill_between(xx[mr], control[mr], pred2[mr], color="#FF0000", alpha=0.3)
    schematic["C"].plot(xx, control, color="#0000FF", linewidth=1,
                        linestyle=(0, (2, 2)))
    schematic["C"].annotate("", xy=(0.18, 1.49), xytext=(0.18, 3.51),
                            arrowprops=dict(arrowstyle="-|>", color="#FF0000", lw=0.8,
                                            mutation_scale=4))
    fig.text(0.7472, 0.8401, "extra firing", ha="left", va="baseline", fontsize=6.0,
             color="#ff0000", fontweight="normal")
    fig.text(0.7333, 0.8284, "outside the field", ha="left", va="baseline",
             fontsize=6.0, color="#ff0000", fontweight="normal")
    fig.text(0.8335, 0.9218, "in-field", ha="left", va="baseline", fontsize=6.0,
             color="#777777", fontweight="normal")
    fig.text(0.9038, 0.9218, "out-of-field", ha="left", va="baseline", fontsize=6.0,
             color="#777777", fontweight="normal")
    fig.text(0.7800, 0.7297, "observed in CR;DTA+", ha="left", va="baseline",
             fontsize=7.0, color="#ff0000", fontweight="bold")
    fig.text(0.7361, 0.9603, "Prediction 2: less spatially specific", ha="left",
             va="baseline", fontsize=7.0, color="#ff0000", fontweight="bold")
    fig.text(0.7315, 0.9464, "(field unchanged, background rises)", ha="left",
             va="baseline", fontsize=7.0, color="#ff0000", fontweight="bold")

    # Panels D-G: two example cells, computed as in cr_ca1_analysis.place_fields
    # (infield_outfield_rates): speed-filtered position and spikes, 20 x 20 bins.
    nwb_files = [os.path.join(paths.data("nwb"), example[0]) for example in EXAMPLES]
    have_nwb = all(os.path.exists(nwb_file) for nwb_file in nwb_files)
    if have_nwb:
        import pynapple as nap
        import cr_ca1_analysis.spatial as mapp
        from cr_ca1_analysis.spatial import (pos2speed, load_speed_fromNWB,
                                             Speed_filtered_spikes,
                                             separate_fields_by_laplace)
    for (session, unit, group, heading, left_map, left_path), nwb_file in zip(EXAMPLES,
                                                                              nwb_files):
        ax_map = fig.add_axes([left_map, 0.4599155, 0.1887602, 0.1738581])
        ax_path = fig.add_axes([left_path, 0.4599155, 0.1887602, 0.1738581])
        for ax in (ax_map, ax_path):
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor(COLORS[group])
                spine.set_linewidth(1.2)
        ax_map.text(0.0, 1.2, heading, transform=ax_map.transAxes, ha="left",
                    va="baseline", fontsize=7, color=COLORS[group], fontweight="bold")
        if not have_nwb:
            for ax in (ax_map, ax_path):
                ax.text(0.5, 0.5, "NWB files not found", transform=ax.transAxes,
                        ha="center", va="center", fontsize=6, color="#777777")
            continue

        row = units[(units["session_id"] == session)
                    & (units["unit_name"].astype(str) == str(unit))].iloc[0]
        pos = load_speed_fromNWB(nap.load_file(nwb_file)["XY_mid_brain"])
        _, comb, mask, *_ = pos2speed(pos[:, 0], pos[:, 1], pos[:, 2],
                                      filter_speed=True, min_speed=0.05)
        spikes = Speed_filtered_spikes(np.asarray(row["spike_times"]), pos[:, 0], mask)
        t, x, y = comb[:, 0], comb[:, 1], comb[:, 2]
        smooth = mapp.SpatialMap(box_size=[1.0, 1.0], bin_size=0.05, smoothing=0.05)
        rate_map = smooth.rate_map(x, y, t, spikes)
        labels = separate_fields_by_laplace(rate_map, threshold=0.1, minimum_field_area=4)
        raw = mapp.SpatialMap(box_size=[1.0, 1.0], bin_size=0.05, smoothing=0)
        spike_map = raw.spike_map(x, y, t, spikes, mask_zero_occupancy=False)
        occupancy = raw.occupancy_map(x, y, t, mask_zero_occupancy=False)
        infield = labels >= 1
        outfield = (occupancy > 0) & ~infield
        in_rate = spike_map[infield].sum() / occupancy[infield].sum()
        out_spikes = spike_map[outfield].sum()
        out_time = occupancy[outfield].sum()
        out_rate = out_spikes / out_time
        peak = np.nanmax(rate_map)

        # D, F: rate map, x to the right and y upwards, field outline in cyan.
        ax_map.imshow(rate_map.T, origin="lower", cmap="magma", vmin=0, vmax=peak)
        ax_map.contour(infield.T.astype(float), levels=[0.5], colors="#00c8e0",
                       linewidths=1)
        ax_map.set_title(f"rate map (peak {peak:.0f} Hz)", fontsize=6, color="#222222",
                         pad=3)
        ax_map.text(0.5, -0.06, f"in-field {in_rate:.1f} Hz\nin/out ratio "
                    f"{in_rate / out_rate:.0f}", transform=ax_map.transAxes, ha="center",
                    va="top", fontsize=6.5, color="#222222")

        # E, G: path and spikes; a spike is where the animal was in its position sample.
        sample = np.searchsorted(t, spikes, side="right") - 1
        end = t[-1] + np.median(np.diff(t))
        sample = sample[(sample >= 0) & (spikes <= end)]
        spike_x, spike_y = x[sample], y[sample]
        column = np.clip(np.searchsorted(smooth.xbins, spike_x, side="right") - 1, 0, 19)
        line = np.clip(np.searchsorted(smooth.ybins, spike_y, side="right") - 1, 0, 19)
        inside = infield[column, line]
        centres = (np.arange(20) + 0.5) * 0.05
        ax_path.set_xlim(0, 1)
        ax_path.set_ylim(0, 1)
        ax_path.plot(x, y, color="#c9c9c9", linewidth=0.25, zorder=1, rasterized=True)
        ax_path.contour(centres, centres, infield.T.astype(float), levels=[0.5],
                        colors="#222222", linewidths=1, linestyles="--")
        ax_path.scatter(spike_x[inside], spike_y[inside], s=1.2, color="#9a9a9a",
                        linewidths=0, zorder=2, rasterized=True)
        ax_path.scatter(spike_x[~inside], spike_y[~inside], s=5, color=COLORS[group],
                        linewidths=0, zorder=3, rasterized=True)
        ax_path.set_title("path + spikes", fontsize=6, color="#222222", pad=3)
        ax_path.text(0.5, -0.06, f"out-of-field: {out_spikes:.0f} spikes / {out_time:.0f} s"
                     f"\n= {out_rate:.2f} Hz", transform=ax_path.transAxes, ha="center",
                     va="top", fontsize=6.5, color=COLORS[group], fontweight="bold")

    rng = np.random.default_rng(0)

    for letter, column, ylabel, left, ytop, yticks, fmt in PANELS:
        ax = fig.add_axes([left, 0.105, 0.16, 0.218])
        ax.set_xlim(*XLIM)
        ax.set_ylim(0.0, ytop)
        ax.set_yticks(yticks)
        ax.set_ylabel(ylabel, fontsize=7)
        ax.set_xticks(POSITIONS)
        ax.set_xticklabels(["\u2212", "+", "\u2212", "+"], fontsize=6.5)
        ax.tick_params(axis="y", labelsize=7)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.plot([1.778, 1.778], [0, ytop], color="#e0e0e0", linewidth=0.8,
                solid_capstyle="butt", zorder=1)

        for name, centre, columns in LAYERS:
            layer = fd[fd["sub_population"] == name]
            counts = []
            for group in ("control", "exp"):
                sub = layer[layer["group_ani"] == group]
                position = POSITIONS[columns[0 if group == "control" else 1]]
                values = pd.to_numeric(sub[column], errors="coerce").to_numpy(float)
                values = values[~np.isnan(values)]
                counts.append(len(values))
                x = position + rng.uniform(-JITTER, JITTER, len(values))
                inside = values <= ytop
                ax.scatter(x[inside], values[inside], s=6, marker="o", facecolor=COLORS[group],
                           alpha=0.5, edgecolor="white", linewidth=0.25, zorder=3)
                above = int((~inside).sum())
                if above:
                    ax.scatter(x[~inside], np.full(above, ytop), s=9, marker="^",
                               clip_on=False, facecolor=COLORS[group], alpha=0.8,
                               edgecolor="white", linewidth=0.25, zorder=3)
                    ax.text(position, 0.3328, f"+{above}", transform=blended_transform_factory(
                        ax.transData, fig.transFigure), ha="center", va="baseline",
                        fontsize=5, color="#777777", zorder=6)
                q25, q75 = np.percentile(values, [25, 75])
                ax.plot([position, position], [q25, q75], color="#222222", linewidth=1, zorder=4)
                median = np.median(values)
                ax.plot([position - HALF_BAR, position + HALF_BAR], [median, median],
                        color="#222222", linewidth=2, solid_capstyle="round", zorder=5)
                ax.text(position + 0.322, median, fmt % median, va="center", ha="left",
                        fontsize=5.5, color="#222222", zorder=6,
                        bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=0.6))
            control = pd.to_numeric(layer[layer["group_ani"] == "control"][column], errors="coerce")
            experiment = pd.to_numeric(layer[layer["group_ani"] == "exp"][column], errors="coerce")
            p = mannwhitneyu(control.dropna(), experiment.dropna(), alternative="two-sided").pvalue
            text = f"p = {p:.2f}" if p >= 0.01 else f"p = {p:.3f}"
            ax.text(centre, 0.3579, text, transform=blended_transform_factory(
                ax.transData, fig.transFigure), ha="center", va="baseline", fontsize=6,
                color="#FF0000" if p < 0.05 else "#777777",
                fontweight="bold" if p < 0.05 else "normal", zorder=6)
            figure_y = blended_transform_factory(ax.transData, fig.transFigure)
            ax.text(centre, 0.0529, name, transform=figure_y, ha="center",
                    va="baseline", fontsize=6.5, color="#222222", fontweight="bold")
            ax.text(centre, 0.0259, f"{counts[0]} / {counts[1]}", transform=figure_y,
                    ha="center", va="baseline", fontsize=5.5, color="#777777")

        if letter == "H":
            ax.text(-0.611, 0.0786, "CR;DTA", transform=blended_transform_factory(
                ax.transData, fig.transFigure), ha="right", va="baseline", fontsize=6,
                color="#777777")

    for letter, x, y in LETTERS:
        fig.text(x, y, letter, fontsize=9, fontweight="bold", va="baseline")

    for suffix, kwargs in (("pdf", {}), ("svg", {}), ("png", {"dpi": 600})):
        fig.savefig(paths.output(f"suppfig5_in_out_field.{suffix}"), **kwargs)
    plt.close(fig)
    print("saved ->", paths.output("suppfig5_in_out_field.pdf"))


if __name__ == "__main__":
    main()
