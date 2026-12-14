"""Figure 4: deep versus superficial CA1 pyramidal cells.

Needs the data to run; the data locations are read from `cr_ca1_analysis.paths`.
"""
from cr_ca1_analysis import paths


def main():
    # %% [0]
    # --- imports (cleaned up; were duplicated a bunch before) ---
    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    from scipy import stats
    from matplotlib.offsetbox import OffsetImage, AnnotationBbox

    # ### Load data & define groups
    #
    # Functional table -> pyramidal cells; control vs ablated IDs; pull the deep/superficial info-rate series used for the example rate maps.

    # %% [2]
    # data prep
    # load the functional-properties table and keep only pyramidal cells
    df_good = pd.read_pickle(paths.project('tables/functional_properties_with_python_measurements_pycirc.pkl'))
    df_py = df_good[df_good['buzaki_py_cell_type']=='pyramidal']
    df = df_py
    base_folder = paths.output("Results/Functional_cell_type")
    # animal IDs: control vs ablated (DTA+)
    control_ids = ['65165', '65091', '63383', '66539', '65622']
    exp_ids = ['65588', '63385', '66538', '66537', '66922']
    sessions = ["A"]

    # Put this near the top of your script
    auto_legend_text = []

    for session in sessions:
        # Filter for sessions
        if session == "Total":
            df_a = df
        else:
            df_a = df[df['session'] == session]

        # Separate into control and experimental groups
        control_df = df_a[df_a['animal_id'].isin(control_ids)]
        exp_df = df_a[df_a['animal_id'].isin(exp_ids)]


    df_con_deep = control_df[control_df['sub_population']=="deep"].reset_index(drop=True)['Information_content_rate']
    df_con_superficial = control_df[control_df['sub_population']=="superficial"].reset_index(drop=True)['Information_content_rate']
    df_exp_deep = exp_df[exp_df['sub_population']=="deep"].reset_index(drop=True)['Information_content_rate']
    df_exp_superficial = exp_df[exp_df['sub_population']=="superficial"].reset_index(drop=True)['Information_content_rate']

    # helper: bin cells by info rate so the example rate-map thumbnails line up nicely

    # ### Rate-map thumbnail helpers

    # %% [4]
    def group_indices_by_step(df_col, step=0.075):
        used_indices = set()
        result = []
        values = df_col.copy()
        max_val = values.max()

        while len(used_indices) < len(values):
            remaining = values[~values.index.isin(used_indices)]
            if remaining.empty:
                break

            current_group = []
            current_val = remaining.min()
            current_idx = remaining.idxmin()
            current_group.append(current_idx)
            used_indices.add(current_idx)

            while True:
                target_val = current_val + step
                remaining = values[~values.index.isin(used_indices)]
                if remaining.empty:
                    break

                # pick the value closest to (and >=) target_val
                diffs = remaining - target_val
                diffs = diffs[diffs >= 0]
                if diffs.empty:
                    break

                next_idx = diffs.idxmin()
                current_val = values[next_idx]
                current_group.append(next_idx)
                used_indices.add(next_idx)

            result.append(current_group)

        return result
    results_con_deep = group_indices_by_step(df_con_deep)
    results_con_superficial = group_indices_by_step(df_con_superficial)
    results_exp_deep = group_indices_by_step(df_exp_deep)
    results_exp_superficial = group_indices_by_step(df_exp_superficial)

    # draw one row of rate-map thumbnails for a given group/layer
    def plot_rate_map_panel(ax, results_con, df, sublayer="deep", group="control", map_color='jet', y_limit=5, show_xlabel=True, row_label=None):
        i_row = 0
        base_y = 0.35
        y_step = 0.5

        for indices in results_con:
            y_coord = base_y + (i_row * y_step)

            if len(indices) > 0:
                values = [df[i] for i in indices]
                num_ratemaps = len(indices)
                for i, (idx, value) in enumerate(zip(indices, values)):
                    img_path = paths.output(f"Results/rate map histogram/{group}/{sublayer}/{map_color}/{idx}.png")
                    plot_image_at_xy(ax, img_path, value, y_coord, max_size=0.014)
            i_row += 1

        ax.set_xlim(0, 4.5)
        ax.set_ylim(0, y_limit)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(True)
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='x', labelsize=10.5)
        # information is bits per spike (not spikes/bit); label only the bottom band
        if show_xlabel:
            ax.set_xlabel("Spatial information (bits / spike)", fontsize=10.5)
        else:
            ax.set_xlabel("")
            ax.tick_params(axis='x', labelbottom=False)
        ax.set_yticks([])
        # thin guide lines that do not overpower the data, clipped to the panel height
        ax.vlines(x=[1, 2, 3, 4], ymin=0, ymax=y_limit, colors='0.75', linestyles=(0, (4, 4)), linewidth=0.6, zorder=0)
        if row_label:
            ax.text(-0.02, 0.5, row_label, transform=ax.transAxes, rotation=90,
                    ha='right', va='center', fontsize=7, fontweight='bold')

    # Function to load and plot an image with dynamic size adjustment
    # drop a single rate-map png onto the axes at (x, y)
    def plot_image_at_xy(ax, img_path, x, y, max_size=0.09):
        if os.path.exists(img_path):
            img = plt.imread(img_path)
            img_height, img_width = img.shape[:2]
            aspect_ratio = img_width / img_height

            # Calculate zoom based on max_size and aspect ratio
            trans = ax.transData
            fig = ax.get_figure()
            dpi = fig.dpi
            xlim = ax.get_xlim()
            data_width = xlim[1] - xlim[0]
            bbox = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
            axes_width_pixels = bbox.width * dpi
            pixels_per_data = axes_width_pixels / data_width
            size_pixels = max_size * pixels_per_data

            zoom = 0.017  # Adjust this value to control ratemap size
            imagebox = OffsetImage(img, zoom=zoom)
            ab = AnnotationBbox(imagebox, (x, y), frameon=False, pad=0)
            ax.add_artist(ab)
            return ab
        else:
            print(f"Image {img_path} not found")
            return None

    # ### Build the combined units table (all sessions stitched together)

    # %% [6]
    import os
    import pandas as pd
    import seaborn as sns
    import matplotlib.pyplot as plt
    from scipy.stats import ks_2samp, shapiro, ttest_ind, mannwhitneyu
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    import numpy as np

    # Data loading
    folder_path = paths.project("file_with_table/ripple_ch")

    # grab all the per-session unit tables
    def get_pkl_files(folder_path):
        all_files = os.listdir(folder_path)
        pkl_files = [f for f in all_files if f.endswith("withDLC.pkl")]
        return pkl_files

    target_prefixes_control = ['65165', '65091', '63383', '66539', '65622']
    target_prefixes_exp = ['65588', '63385', '66538', '66537', '66922']
    pkl_files = get_pkl_files(folder_path)

    # Variables to analyze
    variables = ['Information_content_rate', 'Sparsity', 'Field_size', 'Averate_rate', 'Selectivity', 'stability_ma']
    titles = ['Spatial information\n(bits/spike)', 'Sparsity', 'Max Field Size', 'Firing Rate (Hz)', 'Selectivity', 'Stability']



    all_dfs = []

    # Process each pickle file
    for file in pkl_files:
        try:
            df = pd.read_pickle(os.path.join(folder_path, file))
        except Exception as e:
            continue

        df = df[(df['buzaki_py_cell_type'] == "pyramidal") & (df['session'] == "A")]
        if df.empty:
            print(f"Warning: File {file} has no pyramidal cells")
            continue
        try:
            animal_id = df['animal_id'].iloc[0]
        except KeyError:
            print(f"Warning: File {file} does not have 'animal_id' column")
            continue
        if any(animal_id.startswith(prefix) for prefix in target_prefixes_control):
            df['group_ani'] = 'control'
        elif any(animal_id.startswith(prefix) for prefix in target_prefixes_exp):
            df['group_ani'] = 'exp'
        else:
            print(f"Warning: animal_id {animal_id} does not match any group")
            continue
        all_dfs.append(df)

    y_pos = "addjust y r2"
    combined_df=[]
    # stitch every session's units into one big table
    combined_df = pd.concat(all_dfs, ignore_index=True)
    combined_df['depth'] = combined_df[y_pos].apply(lambda x: 'deep' if x > 0 else 'superficial')
    combined_df['group_depth'] = combined_df['group_ani'] + '_' + combined_df['depth']

    # Convert variables to numeric and handle invalid values
    for var in variables:
        combined_df[var] = pd.to_numeric(combined_df[var], errors='coerce')
        if combined_df[var].isna().any():
            print(f"Warning: {var} contains NaN values after conversion to numeric")

    # Function to test normality and choose test
    # old helper: check normality then pick t-test vs Mann-Whitney (figure now uses the mixed model instead)

    # ### Normality test-picker + group labels
    #
    # `choose_stat_test`: Shapiro-Wilk per group, then t-test / Welch / Mann-Whitney U. The figure uses these cell-level p-values (cell = unit).
    #

    # %% [8]
    def choose_stat_test(data1, data2, var_name, group1_name, group2_name):
        # Drop NaN values and ensure numeric
        data1 = data1.dropna()
        data2 = data2.dropna()

        # Check for non-numeric values
        if not np.issubdtype(data1.dtype, np.number) or not np.issubdtype(data2.dtype, np.number):
            print(f"Error: Non-numeric data detected in {var_name} for {group1_name} or {group2_name}")
            print(f"{group1_name} dtype: {data1.dtype}, {group2_name} dtype: {data2.dtype}")
            print(f"{group1_name} sample: {data1.head()}")
            print(f"{group2_name} sample: {data2.head()}")
            return "Invalid", np.nan, np.nan

        # Check if data is empty after dropping NaNs
        if len(data1) == 0 or len(data2) == 0:
            print(f"Error: Empty dataset for {var_name} in {group1_name} or {group2_name} after dropping NaNs")
            return "Empty", np.nan, np.nan

        # Perform Shapiro-Wilk test for normality
        stat1, p1 = shapiro(data1)
        stat2, p2 = shapiro(data2)

        print(f"{var_name} - {group1_name} Shapiro-Wilk: p={p1:.4f}")
        print(f"{var_name} - {group2_name} Shapiro-Wilk: p={p2:.4f}")

        # Choose test based on normality
        if p1 > 0.05 and p2 > 0.05:  # Both are normal
            print(f"{var_name} - Using t-test (both groups normal)")
            stat, p = ttest_ind(data1, data2, equal_var=True)  # Assuming equal variances
            test_name = "t-test"
        else:
            print(f"{var_name} - Using Mann-Whitney U test (non-normal distribution)")
            stat, p = mannwhitneyu(data1, data2, alternative='two-sided')
            test_name = "Mann-Whitney U"

        return test_name, stat, p

    group_ani = []
    control_ids = ['65165', '65091', '63383', '66539', '65622']
    exp_ids = ['65588', '63385', '66538', '66537', '66922']
    for index, row in combined_df.iterrows():
        if str(row['matlab_animal']) in control_ids:
            group_ani.append("control")
        else:
            group_ani.append("exp")
    combined_df['group_ani']=None
    combined_df['group_ani']=group_ani

    # ### Place-cell counts per layer (for the proportion bars)

    # %% [10]
    # count place vs non-place cells per layer for the proportion bars
    from scipy.stats import binomtest
    control_df_deep = combined_df[(combined_df['group_ani'] == 'control') & (combined_df['sub_population'] == 'deep')]
    exp_df_deep = combined_df[(combined_df['group_ani'] == 'exp') & (combined_df['sub_population'] == 'deep')]


    control_df_place = control_df_deep[(control_df_deep['h_0_place_cell'] == 1) & 
                                    (control_df_deep['Information_content_rate'] >= 1.68) & 
                                    (control_df_deep['matlab_maxfsize'] >= 20) ]
    exp_df_place = exp_df_deep[(exp_df_deep['h_0_place_cell'] == 1) & 
                            (exp_df_deep['Information_content_rate'] >= 1.68) & 
                            (exp_df_deep['matlab_maxfsize'] >= 20) ]
    # Calculate numbers for pie charts
    control_place_deep = len(control_df_place)
    control_non_place_deep = len(control_df_deep) - control_place_deep
    exp_place_deep = len(exp_df_place)
    exp_non_place_deep = len(exp_df_deep) - exp_place_deep
    result = binomtest(exp_place_deep, len(exp_df_deep), p=(control_place_deep /len(control_df_deep)), alternative='less')
    p_value_deep = result.pvalue

    from scipy.stats import binomtest
    control_df_superficial = combined_df[(combined_df['group_ani'] == 'control') & (combined_df['sub_population'] == 'superficial')]
    exp_df_superficial = combined_df[(combined_df['group_ani'] == 'exp') & (combined_df['sub_population'] == 'superficial')]


    control_df_place_superficial = control_df_superficial[(control_df_superficial['h_0_place_cell'] == 1) & 
                                    (control_df_superficial['Information_content_rate'] >= 1.68) & 
                                    (control_df_superficial['matlab_maxfsize'] >= 20)]
    exp_df_place_superficial = exp_df_superficial[(exp_df_superficial['h_0_place_cell'] == 1) & 
                            (exp_df_superficial['Information_content_rate'] >= 1.68) & 
                            (exp_df_superficial['matlab_maxfsize'] >= 20) ]

    # Calculate numbers for pie charts
    control_place_superficial = len(control_df_place_superficial)
    control_non_place_superficial = len(control_df_superficial) - control_place_superficial
    exp_place_superficial = len(exp_df_place_superficial)
    exp_non_place_superficial = len(exp_df_superficial) - exp_place_superficial
    result = binomtest(exp_place_superficial, len(exp_df_superficial), p=(control_place_superficial /len(control_df_superficial)), alternative='less')
    p_value_superficial = result.pvalue

    # ## Fig 4 — deep vs superficial CA1
    #
    # The whole figure is built in one cell (keeps the inline backend happy so it actually renders). Style + helpers up top, then the panels row by row, then save.

    # %% [12]
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    import seaborn as sns
    from matplotlib.collections import LineCollection
    from probeinterface import Probe, ProbeGroup
    import probeinterface as pi
    from probeinterface.plotting import plot_probe
    from scipy.stats import ks_2samp # (other stats libs)
    from scipy.stats import chi2_contingency

    # ==========================================
    # 1. CONFIGURATION & STYLE (journal-style layout)
    # ==========================================
    FONT_SIZE = 7
    TEXT_KWARGS = {'fontsize': FONT_SIZE, 'color': 'black'}
    PALETTE = {'control': 'blue', 'exp': 'red'}  # keep the original blue/red scheme

    # big multi-panel figure for the whole deep/superficial story
    fig = plt.figure(figsize=(7.2, 11), dpi=1200)

    plt.rcParams.update({
        'font.size': FONT_SIZE,
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'sans-serif'],
        'axes.labelsize': FONT_SIZE,
        'axes.titlesize': FONT_SIZE,
        'xtick.labelsize': FONT_SIZE,
        'ytick.labelsize': FONT_SIZE,
        'legend.fontsize': FONT_SIZE,
        'axes.linewidth': 0.8,       # thicker axis spines
        'xtick.major.width': 0.8,    
        'ytick.major.width': 0.8,
        'xtick.direction': 'out',    
        'ytick.direction': 'out',
        'axes.spines.top': False,    
        'axes.spines.right': False,
        'axes.labelpad': 5,
        'ytick.major.pad': 2,
        'xtick.major.pad': 1,        # tick labels a bit closer to the axis
        'ytick.major.size': 3,
        'xtick.major.size': 3,
        'pdf.fonttype': 42,          # keep fonts editable in the PDF
        'ps.fonttype': 42
    })

    # grid layout: top row = signals/probe/bars, then rate-map rows, then the stats rows
    gs = gridspec.GridSpec(7, 8, height_ratios=[1.5,1,1,1,1,1,1], width_ratios=[1, 1, 1, 1, 1, 1, 1, 1])

    # ==========================================
    # 2. plotting helpers
    # ==========================================
    # ==========================================
    # 2. plotting helpers
    # ==========================================

    def _mixedlm_p(d, y_col):
        """LMM p for genotype with animal as random intercept (right-skewed metrics logged)."""
        import statsmodels.formula.api as smf
        import warnings as _w
        LOGV = {'Information_content_rate', 'Field_size', 'Averate_rate', 'Selectivity'}
        dd = d[['animal_id', 'group_ani', y_col]].copy()
        dd['y'] = pd.to_numeric(dd[y_col], errors='coerce')
        dd = dd.dropna(subset=['y'])
        if y_col in LOGV:
            dd = dd[dd['y'] > 0]; dd['y'] = np.log(dd['y'])
        dd['g'] = pd.Categorical(dd['group_ani'], categories=['control', 'exp'])
        with _w.catch_warnings():
            _w.simplefilter('ignore')
            try:
                return smf.mixedlm("y ~ g", dd, groups=dd['animal_id']).fit(reml=True).pvalues.get('g[T.exp]', np.nan)
            except Exception:
                return np.nan


    def _gee_place_p(cdf, layer):
        """Cluster-robust logistic (GEE, cluster=animal) p for place-cell proportion."""
        import statsmodels.formula.api as smf
        import statsmodels.api as sm
        import warnings as _w
        d = cdf[cdf['sub_population'] == layer].copy()
        d['is_place'] = ((d['h_0_place_cell'] == 1)
                         & (pd.to_numeric(d['Information_content_rate'], errors='coerce') >= 1.68)
                         & (pd.to_numeric(d['matlab_maxfsize'], errors='coerce') >= 20)).astype(int)
        d['g'] = pd.Categorical(d['group_ani'], categories=['control', 'exp'])
        d = d.dropna(subset=['is_place'])
        with _w.catch_warnings():
            _w.simplefilter('ignore')
            try:
                m = smf.gee("is_place ~ g", "animal_id", d, family=sm.families.Binomial(),
                            cov_struct=sm.cov_struct.Exchangeable()).fit()
                return m.pvalues.get('g[T.exp]', np.nan)
            except Exception:
                return np.nan


    def plot_elegant_comparison(ax, df, x_col, y_col, p_val, title, ylim=None):
        """Cell-level plot: faint violin (cell distribution) + every cell + median and IQR.
        Significance = the cell-level test passed in as p_val (choose_stat_test:
        Shapiro-Wilk -> t-test / Welch / Mann-Whitney U), cell = unit, as in the
        original submission."""
        plot_order = ['control', 'exp']
        xmap = {'control': 0, 'exp': 1}
        base = {'control': '#0000FF', 'exp': '#FF0000'}
        d = df.dropna(subset=[y_col]).copy()

        sns.violinplot(data=d, x=x_col, y=y_col, order=plot_order, ax=ax, hue=x_col,
                       palette=base, cut=0, inner=None, linewidth=0, legend=False)
        for coll in ax.collections:
            coll.set_alpha(0.15)

        for g in plot_order:
            yy = pd.to_numeric(d[d[x_col] == g][y_col], errors='coerce').dropna().values
            if len(yy) == 0:
                continue
            xx = np.random.default_rng(0).normal(xmap[g], 0.06, len(yy))
            ax.scatter(xx, yy, s=2.5, color=base[g], alpha=0.45, linewidth=0, zorder=2)
            q1, med, q3 = np.percentile(yy, [25, 50, 75])
            ax.plot([xmap[g] - 0.22, xmap[g] + 0.22], [med, med], color='k', lw=1.4, zorder=5,
                    solid_capstyle='round')
            ax.plot([xmap[g], xmap[g]], [q1, q3], color='k', lw=0.8, zorder=5)

        ax.set_ylabel(title, **TEXT_KWARGS)
        ax.set_xlabel('')
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['CR;DTA-', 'CR;DTA+'], rotation=-45, ha='left', rotation_mode='anchor', **TEXT_KWARGS)

        if ylim is not None:
            ax.set_ylim(*ylim)
        else:
            ax.set_ylim(bottom=0)
        ylo, yhi = ax.get_ylim()

        if pd.notna(p_val):
            ax.set_title(f"p = {p_val:.3f}" if p_val >= 0.001 else "p < 0.001", fontsize=6)
        if pd.notna(p_val) and p_val < 0.05:
            bar_h = (yhi - ylo) * 0.03
            y0 = ylo + (yhi - ylo) * 0.90
            sig = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*'
            ax.plot([0, 0, 1, 1], [y0, y0 + bar_h, y0 + bar_h, y0], color='black', lw=0.8)
            ax.text(0.5, y0 + bar_h * 2.0, sig, ha='center', va='center', **TEXT_KWARGS)


    def add_bracket_to_bar(ax, x_pos, y_max, p_val):
        """Bracket + explicit p-value annotation for the proportion bars (chi-square p)."""
        y_range = ax.get_ylim()[1]
        bar_h = y_range * 0.03
        p_txt = f"p = {p_val:.3g}" if pd.notna(p_val) else "p = n/a"
        if pd.notna(p_val) and p_val < 0.05:
            sig = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*'
            bracket_y = [y_max + bar_h, y_max + bar_h*1.8, y_max + bar_h*1.8, y_max + bar_h]
            ax.plot([x_pos[0], x_pos[0], x_pos[1], x_pos[1]], bracket_y, color='black', lw=0.8)
            ax.text((x_pos[0]+x_pos[1])/2, y_max + bar_h*2.8, f"{sig}  {p_txt}", ha='center', va='center', **TEXT_KWARGS)
        else:
            ax.text((x_pos[0]+x_pos[1])/2, y_max + bar_h*2.0, p_txt, ha='center', va='center', **TEXT_KWARGS)


    # ==========================================

    # Row 0: Signals, Probe, Barplot
    # ==========================================
    linewidth = 0.6 
    ax1_1 = fig.add_subplot(gs[0, 0])

    # -- Single-shank electrode layout (ASSY-236-F) --
    # Drawn from the .prb geometry actually used for channel selection, so the panel
    # and the Methods cannot disagree. One shank carries 10-11 sites in two columns
    # 16.5 um apart with a 15 um vertical step, spanning only ~150 um in depth --
    # which is what limits how deep the stratum radiatum channel can sit.
    _prb = {}
    exec(open(paths.probe_file()).read(),
         {'np': np}, _prb)
    _g = _prb['channel_groups'][1]                      # a representative 11-site shank
    _sh = pd.DataFrame([{'ch': ch, 'x': _g['geometry'][ch][0], 'y': _g['geometry'][ch][1]}
                        for ch in _g['channels']]).sort_values('y', ascending=False).reset_index(drop=True)
    _sh['x'] -= _sh['x'].min()
    _sh['y'] -= _sh['y'].min()

    _mid = len(_sh) // 2                                # pyramidal-layer centre site
    _sr = _mid + 4                                      # stratum radiatum site, 60 um below

    # shank outline: straight body with a tapered tip
    _w, _ytop, _ybot = 42.0, _sh['y'].max() + 26, _sh['y'].min() - 16
    ax1_1.add_patch(plt.Polygon(
        [(-14, _ytop), (_w - 14, _ytop), (_w - 14, _ybot + 20), (_w / 2 - 14, _ybot),
         (-14, _ybot + 20)],
        closed=True, facecolor='#EDEDED', edgecolor='#9A9A9A', linewidth=0.6, zorder=1))

    for i, r in _sh.iterrows():
        if i == _mid:
            fc, ec, z = '#FF0000', 'black', 4
        elif i == _sr:
            fc, ec, z = '#1E90FF', 'black', 4
        else:
            fc, ec, z = 'white', '#4D4D4D', 3
        ax1_1.add_patch(plt.Circle((r['x'], r['y']), 5.2, facecolor=fc, edgecolor=ec,
                                   linewidth=0.5, zorder=z))

    ax1_1.annotate('', xy=(_sh['x'].max() + 26, _sh.loc[_mid, 'y']),
                   xytext=(_sh['x'].max() + 26, _sh.loc[_sr, 'y']),
                   arrowprops=dict(arrowstyle='<->', linewidth=0.6, color='black'), zorder=5)
    ax1_1.text(_sh['x'].max() + 30, (_sh.loc[_mid, 'y'] + _sh.loc[_sr, 'y']) / 2,
               '60 μm', rotation=90, ha='left', va='center', fontsize=5)
    ax1_1.text(_sh['x'].max() + 12, _sh.loc[_mid, 'y'], 'pyr.', color='#FF0000',
               ha='left', va='center', fontsize=5)
    ax1_1.text(_sh['x'].max() + 12, _sh.loc[_sr, 'y'], 's.r.', color='#1E90FF',
               ha='left', va='center', fontsize=5)
    ax1_1.text(_sh['x'].mean(), _ytop + 6, '15 μm\npitch', ha='center', va='bottom',
               fontsize=5)

    ax1_1.set_xlim(-22, _sh['x'].max() + 58)
    ax1_1.set_ylim(_ybot - 8, _ytop + 34)
    ax1_1.set_aspect('equal')
    ax1_1.axis('off')

    # -- Ripples --
    ax1_2 = fig.add_subplot(gs[0, 1])
    fs_rip = 1000  
    t = np.linspace(0, 0.5, int(fs_rip * 1))  
    n_channels = 11  
    f_ripple = 150  
    noise_level = 0.1  

    amplitudes = (np.float32([0.15066703, 0.15041492, 0.15354033, 0.15755153, 0.16833866, 0.17786268, 0.18966555, 0.19084985, 0.18718866, 0.18549542, 0.17947777])*10)**5
    amplitudes = amplitudes / np.max(amplitudes) / 0.5
    centers = [0.23, 0.27]  

    signals = []
    for i in range(n_channels):
        signal = np.zeros_like(t)
        center = centers[i % 2]
        amp = amplitudes[i]
        envelope = amp * np.exp(-((t - center) ** 2) / (2 * 0.01 ** 2))
        ripple = envelope * np.sin(2 * np.pi * f_ripple * t)
        noise = noise_level * np.random.randn(len(t))
        signal += ripple + noise
        signals.append(signal)

    max_amp_idx = 6
    for i in range(n_channels):
        if i == max_amp_idx:
            ax1_2.plot(t, signals[i] + i * 2, color='#FF0000', linewidth=linewidth+0.3, label='Max Amplitude', zorder=5)
        else:
            ax1_2.plot(t, signals[i] + i * 2, color='black', linewidth=linewidth)

    ax1_2.invert_yaxis()
    ax1_2.axis('off')
    ax1_2.set_xlim(.2, .3)

    # -- Probe Plot --
    ax1_3 = fig.add_subplot(gs[0, 2:6])
    probe = pi.get_probe('cambridgeneurotech', 'ASSY-236-F')
    df = pd.read_pickle(paths.project("file_with_table/ripple_ch/63383_2024-07-25_A_units_table_withDLC.pkl"))

    mapping_to_device = [
        41, 39, 38, 37, 35, 34, 33, 32, 29, 30, 28, 26, 25, 24, 22, 20,
        46, 45, 44, 43, 42, 40, 36, 31, 27, 23, 21, 18, 19, 17, 16, 14,
        55, 53, 54, 52, 51, 50, 49, 48, 47, 15, 13, 12, 11, 9, 10, 8,
        63, 62, 61, 60, 59, 58, 57, 56, 7, 6, 5, 4, 3, 2, 1, 0
    ]
    probe.set_device_channel_indices(mapping_to_device)
    probe_df = probe.to_dataframe(complete=True)

    probegroup = ProbeGroup()
    probegroup.add_probe(probe)
    plot_probe(probe, contacts_colors="#D3D3D3", ax=ax1_3) 

    df_py_1 = df[df['addjust y r2'] > 0] 
    sns.scatterplot(x=df_py_1['x'], y=df_py_1['y'], s=35, alpha=0.9, marker='^', edgecolor='orange', facecolor='none', linewidth=1.0, ax=ax1_3, zorder=3)
    df_py_2 = df[df['addjust y r2'] <= 0] 
    sns.scatterplot(x=df_py_2['x'], y=df_py_2['y'], s=35, alpha=0.9, marker='^', edgecolor='darkviolet', facecolor='none', linewidth=1.0, ax=ax1_3, zorder=3)

    chs = [20, 6, 28, 53, 44]
    line_length = 100 
    for ch in chs:
        temp = probe_df[probe_df['device_channel_indices'] == ch]
        if not temp.empty:
            x, y = temp['x'].iloc[0], temp['y'].iloc[0]
            ax1_3.plot([x - line_length/2, x + line_length/2], [y, y], 'k--', linewidth=0.6, alpha=0.7)

    ax1_3.axis('off')
    ax1_3.set_title('')

    # -- Position Barplot --
    ax1_4 = fig.add_subplot(gs[0, 6:8])
    y_pos = "addjust y r2"
    sns.barplot(data=combined_df, x='group_ani', y=y_pos, hue='group_depth', ax=ax1_4, width=0.95, errorbar='se', errwidth=1.2, capsize=0)

    for patch in ax1_4.patches:
        patch.set_linewidth(1.0)
        try:
            hue = ax1_4.get_legend().get_texts()[ax1_4.patches.index(patch) % len(ax1_4.get_legend().get_texts())].get_text()
            if 'superficial' in hue:
                patch.set_facecolor('#B755E1')
                patch.set_edgecolor('#4D4D4D')
            else:
                patch.set_facecolor('#FFBB41')
                patch.set_edgecolor('#4D4D4D')
        except: pass 

    ax1_4.set_xlabel('')
    ax1_4.set_ylabel('μm')
    sns.despine(ax=ax1_4, trim=True, offset=3)
    if ax1_4.get_legend(): ax1_4.get_legend().remove()
    # depth colour key (same orange/purple as the probe triangles in ax1_3)
    from matplotlib.patches import Patch
    ax1_4.legend(handles=[Patch(facecolor='#FFBB41', edgecolor='#4D4D4D', label='Deep'),
                          Patch(facecolor='#B755E1', edgecolor='#4D4D4D', label='Sup.')],
                 fontsize=5, frameon=False, loc='upper center',
                 bbox_to_anchor=(0.5, 1.28), ncol=2, handlelength=1.0,
                 handletextpad=0.4, columnspacing=0.8)
    ax1_4.set_yticks([-20, 0, 20])

    # (tick-label fix)
    ax1_4.set_xlim(-0.55, 1.55)
    ax1_4.set_xticks([0, 1])
    ax1_4.set_xticklabels(['CR;DTA-', 'CR;DTA+'], rotation=-45, ha='left', **TEXT_KWARGS)


    # ==========================================

    # Row 1, 2, 4, 5: Rate Maps 
    # (local helper functions, unchanged)
    # ==========================================
    ax2 = fig.add_subplot(gs[1, :])
    ax3 = fig.add_subplot(gs[2, :])
    ax5 = fig.add_subplot(gs[4, :])
    ax6 = fig.add_subplot(gs[5, :])

    # only the bottom band carries the x-axis label; each band is labelled by layer x genotype
    plot_rate_map_panel(ax2, results_con_deep, df_con_deep, sublayer="deep", y_limit=5.5,
                        show_xlabel=False, row_label="Deep\nCR;DTA-")
    plot_rate_map_panel(ax3, results_exp_deep, df_exp_deep, sublayer="deep", group="exp", y_limit=5.5,
                        show_xlabel=False, row_label="Deep\nCR;DTA+")
    plot_rate_map_panel(ax5, results_con_superficial, df_con_superficial, sublayer="superficial", y_limit=4.5,
                        show_xlabel=False, row_label="Sup.\nCR;DTA-")
    plot_rate_map_panel(ax6, results_exp_superficial, df_exp_superficial, sublayer="superficial", group="exp", y_limit=4.5,
                        show_xlabel=True, row_label="Sup.\nCR;DTA+")


    # ==========================================

    # Row 3: Deep Sub-population Stats
    # ==========================================
    ax4_1 = fig.add_subplot(gs[3, 0])
    ax4_2 = fig.add_subplot(gs[3, 1])
    ax4_3 = fig.add_subplot(gs[3, 2])
    ax4_4 = fig.add_subplot(gs[3, 3])
    ax4_5 = fig.add_subplot(gs[3, 4])
    ax4_6 = fig.add_subplot(gs[3, 5])
    ax4_7 = fig.add_subplot(gs[3, 6:8])
    # deep-layer panels -- one SuperPlot per metric
    axis_deep = [ax4_1, ax4_2, ax4_3, ax4_4, ax4_5, ax4_6]

    auto_legend_text.append("### Figure X Legend Statistics ###\n")
    auto_legend_text.append("Deep Sub-population:")

    # shared y-range per metric so deep & superficial are on the same scale (and start at 0)
    # a couple of metrics get a manual cap so the bulk of the distribution is readable
    YCAPS = {'Averate_rate': 5, 'Selectivity': 50}   # firing rate -> 0-5, selectivity -> 0-50
    metric_ylim = {}
    for _v in variables:
        _vals = pd.to_numeric(combined_df[combined_df['depth'].isin(['deep', 'superficial'])][_v], errors='coerce').dropna()
        if _v in YCAPS:
            metric_ylim[_v] = (0, YCAPS[_v])
        else:
            metric_ylim[_v] = (0, _vals.max() * 1.12) if len(_vals) else None

    for i, (var, title) in enumerate(zip(variables, titles)):
        # Add .dropna() to ensure accurate 'n' counts
        control_deep = combined_df[(combined_df['group_ani'] == 'control') & (combined_df['sub_population'] == 'deep')][var].dropna()
        exp_deep = combined_df[(combined_df['group_ani'] == 'exp') & (combined_df['sub_population'] == 'deep')][var].dropna()

        test_name_deep, stat_deep, p_valued = choose_stat_test(control_deep, exp_deep, title, "Control_deep", "Exp_deep")

        # 1. Format the text for Neuron
        n_ctrl = len(control_deep)
        n_exp = len(exp_deep)
        p_str = f"p = {p_valued:.4g}" if p_valued >= 0.0001 else "p < 0.0001"

        legend_line = (f"For {title}: {test_name_deep}, statistic = {stat_deep:.3f}, {p_str} "
                       f"(CR;DTA- n = {n_ctrl} cells, CR;DTA+ n = {n_exp} cells).")
        auto_legend_text.append(legend_line)

        subset_df = combined_df[combined_df['depth'] == 'deep'].dropna(subset=[var])
        plot_elegant_comparison(axis_deep[i], subset_df, 'group_ani', var, p_valued, title, ylim=metric_ylim.get(var))

    # -- Stacked Bar (Deep) --
    ax = ax4_7

    contingency_deep = [
        [control_place_deep, control_non_place_deep],
        [exp_place_deep, exp_non_place_deep]
    ]
    chi2_stat_deep, p_value_deep, dof_deep, expected_deep = chi2_contingency(contingency_deep)
    print(f"Deep Proportion Chi-Square: stat={chi2_stat_deep:.3f}, p={p_value_deep:.4f}")

    # 2. Add to Auto-Legend
    p_str_bar = f"p = {p_value_deep:.4g}" if p_value_deep >= 0.0001 else "p < 0.0001"
    bar_legend = (f"Proportion of Place vs Non-place cells (Deep): Pearson's Chi-square test, \\chi^2 = {chi2_stat_deep:.3f}, {p_str_bar} "
                  f"(CR;DTA- n = {len(control_df_deep)} cells, CR;DTA+ n = {len(exp_df_deep)} cells).")
    auto_legend_text.append(bar_legend)

    groups = ['CR;DTA-', 'CR;DTA+']
    counts = [[round(control_place_deep/len(control_df_deep),2)*100, round(control_non_place_deep/len(control_df_deep),2)*100], 
              [round(exp_place_deep/len(exp_df_deep),2)*100, round(exp_non_place_deep/len(exp_df_deep),2)*100]]
    percentages = counts 
    colors = ['#0000FF', '#B3B3FF'] # control: dark + light blue
    colors1 = ['#FF0000', '#FFB3B3'] # ablated: dark + light red

    bar_width = 0.4
    x_pos = np.arange(len(groups)) * 0.6 

    bars = []
    for i in range(len(counts[0])):
        bar = ax.bar(x_pos, [counts[j][i] for j in range(len(counts))], 
                     bottom=[sum(counts[j][:i]) for j in range(len(counts))], 
                     color=[colors[i] if j == 0 else colors1[i] for j in range(len(counts))], 
                     width=bar_width, edgecolor='white', linewidth=0.8) 
        bars.append(bar)

    for i, bar_group in enumerate(bars):
        cell_type = "Place cell" if i == 0 else "Non\nplace cell"
        for j, bar in enumerate(bar_group):
            ax.text(bar.get_x() + bar.get_width()/2, sum(counts[j][:i]) + bar.get_height()/2, 
                    f'{percentages[j][i]:.0f}%\n({cell_type})', 
                    ha='center', va='center', color='white' if i==0 else 'black', fontsize=5.5)

    ax.set_ylabel('% Neurons', **TEXT_KWARGS)
    # (tick-label fix)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(groups, rotation=-45, ha='left', rotation_mode='anchor', **TEXT_KWARGS)


    add_bracket_to_bar(ax, x_pos, 100, p_value_deep) 


    # ==========================================

    # Row 6: Superficial Sub-population Stats
    # ==========================================
    ax7_1 = fig.add_subplot(gs[6, 0])
    ax7_2 = fig.add_subplot(gs[6, 1])
    ax7_3 = fig.add_subplot(gs[6, 2])
    ax7_4 = fig.add_subplot(gs[6, 3])
    ax7_5 = fig.add_subplot(gs[6, 4])
    ax7_6 = fig.add_subplot(gs[6, 5])
    ax7_7 = fig.add_subplot(gs[6, 6:8])
    # superficial-layer panels
    axis_sup = [ax7_1, ax7_2, ax7_3, ax7_4, ax7_5, ax7_6]

    auto_legend_text.append("\nSuperficial Sub-population:")

    for i, (var, title) in enumerate(zip(variables, titles)):
        control_superficial = combined_df[(combined_df['group_ani'] == 'control') & (combined_df['sub_population'] == 'superficial')][var].dropna()
        exp_superficial = combined_df[(combined_df['group_ani'] == 'exp') & (combined_df['sub_population'] == 'superficial')][var].dropna()

        test_name_sup, stat_sup, p_values = choose_stat_test(control_superficial, exp_superficial, title, "Control_superficial", "Exp_superficial")

        # 1. Format the text for Neuron
        n_ctrl = len(control_superficial)
        n_exp = len(exp_superficial)
        p_str = f"p = {p_values:.4g}" if p_values >= 0.0001 else "p < 0.0001"

        legend_line = (f"For {title}: {test_name_sup}, statistic = {stat_sup:.3f}, {p_str} "
                       f"(CR;DTA- n = {n_ctrl} cells, CR;DTA+ n = {n_exp} cells).")
        auto_legend_text.append(legend_line)

        subset_df = combined_df[combined_df['depth'] == 'superficial'].dropna(subset=[var])
        plot_elegant_comparison(axis_sup[i], subset_df, 'group_ani', var, p_values, title, ylim=metric_ylim.get(var))

    # -- Stacked Bar (Superficial) --
    ax = ax7_7
    counts = [[round(control_place_superficial/len(control_df_superficial),2)*100, round(control_non_place_superficial/len(control_df_superficial),2)*100], 
              [round(exp_place_superficial/len(exp_df_superficial),2)*100, round(exp_non_place_superficial/len(exp_df_superficial),2)*100]]
    percentages = counts

    # 1. Run the Chi-Square Test
    contingency_sup = [
        [control_place_superficial, control_non_place_superficial],
        [exp_place_superficial, exp_non_place_superficial]
    ]
    chi2_stat_sup, p_value_superficial, dof_sup, expected_sup = chi2_contingency(contingency_sup)
    print(f"Superficial Proportion Chi-Square: stat={chi2_stat_sup:.3f}, p={p_value_superficial:.4f}")

    # 2. Add to Auto-Legend
    p_str_bar_sup = f"p = {p_value_superficial:.4g}" if p_value_superficial >= 0.0001 else "p < 0.0001"
    bar_legend_sup = (f"Proportion of Place vs Non-place cells (Superficial): Pearson's Chi-square test, \\chi^2 = {chi2_stat_sup:.3f}, {p_str_bar_sup} "
                      f"(CR;DTA- n = {len(control_df_superficial)} cells, CR;DTA+ n = {len(exp_df_superficial)} cells).")
    auto_legend_text.append(bar_legend_sup)

    bars = []
    for i in range(len(counts[0])):
        bar = ax.bar(x_pos, [counts[j][i] for j in range(len(counts))], 
                     bottom=[sum(counts[j][:i]) for j in range(len(counts))], 
                     color=[colors[i] if j == 0 else colors1[i] for j in range(len(counts))], 
                     width=bar_width, edgecolor='white', linewidth=0.8)
        bars.append(bar)

    for i, bar_group in enumerate(bars):
        cell_type = "Place cell" if i == 0 else "Non\nplace cell"
        for j, bar in enumerate(bar_group):
            ax.text(bar.get_x() + bar.get_width()/2, sum(counts[j][:i]) + bar.get_height()/2, 
                    f'{percentages[j][i]:.0f}%\n({cell_type})', 
                    ha='center', va='center', color='white' if i==0 else 'black', fontsize=5.5)

    ax.set_ylabel('% Neurons', **TEXT_KWARGS)
    # (tick-label fix)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(groups, rotation=-45, ha='left',  **TEXT_KWARGS)

    add_bracket_to_bar(ax, x_pos, 100, p_value_superficial)

    # ==========================================
    # final layout + save
    # ==========================================

    fig.subplots_adjust(top=0.96, bottom=0.06, left=0.08, right=0.96, hspace=0.6, wspace=0.8)

    # --- explicit vertical rhythm (overrides the uniform hspace above) ---------
    # The seven row-groups are re-stacked from the top with a deliberate hierarchy:
    # the two rate-map bands of a layer sit tight as a pair, a medium gap separates
    # a band pair from its violin row, and a larger gap separates the deep block
    # from the superficial block. Only y-positions change; x and height are kept.
    _groups = [
        [ax1_1, ax1_2, ax1_3, ax1_4],                                  # row 0: probe / signals / bars
        [ax2],                                                         # deep  CR;DTA-  rate maps
        [ax3],                                                         # deep  CR;DTA+  rate maps
        [ax4_1, ax4_2, ax4_3, ax4_4, ax4_5, ax4_6, ax4_7],            # deep  violins
        [ax5],                                                         # sup.  CR;DTA-  rate maps
        [ax6],                                                         # sup.  CR;DTA+  rate maps
        [ax7_1, ax7_2, ax7_3, ax7_4, ax7_5, ax7_6, ax7_7],            # sup.  violins
    ]
    # gap ABOVE each group after the first (figure fraction), top -> bottom:
    #   row0->band | pair | band->violin | block sep | pair | band->violin
    _gaps = [0.052, 0.010, 0.046, 0.058, 0.010, 0.082]
    _top = 0.96
    _y_top = _top
    for _gi, _grp in enumerate(_groups):
        if _gi > 0:
            _y_top -= _gaps[_gi - 1]
        _h = _grp[0].get_position().height        # height from the gridspec row
        _y0 = _y_top - _h
        for _ax in _grp:
            _p = _ax.get_position()
            _ax.set_position([_p.x0, _y0, _p.width, _h])
        _y_top = _y0

    # the depth barplot panel spans two columns, which spreads the two genotype
    # clusters far apart; shrink it to ~55% width (centred in its slot) so the bars
    # sit close together
    _pb = ax1_4.get_position()
    ax1_4.set_position([_pb.x0 + _pb.width * 0.24, _pb.y0, _pb.width * 0.55, _pb.height])# save as PDF so it stays editable in Illustrator
    # export as PDF (vector, editable in Illustrator)

    # ==========================================
    # PANEL LETTERS (A-V, as in the figure legend)
    # letters in one row share one baseline just above the row's highest element (titles included); first-column letters share one left edge;
    # every letter sits just outside its panel's tick/axis labels
    # ==========================================
    # axes backgrounds off, so no panel can hide a neighbour's tick labels (matters for the PNG)
    for _ax in fig.axes:
        _ax.patch.set_visible(False)
    fig.canvas.draw()
    _r = fig.canvas.get_renderer()
    _inv = fig.transFigure.inverted()
    def _tb(a):
        return _inv.transform_bbox(a.get_tightbbox(_r))

    _rows = [
        [(ax1_1, 'A'), (ax1_2, 'B'), (ax1_3, 'C'), (ax1_4, 'D')],
        [(ax2, 'E')],
        [(ax3, 'F')],
        list(zip([ax4_1, ax4_2, ax4_3, ax4_4, ax4_5, ax4_6, ax4_7], 'GHIJKLM')),
        [(ax5, 'N')],
        [(ax6, 'O')],
        list(zip([ax7_1, ax7_2, ax7_3, ax7_4, ax7_5, ax7_6, ax7_7], 'PQRSTUV')),
    ]
    _PAD_X, _PAD_Y = 0.006, 0.003
    _x_first = min(_tb(r[0][0]).x0 for r in _rows) - _PAD_X        # shared left edge
    for _row in _rows:
        _y = max(_tb(a).y1 for a, _ in _row) + _PAD_Y              # shared top line
        for _k, (_a, _lab) in enumerate(_row):
            _x = _x_first if _k == 0 else _tb(_a).x0 - _PAD_X
            fig.text(_x, _y, _lab, fontsize=9, fontweight='bold', ha='left', va='bottom',
                     family='Arial')

    plt.savefig(paths.output('deep_superficial_comparison.pdf'), 
                transparent=True, dpi=1200,
                bbox_inches='tight')
    # PNG straight from matplotlib on a white background (no PDF->image conversion, no transparency)
    plt.savefig(paths.output('deep_superficial_comparison.png'),
                dpi=600, facecolor='white', bbox_inches='tight')

    plt.show()

    # %% [13]
    auto_legend_text

    # ## Mixed-effects re-analysis
    #
    # Cells from the same mouse aren't independent, so a plain t-test / Mann-Whitney over
    # hundreds of cells over-counts the real n (the animal). So we redo the comparisons with
    # a mixed model: genotype fixed, animal as a random intercept (`value ~ genotype + (1 | animal)`),
    # which keeps the effective n at the animal level.
    #
    # - continuous metrics -> linear mixed model (right-skewed ones log-transformed first)
    # - place-cell proportion -> cluster-robust logistic regression (GEE), clustered by animal
    #

    # %% [15]
    # ============================================================
    # Mixed-effects / cluster-robust re-analysis
    # Fixed effect: genotype (group_ani);  Random effect: animal (random intercept)
    # uses combined_df from above (group_ani, sub_population, animal_id, metrics)
    # ============================================================
    import statsmodels.formula.api as smf
    import statsmodels.api as sm
    import numpy as np
    import pandas as pd
    import warnings
    warnings.filterwarnings('ignore')

    mdf = combined_df.copy()
    mdf['animal_id'] = mdf['animal_id'].astype(str)
    mdf['group_ani'] = pd.Categorical(mdf['group_ani'], categories=['control', 'exp'])

    # place-cell definition (same as the bars above)
    mdf['matlab_maxfsize'] = pd.to_numeric(mdf['matlab_maxfsize'], errors='coerce')
    mdf['Information_content_rate'] = pd.to_numeric(mdf['Information_content_rate'], errors='coerce')
    mdf['is_place'] = ((mdf['h_0_place_cell'] == 1) &
                       (mdf['Information_content_rate'] >= 1.68) &
                       (mdf['matlab_maxfsize'] >= 20)).astype(int)

    variables = ['Information_content_rate', 'Sparsity', 'Field_size',
                 'Averate_rate', 'Selectivity', 'stability_ma']
    titles = ['Information content rate', 'Sparsity', 'Max Field Size',
              'Firing Rate', 'Selectivity', 'Stability']
    # log right-skewed metrics before the LMM (residuals ~normal); stability/sparsity left as-is
    log_vars = {'Information_content_rate', 'Field_size', 'Averate_rate', 'Selectivity'}


    def lmm_test(data, var, log=False):
        """LMM value ~ genotype + (1|animal); returns (beta_exp, p, n_cells, n_animals, note)."""
        d = data.copy()
        d['y'] = pd.to_numeric(d[var], errors='coerce')
        d = d.dropna(subset=['y'])
        note = ''
        if log:
            d = d[d['y'] > 0]
            d['y'] = np.log(d['y'])
            note = 'log'
        m = smf.mixedlm("y ~ group_ani", d, groups=d['animal_id']).fit(reml=True)
        key = 'group_ani[T.exp]'
        return m.params[key], m.pvalues[key], len(d), d['animal_id'].nunique(), note


    def gee_logit(data):
        """Cluster-robust logistic (GEE, cluster=animal); returns (beta, p, OR, n_cells, n_animals)."""
        d = data.dropna(subset=['is_place']).copy()
        g = smf.gee("is_place ~ group_ani", "animal_id", d,
                    family=sm.families.Binomial(),
                    cov_struct=sm.cov_struct.Exchangeable()).fit()
        key = 'group_ani[T.exp]'
        return g.params[key], g.pvalues[key], np.exp(g.params[key]), len(d), d['animal_id'].nunique()


    rows = []
    for sp in ['deep', 'superficial']:
        sub_all = mdf[mdf['sub_population'] == sp]
        for var, title in zip(variables, titles):
            beta, p, nc, na, note = lmm_test(sub_all, var, log=(var in log_vars))
            rows.append(dict(sub_population=sp, metric=title,
                             model='LMM' + (' (log)' if note else ''),
                             beta_exp=round(beta, 3), p=round(p, 4),
                             n_cells=nc, n_animals=na))
        beta, p, OR, nc, na = gee_logit(sub_all)
        rows.append(dict(sub_population=sp, metric='Place-cell proportion',
                         model='GEE-logit', beta_exp=round(beta, 3), p=round(p, 4),
                         n_cells=nc, n_animals=na, OR=round(OR, 3)))

    res_mixed = pd.DataFrame(rows)
    pd.set_option('display.width', 160)
    print(res_mixed.to_string(index=False))

    # auto-build the summary sentences
    print("\n--- Summary sentences ---")
    for r in rows:
        star = '***' if r['p'] < 0.001 else '**' if r['p'] < 0.01 else '*' if r['p'] < 0.05 else 'n.s.'
        extra = f", OR = {r['OR']}" if 'OR' in r and pd.notna(r.get('OR')) else ''
        print(f"[{r['sub_population']}] {r['metric']}: {r['model']}, "
              f"β(CR;DTA+) = {r['beta_exp']}{extra}, p = {r['p']} {star} "
              f"(n = {r['n_cells']} cells from {r['n_animals']} mice).")


if __name__ == "__main__":
    main()
