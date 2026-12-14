"""Cell types (waveform and autocorrelogram) and the speed score of each unit.

Parts of this module, in this order:

    cell-type functions                   functions
    functional_cell_types                 step functional_cell_types
    speed_scores                          step speed_scores

A step is run with ``python -m cr_ca1_analysis.cell_types <step>``; without a step the steps are listed.
Importing the module runs nothing.
"""
from cr_ca1_analysis import paths


# ================================================================================================
# cell-type functions
# ================================================================================================
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit


def calculate_burst_index(spike_times, bin_size=0.001, max_lag=0.1):
    """
    Calculate the burst index from spike times (in seconds) using the auto-correlogram.

    Parameters:
    spike_times : array-like
        List or array of spike times in seconds.
    bin_size : float, optional
        Bin size for the auto-correlogram in seconds (default: 0.001 s = 1 ms).
    max_lag : float, optional
        Maximum lag for the auto-correlogram in seconds (default: 0.05 s = 50 ms).

    Returns:
    float
        Burst index ranging from -1 to 1. Returns np.nan if insufficient data.
    """
    # Input validation
    spike_times = np.array(spike_times, dtype=float)
    if len(spike_times) < 2:
        raise ValueError("At least two spike times are required.")
    if max_lag <= 0 or bin_size <= 0:
        raise ValueError("max_lag and bin_size must be positive.")

    # Sort spike times for efficiency
    spike_times = np.sort(spike_times)

    # Compute pairwise differences efficiently
    diffs = []
    for i, t in enumerate(spike_times):
        future_spikes = spike_times[i+1:]
        valid_diffs = future_spikes - t
        valid_diffs = valid_diffs[valid_diffs <= max_lag]
        if len(valid_diffs) > 0:
            diffs.extend(valid_diffs)

    diffs = np.array(diffs)

    # Create bins
    bins = np.arange(-max_lag, max_lag + bin_size, bin_size)

    # Compute histogram
    hist, bin_edges = np.histogram(diffs, bins=bins)

    autocorr = hist / (np.sum(hist))


    # Calculate indices for baseline (40-50 ms = 0.04-0.05 s) and peak (0-10 ms = 0-0.01 s)
    baseline_idx = np.where((bins[:-1] >= 0.05) & (bins[:-1] < 0.1))[0]
    peak_idx = np.where((bins[:-1] >= 0) & (bins[:-1] <= 0.006))[0]

    # Check if indices are valid
    if len(baseline_idx) == 0 or len(peak_idx) == 0:
        return np.nan

    # Calculate baseline (mean value between 40 and 50 ms)
    baseline = np.mean(autocorr[baseline_idx])

    # Calculate peak (max value between 0 and 10 ms)
    peak = np.max(autocorr[peak_idx]) if len(peak_idx) > 0 else 0

    # Calculate burst amplitude
    burst_amplitude = peak - baseline

    # Normalize burst amplitude
    if burst_amplitude > 0:
        # Normalize to peak for positive amplitudes
        burst_index = burst_amplitude / peak if peak != 0 else 0
    else:
        # Normalize to baseline for negative amplitudes
        burst_index = burst_amplitude / baseline if baseline != 0 else 0

    return hist, autocorr, burst_index

def calculate_mean_firing_rate(spike_times):
    """
    Calculate mean firing rate (spikes per second) from a list of spike times in seconds.

    Parameters:
    - spike_times: List or array of spike times in seconds

    Returns:
    - firing_rate: Mean firing rate in Hz (spikes/second)
    """
    if len(spike_times) < 1:
        return 0.0
    total_spikes = len(spike_times)
    time_span = max(spike_times) - min(spike_times) if total_spikes > 1 else 1.0  # Avoid division by zero
    return total_spikes / time_span


def acg_narrow(spike_times):
    bin_size=0.0005
    max_lag=0.05
    spike_times = np.array(spike_times, dtype=float)
    if len(spike_times) < 2:
        raise ValueError("At least two spike times are required.")
    if max_lag <= 0 or bin_size <= 0:
        raise ValueError("max_lag and bin_size must be positive.")

    # Sort spike times for efficiency
    spike_times = np.sort(spike_times)

    # Compute pairwise differences efficiently
    diffs = []
    for i, t in enumerate(spike_times):
        future_spikes = spike_times[i+1:]
        valid_diffs = future_spikes - t
        valid_diffs = valid_diffs[valid_diffs <= max_lag]
        if len(valid_diffs) > 0:
            diffs.extend(valid_diffs)
            diffs.extend(-valid_diffs)  # Include negative differences for symmetry

    diffs = np.array(diffs)

    # Create bins
    bins = np.arange(-max_lag, max_lag + bin_size, bin_size)

    # Compute histogram
    hist, bin_edges = np.histogram(diffs, bins=bins) 

    return hist


def triple_exp(x, a, b, c, d, e, f, g, h):
    return np.maximum(c * (np.exp(-(x - f) / a) - d * np.exp(-(x - f) / b)) + h * np.exp(-(x - f) / g) + e, 0)

def fit_ACG(acg_narrow, plots=True):
    acg_narrow = acg_narrow.copy()
    acg_narrow[99:101, :] = 0  # set time-zero bin to zero (-0.5ms -> 0.5ms)
    offset = 100
    x = np.arange(0, 100) / 2  # [0, 0.5, 1, ..., 49.5] ms

    # Initial guess, lower bounds, upper bounds
    p0 = [20, 1, 30, 2, 0.5, 5, 1.5, 2]
    lb = [1, 0.1, 0, 0, -30, 0, 0.1, 0]
    ub = [500, 50, 500, 15, 50, 20, 5, 100]
    bounds = (lb, ub)

    n_cells = acg_narrow.shape[1]
    fit_params = np.full((8, n_cells), np.nan)
    rsquare = np.full(n_cells, np.nan)
    first_positive_x = np.full(n_cells, np.nan)  # New array for first x where y > 0
    plotf0 = np.zeros((100, n_cells))

    for j in range(n_cells):
        if not np.any(np.isnan(acg_narrow[:, j])):
            y = acg_narrow[(x * 2 + offset).astype(int), j]
            try:
                popt, pcov = curve_fit(triple_exp, x, y, p0=p0, bounds=bounds, maxfev=10000)
                fit_params[:, j] = popt
                y_fit = triple_exp(x, *popt)
                plotf0[:, j] = y_fit
                # R-square calculation
                ss_res = np.sum((y - y_fit) ** 2)
                ss_tot = np.sum((y - np.mean(y)) ** 2)
                rsquare[j] = 1 - (ss_res / ss_tot)

                # Find first x where y > 0 using high-resolution x_fit
                x_fit = np.arange(0, 100.1, 0.1) / 2  # [0, 0.05, 0.1, ..., 50] ms
                y_fit_hr = triple_exp(x_fit, *popt)
                positive_idx = np.where(y_fit_hr > 0)[0]
                if positive_idx.size > 0:
                    first_positive_x[j] = x_fit[positive_idx[0]]  # First x where y > 0


            except RuntimeError:
                print(f"Fit failed for cell {j}")

    fit_params_out = {
        'acg_tau_decay': fit_params[0, :],
        'acg_tau_rise': fit_params[1, :],
        'acg_c': fit_params[2, :],
        'acg_d': fit_params[3, :],
        'acg_asymptote': fit_params[4, :],
        'acg_refrac': fit_params[5, :],
        'acg_tau_burst': fit_params[6, :],
        'acg_h': fit_params[7, :],
        'acg_fit_rsquare': rsquare,
        'acg_first_positive_x': first_positive_x  # New output parameter
    }

    return fit_params_out


def classify_units(df_good):
    """Autocorrelogram measures and cell type of each unit of a table; returns a new table.

    The computation of ``run_functional_cell_types`` on the good units, without its files:

    - ``auto_corr`` and ``bursting_index`` (``calculate_burst_index``), ``mean_firing_rate``
      (``calculate_mean_firing_rate``), ``mean_inter_spike_interval`` and
      ``mode_inter_spike_interval`` (mean and mode of the inter-spike intervals);
    - ``tau_rise_python`` and ``acg_first_positive_x``: the triple-exponential fit (``fit_ACG``) of
      the autocorrelogram in 0.5 ms bins (``acg_narrow``);
    - ``buzaki_py_cell_type``: ``narrow_spike_interneurons`` where ``peak_to_valley`` <= 0.425 ms
      or ``mean_firing_rate`` >= 10 Hz; of the others, ``wide_spike_interneurons`` where
      ``tau_rise_python`` >= 6 ms and ``pyramidal`` where it is < 6 ms (``None`` where the fit
      failed);
    - ``buzaki_cell_type``: the same with ``matlab_acg_tau_rise_1`` > 6 ms for the wide-spike
      interneurons, where the table has that column;
    - ``assy``: asymmetry of the two maxima of ``waveform``, (b - a) / (a + b) with a the maximum of
      the first 29 samples and b that of the rest, where the table has that column.

    Needs the columns ``spike_times`` (seconds) and ``peak_to_valley`` (seconds).
    """
    from scipy.stats import mode

    df_good = df_good.copy()
    bursting_index=[]
    mean_firing_rate=[]
    auto_corr=[]
    fits_para = []
    mean_inter_spike_interval = []
    mode_inter_spike_interval = []
    for i in range(len(df_good)):
        spike_times=df_good["spike_times"][:].iloc[i][:]
        _, autocorr_temp, bursting_index_temp = calculate_burst_index(spike_times)
        hist_narrow = acg_narrow(spike_times)
        fits_para.append(hist_narrow)
        bursting_index.append(bursting_index_temp)
        auto_corr.append(autocorr_temp)
        mean_firing_rate.append(calculate_mean_firing_rate(spike_times)) 
        isis = np.diff(spike_times)
        mean_inter_spike_interval.append(np.mean(isis))
        mode_inter_spike_interval.append(mode(isis, keepdims=True)[0][0])
    df_good["auto_corr"] = pd.Series(auto_corr, index=df_good.index, dtype=object)
    df_good["bursting_index"] = bursting_index
    df_good["mean_firing_rate"] = mean_firing_rate
    df_good["mean_inter_spike_interval"] = mean_inter_spike_interval
    df_good["mode_inter_spike_interval"] = mode_inter_spike_interval
    df_good["fit_para"] = None

    narrow_acgs = np.array(fits_para).T
    para = fit_ACG(narrow_acgs, plots=False)
    df_good['tau_rise_python']=para['acg_tau_rise']
    df_good['acg_first_positive_x']=para['acg_first_positive_x']

    buzaki_py_cell_type = []
    buzaki_cell_type = []
    for i in range(len(df_good)):
        label = None
        if (df_good['peak_to_valley'].iloc[i] <= 0.000425)|(df_good['mean_firing_rate'].iloc[i] >= 10):
            label = "narrow_spike_interneurons"
        elif  (df_good['peak_to_valley'].iloc[i] > 0.000425) & ((df_good['tau_rise_python'].iloc[i])  >= 6):
            label = "wide_spike_interneurons"
        elif (df_good['peak_to_valley'].iloc[i] > 0.000425) & (df_good['mean_firing_rate'].iloc[i] < 10) & ((df_good['tau_rise_python'].iloc[i])  < 6):
            label = "pyramidal"
        buzaki_py_cell_type.append(label)
        if 'matlab_acg_tau_rise_1' in df_good.columns:
            label = None
            if (df_good['peak_to_valley'].iloc[i] <= 0.000425)|(df_good['mean_firing_rate'].iloc[i] >= 10):
                label = "narrow_spike_interneurons"
            elif  (df_good['peak_to_valley'].iloc[i] > 0.000425) & (df_good['matlab_acg_tau_rise_1'].iloc[i]> 6):
                label = "wide_spike_interneurons"
            elif (df_good['peak_to_valley'].iloc[i] > 0.000425) & (df_good['mean_firing_rate'].iloc[i] < 10):
                label = "pyramidal"
            buzaki_cell_type.append(label)
    df_good['buzaki_py_cell_type'] = pd.Series(buzaki_py_cell_type, index=df_good.index, dtype=object)
    if buzaki_cell_type:
        df_good['buzaki_cell_type'] = pd.Series(buzaki_cell_type, index=df_good.index, dtype=object)

    if 'waveform' in df_good.columns:
        assy=[]
        for wave in df_good['waveform']:
            a = np.max(wave[:29])
            b = np.max(wave[29:])
            temp = (b-a)/(a+b)
            assy.append(temp)
        df_good['assy'] = pd.Series(assy, index=df_good.index, dtype=object)
    return df_good


def speed_score(spike_times, frame_times, smoothed_speed, sigma_ms, dt=None, n_shuffles=0, shift_range=90):
    """Speed score of one unit: Pearson correlation of its firing rate with the running speed.

    The spikes are counted between the frames of the tracking, divided by the frame interval ``dt``
    (by default the mode of the intervals, rounded to 0.01 s) and smoothed with a Gaussian of
    ``sigma_ms``; the rate is correlated with ``smoothed_speed`` (``spatial.pos2speed``), frame by
    frame. For each of ``n_shuffles`` the rate is shifted circularly by a random number of frames
    within +-``shift_range`` s (``numpy.random.randint``) and correlated again.

    Returns the score, the firing rate per frame and the list of shuffled scores.
    """
    from scipy import stats
    from scipy.ndimage import gaussian_filter1d
    from scipy.stats import pearsonr

    if dt is None:
        dt = round(stats.mode(np.diff(frame_times), keepdims=True).mode[0],2)
    mode_val = dt

    # --- 1. Bin spike times into spike counts per frame interval ---
    spike_counts, _ = np.histogram(spike_times, bins=frame_times)

    # --- 3. Create Gaussian smoothing kernel ---
    sigma_samples = sigma_ms / 1000 / dt  # convert ms to samples

    # --- 4. Smooth the spike counts to get firing rate (spikes/s) ---
    firing_rate = gaussian_filter1d(spike_counts / dt, sigma=sigma_samples)

    speed = smoothed_speed[:len(firing_rate)]  # make sure dimensions match

    # --- Compute Pearson correlation ---
    valid = ~np.isnan(firing_rate) & ~np.isnan(speed)
    r, pval = pearsonr(firing_rate[valid], speed[valid])
    temp_shuffle = []

    for ii in range(n_shuffles):
        # Random circular shift
        max_shift_bins = int(shift_range / mode_val)
        shift = np.random.randint(-max_shift_bins, max_shift_bins + 1)
        firing_rate_shifted = np.roll(firing_rate, shift)
        r_shuffle, pval = pearsonr(firing_rate_shifted[valid], speed[valid])
        temp_shuffle.append(r_shuffle)
    return r, firing_rate, temp_shuffle



def save_rate_map_image(combined_array, spike_times, path, map_color='jet'):
    """Draw the rate map of one unit (100 x 100 bins, smoothing 0.1) without axes and save it.

    ``combined_array`` (time, x, y) and ``spike_times`` are the positions and the spikes above the
    speed threshold (``spatial.pos2speed`` and ``spatial.Speed_filtered_spikes``). The images are
    the thumbnails of Fig 4.
    """
    import matplotlib.pyplot as plt
    import cr_ca1_analysis.spatial as mapp

    maps = mapp.SpatialMap(box_size=[1.0, 1.0], bin_size=0.01, smoothing=0.1)
    rate_map = maps.rate_map(combined_array[:,1], combined_array[:,2], combined_array[:,0], spike_times)
    fig = plt.figure()
    ax = fig.add_subplot(111, xlim=[0, 1], ylim=[0, 1], aspect=1)
    ax.imshow(rate_map, interpolation='none', origin='upper',
            extent=(0, 1, 0, 1), vmin=0.01, cmap=fr'{map_color}')
    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.set_axis_off()
    fig.savefig(path, bbox_inches='tight', pad_inches=0, transparent=True)
    plt.close(fig)


# ================================================================================================
# functional_cell_types
# ================================================================================================
"""Functional properties per unit (spatial measures, autocorrelogram fits, speed scores) and the functional-properties table.

Needs the data to run; the data locations are read from `cr_ca1_analysis.paths`.
"""


def run_functional_cell_types():
    # %% [0]

    from neurochat.nc_data import NData
    from neurochat.nc_spike import NSpike
    from neurochat.nc_spatial import NSpatial
    import neurochat.nc_plot as nc_plot
    from neurochat.nc_lfp import NLfp
    from pynwb import NWBHDF5IO
    import math
    import pynapple as nap
    from scipy import signal
    import numpy as np
    from sklearn.preprocessing import normalize

    import sys
    import cr_ca1_analysis.spatial as mapp
    from cr_ca1_analysis.spatial import plot_ratemap, plot_path
    from cr_ca1_analysis.spatial import separate_fields_by_laplace, separate_fields_by_dilation, find_peaks, separate_fields_by_laplace_of_gaussian, calculate_field_centers, distance_to_edge_function, remove_fields_by_area, map_pass_to_unit_circle, which_field, compute_crossings
    from elephant.statistics import time_histogram, instantaneous_rate
    import cr_ca1_analysis.spatial as maps
    from cr_ca1_analysis.spatial import pos2speed, speed_filtered_spikes, load_speed_fromNWB, load_units_fromNWB, get_filed_num, unit_location_ch

    from scipy.ndimage import gaussian_filter
    import ast
    import pandas as pd
    pd.set_option('display.max_rows', None)
    np.set_printoptions(threshold=np.inf)

    # %% [1]

    # calculate_burst_index and calculate_mean_firing_rate are functions of this module

    # %% [2]
    from scipy.optimize import curve_fit
    import multiprocessing
    from functools import partial

    # acg_narrow, triple_exp and fit_ACG are functions of this module

    # %% [3]
    import os
    import pandas as pd
    import numpy as np
    from scipy.stats import shapiro, levene, kruskal
    import statsmodels.api as sm
    from statsmodels.formula.api import ols

    # Folder path
    folder_path = paths.data("file_with_table/ripple_ch/")

    # Function to get pickle files
    def get_pkl_files(folder_path):
        all_files = os.listdir(folder_path)
        pkl_files = [f for f in all_files if f.endswith("withDLC.pkl")]
        return pkl_files

    # Get the list of pickle files
    pkl_files = get_pkl_files(folder_path)

    # Initialize a list to store all DataFrames
    all_dfs = []

    # Process each pickle file
    for file in pkl_files:
        df = pd.read_pickle(fr"{folder_path}/{file}")
        df['buzaki_cell_type'] = None
        df_good = df
        for i in range(len(df_good)):
            if (df_good['peak_to_valley'].iloc[i] <= 0.000425)|(df_good['mean_firing_rate'].iloc[i] >= 10):
                df_good['buzaki_py_cell_type'].iloc[i] = "narrow_spike_interneurons"
            #elif  (df_good['peak_to_valley'].iloc[i] > 0.000425) & (((df_good['tau_rise_python'].iloc[i]) + (df_good['acg_first_positive_x'].iloc[i])) >= 6):
            elif  (df_good['peak_to_valley'].iloc[i] > 0.000425) & ((df_good['tau_rise_python'].iloc[i])  >= 6):
                df_good['buzaki_py_cell_type'].iloc[i] = "wide_spike_interneurons"
            #elif (df_good['peak_to_valley'].iloc[i] > 0.000425) & (df_good['mean_firing_rate'].iloc[i] < 10) & (((df_good['tau_rise_python'].iloc[i]) + (df_good['acg_first_positive_x'].iloc[i])) < 6):
            elif (df_good['peak_to_valley'].iloc[i] > 0.000425) & (df_good['mean_firing_rate'].iloc[i] < 10) & ((df_good['tau_rise_python'].iloc[i])  < 6):
                df_good['buzaki_py_cell_type'].iloc[i] = "pyramidal"

        all_dfs.append(df_good.reset_index(drop=True))

    combines = pd.concat(all_dfs, ignore_index=False)
    combines.to_pickle(paths.project('tables/functional_properties_with_python_measurements.pkl'))

    # %% [5]
    import pandas as pd
    from scipy.stats import mode
    df_loaded = pd.read_pickle(paths.project('tables/functional_properties_with_python_measurements.pkl'))
    df_good = df_loaded[df_loaded['unit_quality']=="good"]

    bursting_index=[]
    mean_firing_rate=[]
    auto_corr=[]
    df_good['buzaki_cell_type'] = None
    df_good["bursting_index"] = None
    df_good["auto_corr"] = None
    df_good["fit_para"] = None
    fits_para = []
    mode_inter_spike_interval = []
    for i in range(len(df_good)):
        spike_times=df_good["spike_times"][:].iloc[i][:]
        _, autocorr_temp, bursting_index_temp = calculate_burst_index(spike_times)
        #temp_fits = fit_ACG(hist_narrow, plots=True)\hist_narrow
        hist_narrow = acg_narrow(spike_times)
        fits_para.append(hist_narrow)
        bursting_index.append(bursting_index_temp)
        auto_corr.append(autocorr_temp)
        mean_firing_rate.append(calculate_mean_firing_rate(spike_times)) 
        isis = np.diff(spike_times)
        if (df_good['peak_to_valley'].iloc[i] <= 0.000425)|(df_good['mean_firing_rate'].iloc[i] >= 10):
            df_good['buzaki_cell_type'].iloc[i] = "narrow_spike_interneurons"
        elif  (df_good['peak_to_valley'].iloc[i] > 0.000425) & (df_good['matlab_acg_tau_rise_1'].iloc[i]> 6):
            df_good['buzaki_cell_type'].iloc[i] = "wide_spike_interneurons"
        elif (df_good['peak_to_valley'].iloc[i] > 0.000425) & (df_good['mean_firing_rate'].iloc[i] < 10):
            df_good['buzaki_cell_type'].iloc[i] = "pyramidal"
        # Compute autocorre
        mode_inter_spike_interval.append(mode(isis, keepdims=True)[0][0])
    np.save(paths.project("tables/narrow_acgs.npy"),fits_para)
    df_good["auto_corr"] =  auto_corr
    df_good["bursting_index"] = bursting_index
    df_good["mean_firing_rate"] = mean_firing_rate
    df_good["mode_inter_spike_interval"] = mode_inter_spike_interval
    df_good.to_pickle(paths.project('tables/functional_properties_with_python_measurements.pkl'))

    # %% [6]
    df_good = pd.read_pickle(paths.project('tables/functional_properties_with_python_measurements.pkl'))
    fits_para=[]
    for i in range(len(df_good)):
        spike_times=df_good["spike_times"][:].iloc[i][:]
        hist_narrow = acg_narrow(spike_times)
        fits_para.append(hist_narrow)

    narrow_acgs = np.array(fits_para).T
    para = fit_ACG(narrow_acgs, plots=False)
    df_good['tau_rise_python']=None
    df_good['tau_rise_python']=para['acg_tau_rise']
    df_good['acg_first_positive_x']=None
    df_good['acg_first_positive_x']=para['acg_first_positive_x']

    df_good['buzaki_py_cell_type']=None
    for i in range(len(df_good)):
        if (df_good['peak_to_valley'].iloc[i] <= 0.000425)|(df_good['mean_firing_rate'].iloc[i] >= 10):
            df_good['buzaki_py_cell_type'].iloc[i] = "narrow_spike_interneurons"
        #elif  (df_good['peak_to_valley'].iloc[i] > 0.000425) & (((df_good['tau_rise_python'].iloc[i]) + (df_good['acg_first_positive_x'].iloc[i])) >= 6):
        elif  (df_good['peak_to_valley'].iloc[i] > 0.000425) & ((df_good['tau_rise_python'].iloc[i])  >= 6):
            df_good['buzaki_py_cell_type'].iloc[i] = "wide_spike_interneurons"
        #elif (df_good['peak_to_valley'].iloc[i] > 0.000425) & (df_good['mean_firing_rate'].iloc[i] < 10) & (((df_good['tau_rise_python'].iloc[i]) + (df_good['acg_first_positive_x'].iloc[i])) < 6):
        elif (df_good['peak_to_valley'].iloc[i] > 0.000425) & (df_good['mean_firing_rate'].iloc[i] < 10) & ((df_good['tau_rise_python'].iloc[i])  < 6):
            df_good['buzaki_py_cell_type'].iloc[i] = "pyramidal"

    df_good.to_pickle(paths.project('tables/functional_properties_with_python_measurements.pkl'))

    # %% [7]
    narrow_acgs = np.array(fits_para).T
    para = fit_ACG(narrow_acgs, plots=False)
    df_good['tau_rise_python']=None
    df_good['tau_rise_python']=para['acg_tau_rise']
    df_good['acg_first_positive_x']=None
    df_good['acg_first_positive_x']=para['acg_first_positive_x']

    # %% [9]
    import numpy as np
    import pandas as pd

    df_loaded = pd.read_pickle(paths.project('tables/functional_properties_with_python_measurements.pkl'))
    for u_id in list(np.unique(df_loaded['session_id'])):
        animal = u_id.split("_")[0]
        day= u_id.split("_")[1]
        session = u_id.split("_")[2]
        temp = df_loaded[df_loaded['session_id']==u_id]

        if os.path.exists(paths.data(f"file_with_table/ripple_ch/{animal}_{day}_{session}_units_table_withDLC.pkl")):
            os.remove(paths.data(f"file_with_table/ripple_ch/{animal}_{day}_{session}_units_table_withDLC.pkl"))
        temp.to_pickle(paths.data(f"file_with_table/ripple_ch/{animal}_{day}_{session}_units_table_withDLC.pkl"))

    # %% [10]
    from sklearn.cluster import DBSCAN
    from sklearn.preprocessing import StandardScaler
    from sklearn.manifold import TSNE
    from sklearn.cluster import DBSCAN
    from mpl_toolkits.mplot3d import Axes3D
    import numpy as np
    import pandas as pd

    df_good = pd.read_pickle(paths.project('tables/functional_properties_with_python_measurements.pkl'))
    df_good ['buzaki_cell_type'] = None
    for i in range(len(df_good )):
        if (df_good['peak_to_valley'].iloc[i] <= 0.000425)|(df_good['mean_firing_rate'].iloc[i] >= 10):
            df_good['buzaki_cell_type'].iloc[i] = "narrow_spike_interneurons"
        elif  (df_good['peak_to_valley'].iloc[i] > 0.000425) & (df_good['matlab_acg_tau_rise_1'].iloc[i]> 6):
            df_good['buzaki_cell_type'].iloc[i] = "wide_spike_interneurons"
        elif (df_good['peak_to_valley'].iloc[i] > 0.000425) & (df_good['mean_firing_rate'].iloc[i] < 10):
            df_good['buzaki_cell_type'].iloc[i] = "pyramidal"

    # Select features
    ##the original
    features = ['mean_firing_rate', 'bursting_index',"mode_inter_spike_interval",'peak_to_valley','assy','peak_trough_ratio']
    ### for testing
    X = df_good[features].values

    # Step 1: Z-score the data
    scaler = StandardScaler()
    X_zscored = scaler.fit_transform(X)

    # NDNF-flp +/- and Pde1c +/-
    # NDNF-flp-/- and Pde1c -/-

    tsne = TSNE(n_components=3, perplexity=30, n_iter=2000, random_state=42)
    X_tsne = tsne.fit_transform(X_zscored)

    # %% [11]
    # Folder path
    folder_path = paths.data("file_with_table/ripple_ch/Functional_connections")

    # Function to get pickle files
    def get_pkl_files(folder_path):
        all_files = os.listdir(folder_path)
        pkl_files = [f for f in all_files if f.endswith("withDLC.pkl")]
        return pkl_files
    pkl_files = get_pkl_files(folder_path)
    df_loaded = pd.read_pickle(paths.project('tables/functional_properties_with_python_measurements.pkl'))
    df_loaded['connectivity']=None

    for file in pkl_files:
        df = pd.read_pickle(fr'{folder_path}/{file}')
        session_id = df['session_id'].iloc[0]
        df_loaded.loc[df_loaded['session_id']==session_id,'connectivity'] = list(df['connectivity'])

    df_good['connectivity'] = None
    df_good['connectivity'] = df_loaded['connectivity'].values

    # %% [12]
    # Step 3: Apply DBSCAN clustering


    dbscan = DBSCAN(eps=2.229, min_samples=20)
    clusters = dbscan.fit_predict(X_tsne)

    # Step 4: Identify the three largest clusters
    unique_labels = np.unique(clusters)
    cluster_sizes = np.bincount(clusters + 1)  # +1 to shift -1 (noise) to 0

    # Get sizes for non-noise clusters (exclude index 0, which is noise)
    non_noise_sizes = cluster_sizes[1:]  # Skip noise (-1, now at index 0)
    non_noise_labels = unique_labels[unique_labels != -1]  # Exclude noise label

    # Sort clusters by size and pick the top 3
    if len(non_noise_labels) >= 3:
        sorted_indices = np.argsort(non_noise_sizes)[::-1]  # Descending order
        largest_cluster_label = non_noise_labels[sorted_indices[0]]
        second_largest_cluster_label = non_noise_labels[sorted_indices[1]]
        third_largest_cluster_label = non_noise_labels[sorted_indices[2]]
    else:
        raise ValueError("Fewer than 3 clusters found. Adjust DBSCAN parameters.")

    # Step 5: Assign labels to the original DataFrame
    df_good['cell_type'] = 'noise'  # Default label for all points
    df_good.loc[clusters == largest_cluster_label, 'cell_type'] = 'pyramidal'  # Largest cluster
    df_good.loc[clusters == second_largest_cluster_label, 'cell_type'] = 'interneuron'  # Second largest
    df_good.loc[clusters == third_largest_cluster_label, 'cell_type'] = 'wid_spike_interneuron'  # Third largest
    print(f"Number of noise points: {np.sum(clusters == -1)}")

    # %% [13]
    import pandas as pd
    folder_path = paths.data("file_with_table/ripple_ch")
    # Initialize df_good (assuming it's a DataFrame)
    df_good = pd.read_pickle(paths.project('tables/functional_properties_with_python_measurements.pkl'))
    for uid in df_good['session_id']:
        # Read the pickle file
        temp = df_good[df_good['session_id']==uid]
        file_name = uid.split('_phy_k_manual.nwb')[0]
        if os.path.exists(rf"{folder_path}/{file_name}_units_table_withDLC.pkl"):
            os.remove(rf"{folder_path}/{file_name}_units_table_withDLC.pkl")
        temp.to_pickle(rf"{folder_path}/{file_name}_units_table_withDLC.pkl")

    # %% [14]
    error_log=[]
    folder_path=paths.data('file_with_table/ripple_ch')
    for file in pkl_files:
        # Read the pickle file
        try:
            df = pd.read_pickle(rf"{folder_path}/{file}")
        except Exception as e:
            error_log.append(file)
            continue
        uids = df['session_id'].iloc[0]

        temp = df_good[df_good['session_id']==uids]
        df['cell_type']=None
        df['cell_type'] = temp['cell_type'].tolist()
        if os.path.exists(rf"{folder_path}/{file}"):
            os.remove(rf"{folder_path}/{file}")
        df.to_pickle(rf"{folder_path}/{file}")

    # %% [15]
    all_units_df = pd.read_pickle(paths.project('tables/functional_properties_with_python_measurements.pkl'))
    assy=[]
    for wave in all_units_df['waveform']:
        a = np.max(wave[:29])
        b = np.max(wave[29:])
        temp = (b-a)/(a+b)
        assy.append(temp)
    all_units_df['assy']=None
    all_units_df['assy']=assy
    all_units_df['cell_type']=None
    all_units_df['buzaki_cell_type']=None

    all_units_df.loc[:,"assy"] = assy
    all_units_df.to_pickle(paths.project('tables/functional_properties_with_python_measurements.pkl'))

    # %% [16]
    from mpl_toolkits.mplot3d import Axes3D

    # %% [22]
    df_loaded=df_good
    df_good = df_loaded[df_loaded['unit_quality'] == "good"]
    df_py = df_good[df_good['buzaki_py_cell_type']=='pyramidal']
    df = df_py
    control_ids = ['65165', '65091', '63383', '66539', '65622']
    exp_ids = ['65588', '63385', '66538', '66537', '66922']
    session = ["A", "B", "C", "Total"]

    for session in session:
        # Filter for sessions
        if session == "Total":
            df_a = df
        else:
            df_a = df[df['session'] == session]

        # Separate into control and experimental groups
        control_df = df_a[df_a['animal_id'].isin(control_ids)]
        exp_df = df_a[df_a['animal_id'].isin(exp_ids)]


    # %% [23]
    import pandas as pd
    import matplotlib.pyplot as plt

    # ... (Your existing code for loading data, filtering, and setting up variables remains unchanged)
    # Assuming df, control_ids, exp_ids, and session are defined as in your original code

    df_good = pd.read_pickle(paths.project('tables/functional_properties_with_python_measurements.pkl'))
    df_py = df_good[df_good['buzaki_py_cell_type']=='pyramidal']
    df = df_py
    control_ids = ['65165', '65091', '63383', '66539', '65622']
    exp_ids = ['65588', '63385', '66538', '66537', '66922']
    sessions = ["A"]


    for session in sessions:
        # Filter for sessions
        if session == "Total":
            df_a = df
        else:
            df_a = df[df['session'] == session]

        # Separate into control and experimental groups
        control_df = df_a[df_a['animal_id'].isin(control_ids)]
        exp_df = df_a[df_a['animal_id'].isin(exp_ids)]


    # %% [24]
    import pynapple as nap
    import numpy as np
    from cr_ca1_analysis.spatial import plot_ratemap_ax, plot_path
    from cr_ca1_analysis.spatial import pos2speed, speed_filtered_spikes, load_speed_fromNWB, load_units_fromNWB, get_filed_num, Speed_filtered_spikes

    base_nwb_folder = paths.data("nwb/test4neo")
    df=control_df.reset_index(drop=True)

    sublayer = "superficial"
    if sublayer:
        df = control_df[control_df['sub_population']==sublayer].reset_index(drop=True)
    map_color = "jet"

    for temp_name in np.unique(df['session_id']):
        print(temp_name)
        npdata = nap.load_file(fr"{base_nwb_folder }/{temp_name}")
        pos_cord = load_speed_fromNWB(npdata['XY_mid_brain'])

        raw_pos,combined_array, mask,speeds,smoothed_speed,filtered_speed = pos2speed(pos_cord[:,0], # times
                                pos_cord[:,1], # x
                                pos_cord[:,2], # y
                                filter_speed=True, 
                                min_speed = 0.05)


        temp_table = df[df['session_id']==temp_name]
        for i in range(len(temp_table)):

            spike_times = Speed_filtered_spikes(temp_table['spike_times'].iloc[i],
                                pos_cord[:,0],mask)

            id=temp_table.index[i]
            if sublayer:
                save_rate_map_image(combined_array, spike_times, paths.output(f"Results/rate map histogram/control/{sublayer}/{map_color}/{id}.png"), map_color)
            else:
                save_rate_map_image(combined_array, spike_times, paths.output(f"Results/rate map histogram/control/{map_color}/{id}.png"), map_color)

    import matplotlib.pyplot as plt

    # %% [26]
    import pynapple as nap
    import numpy as np
    from cr_ca1_analysis.spatial import plot_ratemap_ax, plot_path
    from cr_ca1_analysis.spatial import pos2speed, speed_filtered_spikes, load_speed_fromNWB, load_units_fromNWB, get_filed_num, Speed_filtered_spikes
    map_color='jet'
    base_nwb_folder = paths.data("nwb/test4neo")
    df = exp_df.reset_index(drop=True)

    sublayer = "deep"
    if sublayer:
        df = exp_df[exp_df['sub_population']==sublayer].reset_index(drop=True)


    for temp_name in np.unique(df['session_id']):
        print(temp_name)
        npdata = nap.load_file(fr"{base_nwb_folder }/{temp_name}")
        pos_cord = load_speed_fromNWB(npdata['XY_mid_brain'])

        raw_pos,combined_array, mask,speeds,smoothed_speed,filtered_speed = pos2speed(pos_cord[:,0], # times
                                pos_cord[:,1], # x
                                pos_cord[:,2], # y
                                filter_speed=True, 
                                min_speed = 0.05)


        temp_table = df[df['session_id']==temp_name]
        for i in range(len(temp_table)):

            spike_times = Speed_filtered_spikes(temp_table['spike_times'].iloc[i],
                                pos_cord[:,0],mask)

            id=temp_table.index[i]
            if sublayer:
                save_rate_map_image(combined_array, spike_times, paths.output(f"Results/rate map histogram/exp/{sublayer}/{map_color}/{id}.png"), map_color)
            else:
                save_rate_map_image(combined_array, spike_times, paths.output(f"Results/rate map histogram/exp/{map_color}/{id}.png"), map_color)


# ================================================================================================
# speed_scores
# ================================================================================================
"""Speed score per unit: speed and firing-rate traces, speed scores and their shuffles, added to the functional-properties table; also draws the speed-cell panels of an earlier figure.

Needs the data to run; the data locations are read from `cr_ca1_analysis.paths`.
"""


def run_speed_scores():
    # %% [0]
    import os 

    from neurochat.nc_data import NData
    from neurochat.nc_spike import NSpike
    from neurochat.nc_spatial import NSpatial
    import neurochat.nc_plot as nc_plot
    from neurochat.nc_lfp import NLfp
    from pynwb import NWBHDF5IO
    import math
    import pynapple as nap
    from scipy import signal
    from sklearn.preprocessing import normalize

    import sys
    import cr_ca1_analysis.spatial as mapp
    from cr_ca1_analysis.spatial import plot_ratemap_ax, plot_path
    from cr_ca1_analysis.spatial import separate_fields_by_laplace, separate_fields_by_dilation, find_peaks, separate_fields_by_laplace_of_gaussian, calculate_field_centers, distance_to_edge_function, remove_fields_by_area, map_pass_to_unit_circle, which_field, compute_crossings
    from elephant.statistics import time_histogram, instantaneous_rate
    import cr_ca1_analysis.spatial as maps
    from cr_ca1_analysis.spatial import pos2speed, speed_filtered_spikes, load_speed_fromNWB, load_units_fromNWB, get_filed_num, unit_location_ch, calculate_spatial_coherence, calculate_spatial_stability, coherence, find_run_indices
    from scipy.ndimage import gaussian_filter
    import ast
    from scipy import stats
    import numpy as np
    from scipy.ndimage import gaussian_filter1d
    from scipy.stats import pearsonr

    # %% [1]
    ## Speed score collections
    import pandas as pd
    import os
    ## add new measurements to pkl
    df_loaded_cell_type = pd.read_pickle(paths.project('tables/functional_properties_with_python_measurements_with_stability.pkl'))
    u_files = np.unique(df_loaded_cell_type['session_id'])
    base_folder = paths.data("nwb/test4neo/NWBs")

    speed_scores = []
    FR = []
    shuffle_speed_scores = []
    speed_collect = []
    speed_t = []

    for file in u_files:
        temp_nwb =  nap.load_file(fr'{base_folder}/{file}')
        pkl = df_loaded_cell_type[df_loaded_cell_type['session_id']==file].copy().reset_index(drop=True)
        units_data = temp_nwb['units']
        units = units_data[units_data['unit_name'].isin(pkl['unit_name'])]
        pos_cord = load_speed_fromNWB(temp_nwb['XY_mid_brain'])
        t=pos_cord[:,0]
        ## filter speed
        raw_pos,combined_array, mask,speeds,smoothed_speed,filtered_speed = pos2speed(pos_cord[:,0], # times
                                    pos_cord[:,1], # x
                                    pos_cord[:,2], # y
                                    filter_speed=True, 
                                    min_speed = 0.05)
        dt = np.diff(t)
        # Use scipy.stats.mode (scipy < 1.9)
        mode_val = round(stats.mode(dt, keepdims=True).mode[0],2)

        for i in units.index:
            speed_t.append(t)

            spike_times = units[i].index.values
            r, firing_rate, temp_shuffle = speed_score(spike_times, t, smoothed_speed, sigma_ms=100, dt=mode_val, n_shuffles=100)
            speed_scores.append(r)
            speed_collect.append(smoothed_speed)
            FR.append(firing_rate)
            shuffle_speed_scores.append(temp_shuffle)

    df_loaded_cell_type['speed_scores']=None
    df_loaded_cell_type['speed_collect']=None
    df_loaded_cell_type['speed_fr']=None
    df_loaded_cell_type['shuffle_speed_scores']=None
    df_loaded_cell_type['speed']=None
    df_loaded_cell_type['speed_t'] = None

    df_loaded_cell_type['speed_t'] = speed_t
    df_loaded_cell_type['speed_scores']=speed_scores
    df_loaded_cell_type['speed_collect']=speed_collect
    df_loaded_cell_type['speed_fr']=FR
    df_loaded_cell_type['shuffle_speed_scores']=shuffle_speed_scores
    df_loaded_cell_type.to_pickle(paths.project('tables/functional_properties_with_python_measurements.pkl'))

    # %% [3]
    import numpy as np
    from scipy.ndimage import gaussian_filter1d
    from scipy.stats import pearsonr

    scores=[]
    df_loaded = pd.read_pickle(paths.project('tables/functional_properties_with_python_measurements.pkl'))
    units=df_loaded.reset_index(drop=True)
    fr = []
    for i in units.index:

        r, firing_rate, _ = speed_score(units['spike_times'].loc[i], units['speed_t'].loc[i], units['speed_collect'].loc[i], sigma_ms=250)
        print(r)
        scores.append(r)
        fr.append(firing_rate)
    units['speed_score']=None
    units['speed_score']=scores

    units['speed_fr']=None
    units['speed_fr']=fr

    units.to_pickle(paths.project('tables/functional_properties_with_python_measurements.pkl'))

    # %% [5]
    from numpy import quantile  # For quantile calculation


    units = pd.read_pickle(paths.project('tables/functional_properties_with_python_measurements.pkl'))

    # %% [6]
    units.to_pickle(paths.project('tables/functional_properties_with_python_measurements.pkl'))


STEPS = ("functional_cell_types", "speed_scores")


if __name__ == "__main__":
    from cr_ca1_analysis import command_line

    raise SystemExit(command_line("cell_types"))
