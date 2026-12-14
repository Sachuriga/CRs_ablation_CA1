"""LFP of CA1: power, gamma events and theta-gamma coupling per recording, the gamma bands of session A, and the theta-cycle averages.

Parts of this module, in this order:

    lfp functions                         functions
    lfp                                   step lfp
    gamma_bands_session_a                 step gamma_bands_session_a
    gamma_table_session_a                 step gamma_table_session_a
    theta_cycle_grand_average             step theta_cycle_grand_average
    sr_gamma_on_py_theta                  step sr_gamma_on_py_theta

A step is run with ``python -m cr_ca1_analysis.lfp <step>``; without a step the steps are listed.
Importing the module runs nothing.
"""
from cr_ca1_analysis import paths


# ================================================================================================
# lfp functions
# ================================================================================================
import numpy as np
import pandas as pd
from scipy import signal
from scipy.signal import butter, filtfilt, hilbert
from scipy.fft import fft, fftfreq


def lfp_of_session(unit_table, eeg_raw, lfp_times, forward_ep, bad_channels=(), file=None,
                   pyramidal_column='cell_type'):
    """LFP of the pyramidal-layer and of the stratum-radiatum channel of each shank of one session.

    The body of the file loop of ``run_lfp``. The pyramidal-layer channel of a shank is the
    ``ripple_ch_3std`` of its units labelled ``pyramidal`` in ``pyramidal_column``; the
    stratum-radiatum channel is the fourth channel below it on the shank. Channels in
    ``bad_channels`` are left out. Each LFP is restricted to the time of the tracking and
    band-passed 1-400 Hz (Butterworth, order 4, forward and backward).

    Parameters
    ----------
    unit_table : per-session unit table with ``ripple_ch_3std``, ``animal_id``, ``session_id`` and
        ``matlab_day``
    eeg_raw : array (samples, channels), 1250 Hz
    lfp_times : array (samples,), seconds
    forward_ep : pynapple ``TsdFrame`` of the position with the columns ``x`` and ``y``
    file : name stored in the column ``file_path``

    Returns a DataFrame with one row (``animal_id``, ``session_id``, ``matlab_day``, ``lfp_py``,
    ``lfp_sr``, ``lfp_py_time``, ``lfp_sr_time``, ``smoothed_speed``, ``time_stemp``,
    ``file_path``; the LFPs are lists of pynapple ``Tsd``, one per shank), or ``None`` when the
    session has no pyramidal cell or no valid channel in one of the two layers.
    """
    import pynapple as nap
    from cr_ca1_analysis.layers import probe_table
    from cr_ca1_analysis.spatial import pos2speed, load_speed_fromNWB

    probe_df = probe_table()

    # Grouping function
    def group_channels_by_group(df, channels):
        grouped = {}
        for channel in channels:
            group = df[df['channel_id'] == channel]['group_id'].values[0]
            if group not in grouped:
                grouped[group] = []
            grouped[group].append(channel)
        return grouped

    # Find the middle channel_id of each group
    def find_middle_channel_per_group(df, grouped_channels):
        middle_channels = {}
        for group, channels in grouped_channels.items():
            group_df = df[df['channel_id'].isin(channels)]
            sorted_df = group_df.sort_values('y', ascending=False).reset_index(drop=True)
            middle_idx = len(sorted_df) // 2
            middle_channel = sorted_df.iloc[middle_idx]['channel_id']
            middle_channels[group] = middle_channel
        return middle_channels

    # Find the 4th channel below the middle channel of each group
    def find_lower_four_channel_per_group(df, grouped_channels, middle_channels):
        lower_four_dict = {}
        for group, middle_channel in middle_channels.items():
            group_df = probe_df[probe_df['group_id'] == group][['channel_id', 'y']]
            sorted_group = group_df.sort_values('y', ascending=False).reset_index(drop=True)
            start_idx = sorted_group[sorted_group['channel_id'] == middle_channel].index[0]
            target_idx = start_idx + 4
            if target_idx < len(sorted_group):
                lower_four_dict[group] = sorted_group.iloc[target_idx]['channel_id']
            else:
                lower_four_dict[group] = np.nan
        return lower_four_dict

    pyramidal_df = unit_table[unit_table[pyramidal_column]=="pyramidal"]

    # Check if pyramidal_df is empty
    if pyramidal_df.empty:
        print(f"No pyramidal cells found in {file}")
        return None

    channel_list = pyramidal_df['ripple_ch_3std'].values

    # Channel grouping and calculations
    grouped_channels = group_channels_by_group(probe_df, channel_list)
    middle_channels = find_middle_channel_per_group(probe_df, grouped_channels)
    lower_four_dict = find_lower_four_channel_per_group(probe_df, grouped_channels, middle_channels)

    # Print results
    print(f"\nProcessing file: {file}")
    print("Grouped channels:", grouped_channels)
    print("Middle channel per group:", middle_channels)
    print("Lower four dict (by group):", lower_four_dict)

    # Channel selection
    chs_py = np.int64(list(middle_channels.values()))
    chs_sr = np.int64([num for num in lower_four_dict.values() if not np.isnan(num)])

    chs_py = [x for x in chs_py if x not in bad_channels]
    chs_sr = [x for x in chs_sr if x not in bad_channels]

    if not chs_py:
        return None
    if not chs_sr:
        return None
    animal_id = pyramidal_df['animal_id'].iloc[0]
    session_id = pyramidal_df['session_id'].iloc[0]
    day = pyramidal_df['matlab_day'].iloc[0]

    if  forward_ep.index.values[-1] >lfp_times[-1]:
        forward_ep = forward_ep[forward_ep.index.values<lfp_times[-1],:]

    RUN_interval = nap.IntervalSet(forward_ep.start, forward_ep.end)

    # Position and speed processing
    pos_cord = load_speed_fromNWB(forward_ep)
    raw_pos, combined_array, mask, speeds, smoothed_speed, filtered_speed = pos2speed(
        pos_cord[:,0], pos_cord[:,1], pos_cord[:,2],
        filter_speed=True, min_speed=0.05
    )
    time_stemp = pos_cord[:,0]

    def band_passed(ch_num):
        # one channel restricted to the tracking, band-passed 1-400 Hz
        eeg_example = nap.Tsd(t=lfp_times, d=eeg_raw[:, ch_num], time_units='s').restrict(RUN_interval)
        fs = 1250
        t = eeg_example.t
        lfp_data = eeg_example.d

        # Bandpass filter
        lowcut = 1
        highcut = 400
        nyquist = fs / 2
        order = 4
        b, a = signal.butter(order, [lowcut / nyquist, highcut / nyquist], btype='band')
        bandpassed_data = signal.filtfilt(b, a, lfp_data)
        return t, nap.Tsd(t=t, d=bandpassed_data)

    # Initialize lists for this iteration
    lfp_py = []
    lfp_sr = []
    lfp_py_time = []
    lfp_sr_time = []

    # Process pyramidal channels
    if any(chs_py):
        for ch_num in chs_py:
            t, eeg_example = band_passed(ch_num)
            lfp_py_time.append(t)
            lfp_py.append(eeg_example)

    # Process SR channels
    if any(chs_sr):
        for ch_num in chs_sr:
            t, eeg_example = band_passed(ch_num)
            lfp_sr_time.append(t)
            lfp_sr.append(eeg_example)

    # Create DataFrame for this iteration
    iteration_df = pd.DataFrame({
        'animal_id': [animal_id],
        'session_id': [session_id],
        'matlab_day': [day],
        'lfp_py': [lfp_py],
        'lfp_sr': [lfp_sr],
        'lfp_py_time': [lfp_py_time],
        'lfp_sr_time': [lfp_sr_time],
        'smoothed_speed': [smoothed_speed],
        'time_stemp': [time_stemp],
        'file_path': [file]  # Adding source file info
    })
    return iteration_df


def butter_bandpass_butter(lowcut, highcut, fs, order=4):
    """Creates a Butterworth bandpass filter."""
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype='band')
    return b, a

def gamma_event(signal_data, time_input, gamma_band, fs=1250):
    """
    Calculates gamma event rate and theta-gamma phase-amplitude coupling.

    Parameters:
    - signal_data: 1D numpy array of LFP data
    - time_input: 1D numpy array of time points in seconds
    - gamma_band: tuple of (low_freq, high_freq) for the gamma band of interest
    - fs: Sampling frequency in Hz (default 1250)

    Returns:
    - gamma_event_rate: number of events per second
    - coupling_strength: Mean Resultant Vector Length (MRVL)
    """

    # Step 1 & 2: Compute time-varying power in the specified gamma band
    window_size_samples = int(0.1 * fs)  # 100 ms window
    step_size_samples = int(0.01 * fs)   # 10 ms step

    power_values = []
    window_centers_samples = [] # Keep track of samples to avoid rounding errors

    for start in range(0, len(signal_data) - window_size_samples, step_size_samples):
        window = signal_data[start:start + window_size_samples]
        f = fftfreq(window_size_samples, 1/fs)
        psd = np.abs(fft(window))**2

        # Isolate power in the specific gamma band
        idx = np.logical_and(f >= gamma_band[0], f <= gamma_band[1])
        avg_power = np.mean(psd[idx])

        window_centers_samples.append(start + window_size_samples // 2)
        power_values.append(avg_power)

    power_values = np.array(power_values)
    window_centers_samples = np.array(window_centers_samples)

    # Step 3: Threshold power at 2 SD above mean
    mean_power = np.mean(power_values)
    std_power = np.std(power_values)
    threshold = mean_power + 2 * std_power

    # Get the sample indices where power exceeds the threshold
    high_power_centers = window_centers_samples[power_values > threshold]

    # Step 4: Filter signal in the specified gamma band
    b_gamma, a_gamma = butter_bandpass_butter(gamma_band[0], gamma_band[1], fs)
    gamma_filtered = filtfilt(b_gamma, a_gamma, signal_data)

    # Step 5: Extract 160 ms windows around high-power points and find maxima
    window_160ms_samples = int(0.160 * fs / 2)  # Half window (80ms) in samples
    raw_maxima_indices = []

    for center_idx in high_power_centers:
        start = max(0, center_idx - window_160ms_samples)
        end = min(len(signal_data), center_idx + window_160ms_samples)

        segment = gamma_filtered[start:end]
        if len(segment) > 0:
            peak_idx = start + np.argmax(segment)
            raw_maxima_indices.append(peak_idx)

    # Step 6: Remove duplicates and enforce 100 ms separation using sample indices
    raw_maxima_indices = np.unique(raw_maxima_indices)
    min_separation_samples = int(0.100 * fs)  # 100 ms in samples

    filtered_maxima_indices = []
    for i, peak_idx in enumerate(raw_maxima_indices):
        if i == 0 or (peak_idx - filtered_maxima_indices[-1]) >= min_separation_samples:
            filtered_maxima_indices.append(peak_idx)

    filtered_maxima_indices = np.array(filtered_maxima_indices)

    # --- Theta-Gamma Coupling Analysis ---

    # Step 7: Bandpass filter LFP in theta range (6-10 Hz)
    b_theta, a_theta = butter_bandpass_butter(6, 10, fs)
    theta_filtered = filtfilt(b_theta, a_theta, signal_data)

    # Step 8: Compute theta phase using Hilbert transform
    analytic_signal = hilbert(theta_filtered)
    theta_phase_rad = np.angle(analytic_signal)  # Phases in radians (-pi to pi)

    # Step 9: Extract theta phases exactly at the gamma maxima indices
    # (This avoids the clunky time-matching search from before)
    valid_indices = filtered_maxima_indices[filtered_maxima_indices < len(theta_phase_rad)]
    gamma_phases_rad = theta_phase_rad[valid_indices]

    # Step 10: Calculate resultant vector (Coupling Strength)
    phase_vectors = np.exp(1j * gamma_phases_rad)
    coupling_strength = np.abs(np.mean(phase_vectors)) 


    total_gamma_events = len(valid_indices)


    # Calculate gamma events per second
    signal_duration = len(signal_data) / fs
    gamma_event_rate = total_gamma_events / signal_duration

    print(f"--- Results for Gamma Band {gamma_band} Hz ---")
    print(f"Total gamma events: {total_gamma_events}")
    print(f"Signal duration: {signal_duration:.2f} seconds")
    print(f"Gamma event rate: {gamma_event_rate:.2f} events/second")
    print(f"Strength of theta-gamma coupling (MRVL): {coupling_strength:.3f}\n")

    return gamma_event_rate, coupling_strength


def lfp_measures_of_session(row):
    """Power spectra, gamma events and theta-gamma coupling of the LFPs of one session.

    The body of the row loop of ``run_lfp``. ``row`` is a row of the table of ``lfp_of_session``.
    For each LFP of ``lfp_sr`` and of ``lfp_py``: the mean power spectral density (pynapple,
    1.5 s windows) during running (smoothed speed > 0.05) and during rest, each divided by its sum
    over 1-400 Hz, and ``gamma_event`` of the LFP during running for the bands (20, 41) and
    (39, 91) Hz.

    Returns the row with ``lfp_<layer>_norm_run``, ``lfp_<layer>_norm_rest``,
    ``slow_event_rate_<layer>``, ``slow_theta_gamma_coupling_<layer>``,
    ``fast_event_rate_<layer>`` and ``fast_theta_gamma_coupling_<layer>`` for the layers ``sr`` and
    ``py``, each a list with one entry per shank.
    """
    import pynapple as nap
    from cr_ca1_analysis.spatial import find_run_indices

    # 1. Calculate intervals ONCE per row
    time_stemp = row['time_stemp']
    smoothed_speed = row['smoothed_speed']
    starts, stops = find_run_indices(smoothed_speed, threshold=0.05)

    wake_ep = nap.IntervalSet(start=time_stemp[0], end=time_stemp[-1], time_units='s')
    run_ep = nap.IntervalSet(start=time_stemp[starts], end=time_stemp[stops], time_units='s')
    rest_ep = wake_ep.set_diff(run_ep)

    # Helper function to avoid code duplication
    def process_lfp_list(lfp_list, run_ep, rest_ep, wake_ep):
        norm_run, norm_rest = [], []
        s_rate, s_coupling, f_rate, f_coupling = [], [], [], []

        for eeg_example in lfp_list:
            # Power Spectral Density
            # Note: We compute mean PSD directly for efficiency
            p_run = nap.compute_mean_power_spectral_density(eeg_example, 1.5, fs=1250, ep=run_ep)
            p_rest = nap.compute_mean_power_spectral_density(eeg_example, 1.5, fs=1250, ep=rest_ep)

            # Normalize (1-400 Hz)
            mask_run = (p_run.index >= 1) & (p_run.index <= 400)
            norm_run.append(p_run.values / np.sum(p_run.values[mask_run]))

            mask_rest = (p_rest.index >= 1) & (p_rest.index <= 400)
            norm_rest.append(p_rest.values / np.sum(p_rest.values[mask_rest]))

            # Gamma Events - IMPORTANT: Update signal/t for this specific electrode
            sig_run = eeg_example.restrict(run_ep)
            signal_vals = sig_run.values
            t_vals = sig_run.index.values

            sr, sttr = gamma_event(signal_vals, t_vals, (20, 41))
            fr, ftr = gamma_event(signal_vals, t_vals, (39, 91))

            s_rate.append(sr); s_coupling.append(sttr)
            f_rate.append(fr); f_coupling.append(ftr)

        return norm_run, norm_rest, s_rate, s_coupling, f_rate, f_coupling

    # Process SR layer
    if isinstance(row.get('lfp_sr'), (list, np.ndarray)):
        res = process_lfp_list(row['lfp_sr'], run_ep, rest_ep, wake_ep)
        row['lfp_sr_norm_run'], row['lfp_sr_norm_rest'], \
        row['slow_event_rate_sr'], row['slow_theta_gamma_coupling_sr'], \
        row['fast_event_rate_sr'], row['fast_theta_gamma_coupling_sr'] = res

    # Process PY layer
    if isinstance(row.get('lfp_py'), (list, np.ndarray)):
        res = process_lfp_list(row['lfp_py'], run_ep, rest_ep, wake_ep)
        row['lfp_py_norm_run'], row['lfp_py_norm_rest'], \
        row['slow_event_rate_py'], row['slow_theta_gamma_coupling_py'], \
        row['fast_event_rate_py'], row['fast_theta_gamma_coupling_py'] = res

    return row



# ================================================================================================
# lfp
# ================================================================================================
"""LFP analysis: power spectra, theta and gamma measures and theta-gamma coupling per recording; builds the LFP tables.

Needs the data to run; the data locations are read from `cr_ca1_analysis.paths`.
"""


def run_lfp():
    # %% [1]
    from neurochat.nc_data import NData
    from neurochat.nc_spike import NSpike
    from neurochat.nc_spatial import NSpatial
    import neurochat.nc_plot as nc_plot
    from neurochat.nc_lfp import NLfp
    from pynwb import NWBHDF5IO
    import math
    import pynapple as nap
    from sklearn.preprocessing import normalize
    import os
    import sys
    import cr_ca1_analysis.spatial as mapp
    from cr_ca1_analysis.spatial import plot_ratemap, plot_path, plot_ratemap_ax
    from cr_ca1_analysis.spatial import separate_fields_by_laplace, separate_fields_by_dilation, find_peaks, separate_fields_by_laplace_of_gaussian, calculate_field_centers, distance_to_edge_function, remove_fields_by_area, map_pass_to_unit_circle, which_field, compute_crossings
    from elephant.statistics import time_histogram, instantaneous_rate
    import cr_ca1_analysis.spatial as maps
    from cr_ca1_analysis.spatial import pos2speed, speed_filtered_spikes, load_speed_fromNWB, load_units_fromNWB, find_run_indices
    from cr_ca1_analysis.unit_tables import unit_location_ch
    from scipy.ndimage import gaussian_filter
    from cr_ca1_analysis.nwb_conversion import down_sample_lfp_test
    import ast
    import numpy as np
    from scipy import signal
    from scipy.ndimage import gaussian_filter1d
    import os
    import pandas as pd

    # %% [2]
    file_path = paths.probe_file()
    # Read the file and parse the dictionary
    local_vars = {'np': np}
    with open(file_path, 'r') as file:
        exec(file.read(), local_vars)  # Execute the file content with NumPy in scope

    channel_groups = local_vars.get('channel_groups')
    if channel_groups is None:
        raise ValueError(f"'channel_groups' not found in {file_path}")

    # Assuming channel_groups is loaded from Step 1
    data = []
    for group_id, group_data in channel_groups.items():
        channels = group_data['channels']
        geometry = group_data['geometry']
        for channel in channels:
            x, y = geometry[channel]
            data.append({
                'group_id': group_id,
                'channel_id': channel,
                'x': x,
                'y': y
            })
    probe_df = pd.DataFrame(data)


    # Grouping function
    def group_channels_by_group(df, channels):
        grouped = {}
        for channel in channels:
            group = df[df['channel_id'] == channel]['group_id'].values[0]
            if group not in grouped:
                grouped[group] = []
            grouped[group].append(channel)
        return grouped

    # Find the middle channel_id of each group
    def find_middle_channel_per_group(df, grouped_channels):
        middle_channels = {}
        for group, channels in grouped_channels.items():
            group_df = df[df['channel_id'].isin(channels)]
            sorted_df = group_df.sort_values('y', ascending=False).reset_index(drop=True)
            middle_idx = len(sorted_df) // 2
            middle_channel = sorted_df.iloc[middle_idx]['channel_id']
            middle_channels[group] = middle_channel
        return middle_channels


    # Find the 4th channel below the middle channel of each group
    def find_lower_four_channel_per_group(df, grouped_channels, middle_channels):
        lower_four_dict = {}
        for group, middle_channel in middle_channels.items():
            group_df = probe_df[probe_df['group_id'] == group][['channel_id', 'y']]
            sorted_group = group_df.sort_values('y', ascending=False).reset_index(drop=True)
            start_idx = sorted_group[sorted_group['channel_id'] == middle_channel].index[0]
            target_idx = start_idx + 4
            if target_idx < len(sorted_group):
                lower_four_dict[group] = sorted_group.iloc[target_idx]['channel_id']
            else:
                lower_four_dict[group] = np.nan
        return lower_four_dict

    # Function to get pickle files
    def get_pkl_files(folder_path):
        all_files = os.listdir(folder_path)
        pkl_files = [f for f in all_files if f.endswith("withDLC.pkl")]
        return pkl_files


    # %% [3]
    ### Collecting LFPs
    base_folder = paths.data("Ephys_Recording/CR_CA1")
    pkl_files = get_pkl_files(paths.project("file_with_table/ripple_ch"))
    pkl_fodler = paths.project("file_with_table/ripple_ch")
    phy_folder = paths.data("Ephys_Recording/CR_CA1")
    all_dataframes = []

    for file in pkl_files:
        try:
            # Read and process the pickle file
            unit_table = pd.read_pickle(fr"{pkl_fodler}/{file}")
            pyramidal_df = unit_table[unit_table['cell_type']=="pyramidal"]

            # Check if pyramidal_df is empty
            if pyramidal_df.empty:
                print(f"No pyramidal cells found in {file}")
                continue

            file_path_nwb = pyramidal_df['session_id'].iloc[0]
            phy_file = unit_table['session_id'].iloc[0].split(".nwb")[0]
            animals_id = unit_table['session_id'].iloc[0].split("_")[0]
            try:
                bad_channels = np.load(rf"{phy_folder}/{animals_id}/{phy_file}/bad_channels.npy")
            except Exception as e:
                bad_channels = []

            os_fodler = unit_table['session_id'].iloc[0].split("_phy_k_manual.nwb")[0]
            animal_id = pyramidal_df['animal_id'].iloc[0]
            path = fr"{base_folder }/{animal_id}/{phy_file}/"
            raw_path = fr"{base_folder}/{animal_id}/{os_fodler}/"
            # Load NWB file
            filepath = paths.data(f"nwb/test4neo/{file_path_nwb}")
            npdata = nap.load_file(filepath)
            down_sample_lfp_test(path,raw_path)

            # Extract data
            eeg_raw = np.load(rf"{phy_folder}/{animals_id}/{phy_file}/lfp_zscore.npy")
            lfp_times = np.load(rf"{phy_folder}/{animals_id}/{phy_file}/lfp_times.npy")
            iteration_df = lfp_of_session(unit_table, eeg_raw, lfp_times, npdata['Mid_brain_cords'], bad_channels, file)
            if iteration_df is None:
                continue

            # Append to list of DataFrames
            all_dataframes.append(iteration_df)
        except Exception as e:
            continue

    # Combine all DataFrames into one
    final_df = pd.concat(all_dataframes, ignore_index=True)

    # Optional: Save to file
    final_df.to_pickle(paths.project('tables/combined_data_for_LFP.pkl'))

    print(f"\nProcessed {len(all_dataframes)} files")
    print(f"Final DataFrame shape: {final_df.shape}")
    print("Columns:", final_df.columns.tolist())

    # %% [4]
    import numpy as np
    from scipy.signal import butter, filtfilt, hilbert
    from scipy.fft import fft, fftfreq

    # butter_bandpass_butter and gamma_event are functions of this module


    # %% [5]
    import pandas as pd
    final_df = pd.read_pickle(paths.project("tables/combined_data_for_LFP.pkl"))

    # %% [6]
    all_temp_rows = []
    for index,row in final_df.iterrows():

        smoothed_speed = row['smoothed_speed']
        time_stemp = row['time_stemp'] 
        ## calculate ran epoch
        starts,stops = find_run_indices(smoothed_speed, threshold=0.05)
        run_ep = nap.IntervalSet(start=time_stemp[starts], end=time_stemp[stops], time_units='s')
        wake_ep = nap.IntervalSet(start=time_stemp[0], end=time_stemp[-1], time_units='s')
        rest_ep = wake_ep.set_diff(run_ep)
        ## Calculated the power

        if  any(final_df['lfp_sr']):
            lfp_sr_norm_run = []
            lfp_sr_norm_rest = []
            sr=[]
            sttr=[]
            fsr=[]
            fstr=[]
            for eeg_example in row['lfp_sr']:
                fs=1250
                starts,stops = find_run_indices(smoothed_speed, threshold=0.05)
                run_ep = nap.IntervalSet(start=time_stemp[starts], end=time_stemp[stops], time_units='s')
                wake_ep = nap.IntervalSet(start=time_stemp[0], end=time_stemp[-1], time_units='s')
                rest_ep = wake_ep.set_diff(run_ep)


                power_run = nap.compute_mean_power_spectral_density(
                    eeg_example, 1.5, fs=fs, ep=run_ep
                )
                power_rest = nap.compute_mean_power_spectral_density(
                    eeg_example, 1.5, fs=fs, ep=rest_ep
                )
                # Normalize run and rest power
                power_run[0] = power_run.values / np.sum(power_run.values[(power_run.index >= 1) & (power_run.index <= 400)])
                power_rest[0]  = power_rest.values / np.sum(power_rest.values[(power_rest.index >= 1) & (power_rest.index <= 400)])
                lfp_sr_norm_run.append(power_run[0])
                lfp_sr_norm_rest.append(power_rest[0])
                signal = eeg_example.restrict(run_ep).values
                t = eeg_example.restrict(run_ep).index.values
                # Example usage
                # Example usage
                slow_gamma_band = (20,41)  # Define gamma band
                slow_event_rate, slow_theta_gamma_coupling = gamma_event(signal,t, slow_gamma_band)
                fast_gamma_band = (39,91)
                fast_event_rate, fast_theta_gamma_coupling = gamma_event(signal,t, fast_gamma_band)
                sr.append(slow_event_rate)
                sttr.append(slow_theta_gamma_coupling)
                fsr.append(fast_event_rate)
                fstr.append(fast_theta_gamma_coupling )
            row['lfp_sr_norm_run']=lfp_sr_norm_run
            row['lfp_sr_norm_rest']=lfp_sr_norm_rest
            row['slow_event_rate_sr']=sr
            row['slow_theta_gamma_coupling_sr']=sttr
            row['fast_event_rate_sr']=fsr
            row['fast_theta_gamma_coupling_sr']=fstr

        if  any(final_df['lfp_py']):
            lfp_py_norm_run = []
            lfp_py_norm_rest = []
            sr=[]
            sttr=[]
            fsr=[]
            fstr=[]
            for eeg_example in row['lfp_py']:
                fs=1250
                starts,stops = find_run_indices(smoothed_speed, threshold=0.05)
                run_ep = nap.IntervalSet(start=time_stemp[starts], end=time_stemp[stops], time_units='s')
                wake_ep = nap.IntervalSet(start=time_stemp[0], end=time_stemp[-1], time_units='s')
                rest_ep = wake_ep.set_diff(run_ep)


                power_run = nap.compute_mean_power_spectral_density(
                    eeg_example, 1.5, fs=fs, ep=run_ep
                )
                power_rest = nap.compute_mean_power_spectral_density(
                    eeg_example, 1.5, fs=fs, ep=rest_ep
                )
                # Normalize run and rest power
                power_run[0] = power_run.values / np.sum(power_run.values[(power_run.index >= 1) & (power_run.index <= 400)])
                power_rest[0]  = power_rest.values / np.sum(power_rest.values[(power_rest.index >= 1) & (power_rest.index <= 400)])
                lfp_py_norm_run.append(power_run[0])
                lfp_py_norm_rest.append(power_rest[0])
                slow_gamma_band = (20,41)  # Define gamma band
                slow_event_rate, slow_theta_gamma_coupling = gamma_event(signal,t, slow_gamma_band)
                fast_gamma_band = (39,91)
                fast_event_rate, fast_theta_gamma_coupling = gamma_event(signal,t, fast_gamma_band)
                sr.append(slow_event_rate)
                sttr.append(slow_theta_gamma_coupling)
                fsr.append(fast_event_rate)
                fstr.append(fast_theta_gamma_coupling )
            row['lfp_py_norm_run']=lfp_sr_norm_run
            row['lfp_py_norm_rest']=lfp_sr_norm_rest
            row['slow_event_rate_py']=sr
            row['slow_theta_gamma_coupling_py']=sttr
            row['fast_event_rate_py']=fsr
            row['fast_theta_gamma_coupling_py']=fstr

        all_temp_rows.append(pd.DataFrame([row[::-1]], columns=row.index[::-1]))
    combined_temp_nwb = pd.concat(all_temp_rows, ignore_index=True)
    combined_temp_nwb.to_pickle(paths.project("tables/lfp_with_gamma_event_coupling.pkl"))

    # %% [7]
    all_temp_rows = []

    for index, row in final_df.iterrows():
        all_temp_rows.append(lfp_measures_of_session(row).to_frame().T)

    combined_temp_nwb = pd.concat(all_temp_rows, ignore_index=True)
    combined_temp_nwb.to_pickle(paths.project("tables/lfp_with_gamma_event_coupling.pkl"))

    # %% [8]
    combined_temp_nwb.to_pickle(paths.project("tables/lfp_with_gamma_event_coupling.pkl"))

    # %% [9]
    # Bandpass filter for gamma (30-100 Hz)

    def butter_bandpass(lowcut, highcut, fs, order=4):
        nyquist = 0.5 * fs
        low = lowcut / nyquist
        high = highcut / nyquist
        b, a = butter(order, [low, high], btype='band')
        return b, a


    # %% [11]
    power_run[(power_run.index >= 1.0) & (power_run.index <= 100)]


# ================================================================================================
# gamma_bands_session_a
# ================================================================================================
"""Band power, gamma events and theta-gamma coupling of session A for the gamma bands of Fig 3.

Reads the table of ``cr_ca1_analysis.lfp.run_lfp`` (LFP of the pyramidal-layer and stratum-radiatum channel
of every valid shank, normalised running power spectra, position times and smoothed speed) and
computes for every session A recording of the ten animals:

- band power: the sum of the normalised running spectrum over theta (4-12 Hz) and over each gamma band
  in ``BANDS``, with 48-52 Hz left out;
- gamma events and their theta coupling per shank, on the LFP restricted to running epochs (smoothed
  speed > 0.05 m/s): power in 100 ms windows stepped by 12 samples, windows above mean + 2 SD, the
  maximum of the band-passed signal within +-80 ms of each such window, maxima at least 100 ms apart;
  the event rate, and the mean resultant length of the theta (6-10 Hz) phases at the events. 48-52 Hz
  is left out of the window power and, where the band overlaps it, removed from the band-passed signal;
- the mean over shanks per recording.

Each measure is then compared between genotypes with a mixed model, animal as random intercept
(band power log-transformed).

Reads   tables/lfp_with_gamma_event_coupling.pkl
Writes  in the output folder:
        lit_bands_sessionA_means.csv      one row per recording, means over shanks
        lit_bands_sessionA_pershank.pkl   one row per recording, lists with one value per shank
        lit_bands_results.json            p, beta, confidence interval and n of every model. The bands
                                          slow_30_48 and mid_60_120 and theta are those of Fig 3 and of
                                          its rows in S1 Table.

Run:  python -m cr_ca1_analysis.lfp gamma_bands_session_a
"""
import os, json, time, warnings
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, sosfiltfilt, hilbert
from scipy.fft import fft, fftfreq
import pynapple as nap
import statsmodels.formula.api as smf



def run_gamma_bands_session_a():
    warnings.filterwarnings("ignore")

    PKL_PATH = paths.project("tables/lfp_with_gamma_event_coupling.pkl")
    OUT_DIR = paths.output()

    CONTROL_IDS = ['65165', '65091', '63383', '66539', '65622']
    EXP_IDS = ['65588', '63385', '66538', '66537', '66922']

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

    def butter_bandpass_butter(lowcut, highcut, fs, order=4):
        nyquist = 0.5 * fs
        return butter(order, [lowcut / nyquist, highcut / nyquist], btype='band')

    def gamma_event_fast(signal_data, gamma_band, fs=1250, notch_band=(48.0, 52.0)):
        """Gamma events and theta coupling on arrays, written after gamma_event() of cr_ca1_analysis.lfp.run_lfp, with 48-52 Hz left out."""
        signal_data = np.asarray(signal_data, dtype=float)
        n = len(signal_data)
        win = int(0.1 * fs)   # 125 samples (100 ms)
        step = int(0.01 * fs) # 12 samples (~10 ms)

        starts = np.arange(0, n - win, step)
        if len(starts) == 0:
            return np.nan, np.nan

        idx_grid = starts[:, None] + np.arange(win)[None, :]
        windows = signal_data[idx_grid]
        f = fftfreq(win, 1.0 / fs)
        psd = np.abs(fft(windows, axis=1)) ** 2

        freq_mask = (f >= gamma_band[0]) & (f <= gamma_band[1])
        if notch_band is not None:
            freq_mask &= ~((f >= notch_band[0]) & (f <= notch_band[1]))

        power_values = np.mean(psd[:, freq_mask], axis=1)
        window_centers_samples = starts + win // 2

        threshold = np.mean(power_values) + 2.0 * np.std(power_values)
        high_power_centers = window_centers_samples[power_values > threshold]

        b_gamma, a_gamma = butter_bandpass_butter(gamma_band[0], gamma_band[1], fs, order=4)
        gamma_filtered = filtfilt(b_gamma, a_gamma, signal_data)
        if notch_band is not None and (gamma_band[0] < notch_band[1] and gamma_band[1] > notch_band[0]):
            nyq = 0.5 * fs
            sos_notch = butter(4, [notch_band[0] / nyq, notch_band[1] / nyq], btype='bandstop', output='sos')
            gamma_filtered = sosfiltfilt(sos_notch, gamma_filtered)

        half_win = int(0.160 * fs / 2)
        raw_maxima = []
        for c in high_power_centers:
            s0 = max(0, c - half_win)
            e0 = min(n, c + half_win)
            if e0 > s0:
                raw_maxima.append(s0 + int(np.argmax(gamma_filtered[s0:e0])))

        if not raw_maxima:
            return 0.0, np.nan

        raw_maxima = np.unique(raw_maxima)
        min_sep = int(0.100 * fs)
        filtered_maxima = []
        for i, pk in enumerate(raw_maxima):
            if i == 0 or (pk - filtered_maxima[-1]) >= min_sep:
                filtered_maxima.append(pk)
        filtered_maxima = np.array(filtered_maxima, dtype=int)

        b_theta, a_theta = butter_bandpass_butter(6, 10, fs, order=4)
        theta_filtered = filtfilt(b_theta, a_theta, signal_data)
        theta_phase_rad = np.angle(hilbert(theta_filtered))

        valid_idx = filtered_maxima[filtered_maxima < len(theta_phase_rad)]
        gamma_phases_rad = theta_phase_rad[valid_idx]
        coupling_strength = float(np.abs(np.mean(np.exp(1j * gamma_phases_rad)))) if len(valid_idx) > 0 else np.nan
        gamma_event_rate = float(len(valid_idx) / (n / fs))
        return gamma_event_rate, coupling_strength

    def sum_band_power_from_cell(cell, band, exclude_notch=True):
        if isinstance(cell, list) and len(cell) > 0:
            data = np.array(cell[0]).flatten()
        elif isinstance(cell, np.ndarray):
            data = cell.flatten()
        else:
            return np.nan
        if len(data) == 0:
            return np.nan
        freqs = np.linspace(0, 625, len(data))
        mask = (freqs >= band[0]) & (freqs <= band[1])
        if exclude_notch:
            mask &= ~((freqs >= 48) & (freqs <= 52))
        if not np.any(mask):
            return 0.0
        return float(np.nansum(data[mask]))

    def lmm_full(df_in, col, log_transform=False):
        dd = df_in[['animal_id', 'condition', col]].copy()
        dd['y'] = pd.to_numeric(dd[col], errors='coerce')
        dd = dd.dropna(subset=['y'])
        if log_transform:
            dd = dd[dd['y'] > 0]
            dd['y'] = np.log(dd['y'])
        dd['g'] = pd.Categorical(dd['condition'], categories=['Control', 'Exp'])
        r = smf.mixedlm("y ~ g", dd, groups=dd['animal_id']).fit(reml=True)
        ci = r.conf_int().loc['g[T.Exp]'].tolist()
        return {
            "p": float(r.pvalues['g[T.Exp]']),
            "beta": float(r.params['g[T.Exp]']),
            "ci_lo": float(ci[0]),
            "ci_hi": float(ci[1]),
            "n_sess": int(len(dd)),
            "n_mice": int(dd['animal_id'].nunique()),
            "ctrl_mean": float(dd[dd['condition']=='Control'][col].mean()),
            "exp_mean": float(dd[dd['condition']=='Exp'][col].mean()),
        }

    # Bands
    BANDS = {
        "slow_25_55": (25.0, 55.0),   # Colgin et al. 2009 Nature (48-52 Hz excluded)
        "slow_25_48": (25.0, 48.0),   # Colgin 2009 truncated below 48-52 Hz notch
        "slow_30_48": (30.0, 48.0),   # Schomburg et al. 2014 Neuron (30-50 Hz below 48-52 Hz notch)
        "fast_60_100": (60.0, 100.0), # Colgin et al. 2009 Nature (60-100 Hz)
        "mid_60_120":  (60.0, 120.0), # Schomburg et al. 2014 / Lasztoczi & Klausberger 2014 (60-120 Hz)
    }

    f_125 = fftfreq(125, 1.0 / 1250.0)
    print("=== FFT BINS PER LITERATURE BAND (100 ms window, df=10 Hz, 48-52 Hz excluded) ===", flush=True)
    for bname, (lo, hi) in BANDS.items():
        m = (f_125 >= lo) & (f_125 <= hi) & ~((f_125 >= 48) & (f_125 <= 52))
        print(f"  {bname:12s} ({lo:4.0f}-{hi:4.0f} Hz) -> FFT bins: {np.sort(f_125[m])}", flush=True)

    t0 = time.time()
    print("\nLoading pickle...", flush=True)
    df1 = pd.read_pickle(PKL_PATH)
    dfA = pd.DataFrame([r for _, r in df1.iterrows() if len(r['session_id'].split("_")) > 3 and r['session_id'].split("_")[3] == "A"]).reset_index(drop=True)
    del df1
    print(f"Session A rows: {len(dfA)} (loaded in {time.time()-t0:.1f}s)", flush=True)

    records = []
    per_shank_records = []

    for idx, row in dfA.iterrows():
        aid = str(row['animal_id'])
        cond = "Control" if aid in CONTROL_IDS else "Exp" if aid in EXP_IDS else None
        if cond is None:
            continue

        rec = {"session_id": row["session_id"], "animal_id": aid, "condition": cond}
        ps_rec = {"session_id": row["session_id"], "animal_id": aid, "condition": cond}

        # Band powers (48-52 Hz excluded)
        rec["pwr_theta_py"] = sum_band_power_from_cell(row['lfp_py_norm_run'], (4.0, 12.0), True)
        rec["pwr_theta_sr"] = sum_band_power_from_cell(row['lfp_sr_norm_run'], (4.0, 12.0), True)
        for bname, band in BANDS.items():
            rec[f"pwr_{bname}_py"] = sum_band_power_from_cell(row['lfp_py_norm_run'], band, True)
            rec[f"pwr_{bname}_sr"] = sum_band_power_from_cell(row['lfp_sr_norm_run'], band, True)

        # Gamma events & coupling per shank
        time_stemp = row['time_stemp']
        smoothed_speed = row['smoothed_speed']
        starts, stops = find_run_indices(smoothed_speed, threshold=0.05)
        run_ep = nap.IntervalSet(start=time_stemp[starts], end=time_stemp[stops], time_units='s')

        for layer_key, col_name in [("sr", "lfp_sr"), ("py", "lfp_py")]:
            lfp_list = row.get(col_name)
            if not isinstance(lfp_list, (list, np.ndarray)) or len(lfp_list) == 0:
                for bname in BANDS:
                    rec[f"rate_{bname}_{layer_key}"] = np.nan
                    rec[f"cpl_{bname}_{layer_key}"] = np.nan
                    ps_rec[f"rate_{bname}_{layer_key}"] = []
                    ps_rec[f"cpl_{bname}_{layer_key}"] = []
                continue

            sigs = [np.asarray(eeg_ex.restrict(run_ep).values, dtype=float) for eeg_ex in lfp_list]
            for bname, band in BANDS.items():
                rates, cpls = [], []
                for sig in sigs:
                    rt, cp = gamma_event_fast(sig, band, fs=1250, notch_band=(48.0, 52.0))
                    rates.append(rt); cpls.append(cp)
                rec[f"rate_{bname}_{layer_key}"] = float(np.nanmean(rates))
                rec[f"cpl_{bname}_{layer_key}"] = float(np.nanmean(cpls))
                ps_rec[f"rate_{bname}_{layer_key}"] = rates
                ps_rec[f"cpl_{bname}_{layer_key}"] = cpls

        records.append(rec)
        per_shank_records.append(ps_rec)
        if (idx + 1) % 10 == 0 or idx == len(dfA) - 1:
            print(f"Processed {idx+1}/{len(dfA)} sessions ({time.time()-t0:.1f}s)", flush=True)

    res_df = pd.DataFrame(records)
    os.makedirs(OUT_DIR, exist_ok=True)
    ps_df = pd.DataFrame(per_shank_records)
    res_df.to_csv(os.path.join(OUT_DIR, "lit_bands_sessionA_means.csv"), index=False)
    ps_df.to_pickle(os.path.join(OUT_DIR, "lit_bands_sessionA_pershank.pkl"))

    summary = {}
    print("\n" + "="*96)
    print("LITERATURE BAND DEFINITIONS — ANIMAL-LEVEL LMM (y ~ genotype + (1|animal), 48-52 Hz excluded)")
    print("="*96)

    for section, prefix, log_tf in [
        ("NORMALISED BAND POWER (log-transformed)", "pwr", True),
        ("GAMMA EVENT RATE (events/s)", "rate", False),
        ("THETA-GAMMA COUPLING (MRVL)", "cpl", False),
    ]:
        print(f"\n### {section} ###")
        print(f"{'Band':<14} | {'PY p':>8} {'beta':>8} {'95% CI':>18} {'n':>6} | {'SR p':>8} {'beta':>8} {'95% CI':>18} {'n':>6}")
        print("-" * 100)
        bnames = (["theta"] if prefix == "pwr" else []) + list(BANDS.keys())
        for bname in bnames:
            c_py = f"{prefix}_{bname}_py"
            c_sr = f"{prefix}_{bname}_sr"
            s_py = lmm_full(res_df, c_py, log_transform=log_tf)
            s_sr = lmm_full(res_df, c_sr, log_transform=log_tf)
            summary[c_py] = s_py
            summary[c_sr] = s_sr
            st1 = "*" if s_py['p'] < 0.05 else " "
            st2 = "*" if s_sr['p'] < 0.05 else " "
            print(
                f"{bname:<14} | {s_py['p']:>7.4f}{st1} {s_py['beta']:>+8.4f} [{s_py['ci_lo']:>+6.3f},{s_py['ci_hi']:>+6.3f}] {s_py['n_sess']:>2}/{s_py['n_mice']:<2} "
                f"| {s_sr['p']:>7.4f}{st2} {s_sr['beta']:>+8.4f} [{s_sr['ci_lo']:>+6.3f},{s_sr['ci_hi']:>+6.3f}] {s_sr['n_sess']:>2}/{s_sr['n_mice']:<2}"
            )

    # Also print SR vs PY slow-gamma power ratio in controls for each slow-gamma band
    print("\n=== CONTROL MEAN NORMALISED POWER: SR vs PY RATIO ===")
    for bname in ["slow_25_55", "slow_25_48", "slow_30_48", "fast_60_100", "mid_60_120"]:
        c_py = summary[f"pwr_{bname}_py"]["ctrl_mean"]
        c_sr = summary[f"pwr_{bname}_sr"]["ctrl_mean"]
        print(f"  {bname:<12s}: PY={c_py:.4f}, SR={c_sr:.4f}, SR/PY={c_sr/c_py:.2f}x")

    with open(os.path.join(OUT_DIR, "lit_bands_results.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved lit_bands_results.json and lit_bands_sessionA_pershank.pkl successfully.")


# ================================================================================================
# gamma_table_session_a
# ================================================================================================
"""Table of the gamma events and theta-gamma coupling of session A that Fig 3 reads.

Takes the per-shank values of ``cr_ca1_analysis.lfp.run_gamma_bands_session_a`` for slow gamma (30-48 Hz)
and mid gamma (60-120 Hz) and stores them under the column names that the LFP table uses
(``slow_*`` for slow gamma, ``fast_*`` for mid gamma).

Reads   lit_bands_sessionA_pershank.pkl in the output folder
Writes  tables/lfp_sessionA_schomburg_30_48__60_120.pkl in the project folder

Run:  python -m cr_ca1_analysis.lfp gamma_table_session_a
"""
import os
import pandas as pd



def run_gamma_table_session_a():
    PS_IN = paths.output("lit_bands_sessionA_pershank.pkl")
    PS_OUT = paths.project("tables/lfp_sessionA_schomburg_30_48__60_120.pkl")
    # Per-shank session A table for slow gamma (30-48 Hz) and mid gamma (60-120 Hz)
    ps = pd.read_pickle(PS_IN)
    out = pd.DataFrame({
        "session_id": ps["session_id"],
        "animal_id": ps["animal_id"],
        "slow_event_rate_sr":           ps["rate_slow_30_48_sr"],
        "slow_theta_gamma_coupling_sr": ps["cpl_slow_30_48_sr"],
        "fast_event_rate_sr":           ps["rate_mid_60_120_sr"],
        "fast_theta_gamma_coupling_sr": ps["cpl_mid_60_120_sr"],
        "slow_event_rate_py":           ps["rate_slow_30_48_py"],
        "slow_theta_gamma_coupling_py": ps["cpl_slow_30_48_py"],
        "fast_event_rate_py":           ps["rate_mid_60_120_py"],
        "fast_theta_gamma_coupling_py": ps["cpl_mid_60_120_py"],
    })
    out.to_pickle(PS_OUT)
    print(f"Saved {PS_OUT} (shape={out.shape}, bytes={os.path.getsize(PS_OUT)})")


# ================================================================================================
# theta_cycle_grand_average
# ================================================================================================
"""Grand-average theta-cycle spectrograms and phase-amplitude comodulograms of session A (Fig 3).

For the LFP of every valid shank, pyramidal layer and stratum radiatum, restricted to running epochs
(smoothed speed > 0.05 m/s; at least 5 s): decimation by 3 (to 416.7 Hz) and z-scoring; then

- theta-cycle spectrogram: theta (6-12 Hz, fourth-order Butterworth, forward and backward) troughs
  define cycles of 80-170 ms (at least 20); the power of Gaussian-windowed analytic signals at
  20-120 Hz in 2 Hz steps (standard deviation f/7; 48-52 Hz left out) is averaged in 18 bins of the
  Hilbert theta phase and divided by its mean over bins;
- comodulogram: for phase frequencies 2-18 Hz (0.5 Hz steps) and amplitude frequencies 16-140 Hz
  (2 Hz steps; 48-52 Hz left out), the phase-locking value between the phase of the low-frequency
  signal and the phase of the amplitude envelope filtered at the same frequency, and the modulation
  index of Tort et al.

Averages: shanks within a recording, recordings within an animal, animals within a genotype. One
process per CPU core.

Reads   tables/lfp_with_gamma_event_coupling.pkl
Writes  fig3_grand_avg_sessionA.npz in the output folder (keys ``SR_*`` and ``PY_*``).
        ``cr_ca1_analysis.lfp.run_sr_gamma_on_py_theta`` adds the keys ``SR_PYth_*`` to the same file.

Run:  python -m cr_ca1_analysis.lfp theta_cycle_grand_average
"""
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
from scipy.fft import fft, ifft, next_fast_len
from scipy.signal import butter, sosfiltfilt, argrelextrema, hilbert, decimate
import pynapple as nap


FS = 1250.0
DECIM = 3
FS_D = FS / DECIM          # 416.67 Hz (Nyquist 208.3 Hz >> 140 Hz)
SUB = 4
FS_ENV = FS_D / SUB        # 104.17 Hz (Nyquist 52.1 Hz >> 18 Hz)

CONTROL_IDS = ['65165', '65091', '63383', '66539', '65622']
EXP_IDS = ['65588', '63385', '66538', '66537', '66922']

SPEC_FREQS = np.arange(20.0, 121.0, 2.0, dtype=np.float32)  # 51 freqs
NOTCH_SPEC = (SPEC_FREQS >= 48.0) & (SPEC_FREQS <= 52.0)
NUM_PHASE_BINS = 18

F_PHA = np.arange(2.0, 18.5, 0.5, dtype=np.float32)         # 33 freqs
F_AMP = np.arange(16.0, 141.0, 2.0, dtype=np.float32)       # 63 freqs
NOTCH_AMP = (F_AMP >= 48.0) & (F_AMP <= 52.0)

def find_run_indices(smoothed_speed, threshold=0.05):
    above = np.asarray(smoothed_speed) > threshold
    diff = np.diff(above.astype(int))
    starts = np.where(diff == 1)[0] + 1
    stops = np.where(diff == -1)[0] + 1
    if above[0]:
        starts = np.insert(starts, 0, 0)
    if above[-1]:
        stops = np.append(stops, len(above) - 1)
    stops = np.minimum(stops, len(above) - 1)
    valid = stops > starts
    return starts[valid], stops[valid]

def compute_one_shank(job):
    """Worker executed in parallel across all CPU cores."""
    layer_name, grp, aid, rec_idx, sig_raw = job
    if len(sig_raw) < int(FS * 5):
        return (layer_name, grp, aid, rec_idx, None, None, None)

    sig = decimate(sig_raw.astype(np.float64), DECIM, zero_phase=True).astype(np.float32)
    sig -= sig.mean()
    sig /= (sig.std() + 1e-8)
    N = len(sig)
    N_fft = next_fast_len(N)
    freqs_fft = np.fft.fftfreq(N_fft, d=1.0 / FS_D).astype(np.float32)
    pos_f = freqs_fft > 0
    X_fft = fft(sig, n=N_fft).astype(np.complex64)

    # --- 1. Theta-cycle normalized spectrogram ---
    sos = butter(4, [6.0 / (0.5 * FS_D), 12.0 / (0.5 * FS_D)], btype='band', output='sos')
    theta_filt = sosfiltfilt(sos, sig.astype(np.float64))
    minima_idx = argrelextrema(theta_filt, np.less)[0]
    cycle_pairs = [
        (minima_idx[i], minima_idx[i + 1])
        for i in range(len(minima_idx) - 1)
        if 80.0 <= (minima_idx[i + 1] - minima_idx[i]) / FS_D * 1000.0 <= 170.0
    ]
    if len(cycle_pairs) < 20:
        return (layer_name, grp, aid, rec_idx, None, None, None)

    th_phase = np.angle(hilbert(theta_filt))
    mean_trough = np.angle(np.mean(np.exp(1j * th_phase[minima_idx])))
    aligned_phase = (th_phase - mean_trough + np.pi) % (2.0 * np.pi)

    in_cycle = np.zeros(N, dtype=bool)
    for st, en in cycle_pairs:
        in_cycle[st:en] = True
    vidx = np.where(in_cycle)[0]
    if len(vidx) < 300:
        return (layer_name, grp, aid, rec_idx, None, None, None)
    b_edges = np.linspace(0.0, 2.0 * np.pi, NUM_PHASE_BINS + 1)
    b_idx = np.clip(np.digitize(aligned_phase[vidx], b_edges) - 1, 0, NUM_PHASE_BINS - 1)
    counts = np.bincount(b_idx, minlength=NUM_PHASE_BINS).astype(np.float64)
    if np.any(counts == 0):
        return (layer_name, grp, aid, rec_idx, None, None, None)

    # Compute spectrogram in compact batches to maximize L2/L3 cache throughput
    spec = np.full((len(SPEC_FREQS), NUM_PHASE_BINS), np.nan, dtype=np.float32)
    f_pos = freqs_fft[pos_f]
    X_pos = X_fft[pos_f]
    for fi, f0 in enumerate(SPEC_FREQS):
        if NOTCH_SPEC[fi]:
            continue
        sf = f0 / 7.0
        buf = np.zeros(N_fft, dtype=np.complex64)
        buf[pos_f] = X_pos * (2.0 * np.exp(-0.5 * ((f_pos - f0) / sf) ** 2))
        an = ifft(buf)[:N]
        pwr = (an.real * an.real + an.imag * an.imag).astype(np.float64)
        p_sum = np.bincount(b_idx, weights=pwr[vidx], minlength=NUM_PHASE_BINS)
        avg_p = p_sum / counts
        spec[fi] = (avg_p / avg_p.mean()).astype(np.float32)

    # --- 2. Vectorized PAC (PLV + Tort MI) at FS_ENV = 104.17 Hz ---
    N_env = N // SUB
    N_env_fft = next_fast_len(N_env)
    f_env_fft = np.fft.fftfreq(N_env_fft, d=1.0 / FS_ENV).astype(np.float32)
    pos_env = f_env_fft > 0
    f_env_pos = f_env_fft[pos_env]

    sig_low = decimate(sig.astype(np.float64), SUB, zero_phase=True)[:N_env].astype(np.float32)
    X_low_fft = fft(sig_low, n=N_env_fft).astype(np.complex64)

    # Build phase filter bank (33, n_pos_env) and compute all 33 phase signals in ONE batch ifft!
    sf_p = np.float32(0.65)
    W_pos = (2.0 * np.exp(-0.5 * ((f_env_pos[None, :] - F_PHA[:, None]) / sf_p) ** 2)).astype(np.float32)
    P_buf = np.zeros((len(F_PHA), N_env_fft), dtype=np.complex64)
    P_buf[:, pos_env] = W_pos * X_low_fft[None, pos_env]
    an_p = ifft(P_buf, axis=1)[:, :N_env]
    ang_p = np.angle(an_p)
    phi_unit = np.exp(-1j * ang_p).astype(np.complex64)  # (33, N_env)

    # One-hot / bin index matrix for fast Tort MI across all 63 amp freqs!
    # For each pi in 0..32: precompute bin indices & counts
    phi_bins = np.clip(((ang_p + np.pi) / (2.0 * np.pi) * NUM_PHASE_BINS).astype(np.int32), 0, NUM_PHASE_BINS - 1)
    phi_counts = np.empty((len(F_PHA), NUM_PHASE_BINS), dtype=np.float64)
    for pi in range(len(F_PHA)):
        phi_counts[pi] = np.maximum(np.bincount(phi_bins[pi], minlength=NUM_PHASE_BINS).astype(np.float64), 1.0)

    # Extract all valid amplitude envelopes (downsampled to FS_ENV)
    plv = np.full((len(F_AMP), len(F_PHA)), np.nan, dtype=np.float32)
    mi  = np.full((len(F_AMP), len(F_PHA)), np.nan, dtype=np.float32)
    log_nb = np.log(NUM_PHASE_BINS)
    sf_a = np.float32(10.0 / 2.355)

    E_buf = np.zeros((len(F_PHA), N_env_fft), dtype=np.complex64)
    for ai, fa in enumerate(F_AMP):
        if NOTCH_AMP[ai]:
            continue
        buf = np.zeros(N_fft, dtype=np.complex64)
        buf[pos_f] = X_pos * (2.0 * np.exp(-0.5 * ((f_pos - fa) / sf_a) ** 2))
        an_a = ifft(buf)[:N]
        env = np.hypot(an_a.real, an_a.imag)
        env_pos = env[:N_env * SUB].reshape(N_env, SUB).mean(axis=1)
        env_zm = env_pos - env_pos.mean()
        E_fft = fft(env_zm, n=N_env_fft).astype(np.complex64)

        # Batch ifft across all 33 phase frequencies in ONE call!
        E_buf.fill(0)
        E_buf[:, pos_env] = W_pos * E_fft[None, pos_env]
        an_e = ifft(E_buf, axis=1)[:, :N_env]
        # PLV vectorized across all 33 phase freqs at once!
        e_unit = an_e / (np.abs(an_e) + 1e-12)
        plv[ai] = np.abs(np.mean(e_unit * phi_unit, axis=1)).astype(np.float32)

        # Tort MI
        ep64 = env_pos.astype(np.float64)
        for pi in range(len(F_PHA)):
            p_bin = np.bincount(phi_bins[pi], weights=ep64, minlength=NUM_PHASE_BINS) / phi_counts[pi]
            p_prob = p_bin / (p_bin.sum() + 1e-12)
            p_prob = np.maximum(p_prob, 1e-12)
            mi[ai, pi] = (log_nb + np.sum(p_prob * np.log(p_prob))) / log_nb

    return (layer_name, grp, aid, rec_idx, spec, plv, mi)


def run_theta_cycle_grand_average():
    warnings.filterwarnings("ignore")
    t0 = time.time()
    n_workers = os.cpu_count() or 8
    print(f"Using {n_workers} parallel CPU worker processes!", flush=True)
    df1 = pd.read_pickle(paths.project("tables/lfp_with_gamma_event_coupling.pkl"))
    dfA = df1[df1["session_id"].apply(lambda s: s.split("_")[3] == "A")].reset_index(drop=True)
    print(f"Loaded {len(dfA)} Session A recordings in {time.time()-t0:.1f}s", flush=True)

    # Pre-extract all running-epoch shank signals cleanly in main process
    jobs = []
    for rec_idx, row in dfA.iterrows():
        aid = str(row["animal_id"])
        grp = "Control" if aid in CONTROL_IDS else ("Exp" if aid in EXP_IDS else None)
        if grp is None:
            continue
        starts, stops = find_run_indices(row["smoothed_speed"], threshold=0.05)
        if len(starts) == 0:
            continue
        t_st = row["time_stemp"]
        run_ep = nap.IntervalSet(start=t_st[starts], end=t_st[stops], time_units="s")
        for layer_col, layer_name in [("lfp_sr", "SR"), ("lfp_py", "PY")]:
            lfps = row[layer_col]
            if not isinstance(lfps, (list, np.ndarray)) or len(lfps) == 0:
                continue
            for tsd in lfps:
                sig = np.asarray(tsd.restrict(run_ep).values, dtype=np.float32).flatten()
                if len(sig) >= int(FS * 5):
                    jobs.append((layer_name, grp, aid, rec_idx, sig))

    print(f"Prepared {len(jobs)} total shank jobs (SR + PY) in {time.time()-t0:.1f}s. Dispatching across {n_workers} cores...", flush=True)
    t_run = time.time()

    # Collect per-(layer, grp, aid, rec_idx) lists of shanks
    rec_store = {}
    done = 0
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(compute_one_shank, j) for j in jobs]
        for fut in as_completed(futs):
            layer_name, grp, aid, rec_idx, sp, plv, mi = fut.result()
            done += 1
            if sp is not None:
                rec_store.setdefault((layer_name, grp, aid, rec_idx), []).append((sp, plv, mi))
            if done % 30 == 0 or done == len(jobs):
                print(f"  Completed {done}/{len(jobs)} shanks ({time.time()-t_run:.1f}s)", flush=True)

    # Aggregate strictly 3-level: shanks -> recording mean -> animal mean -> genotype grand average
    results = {}
    for layer_name in ("SR", "PY"):
        for grp in ("Control", "Exp"):
            per_animal = {}
            n_rec = 0
            n_sh = 0
            for (ln, g, aid, ridx), items_list in rec_store.items():
                if ln == layer_name and g == grp:
                    n_rec += 1
                    n_sh += len(items_list)
                    sp_m  = np.nanmean([x[0] for x in items_list], axis=0)
                    plv_m = np.nanmean([x[1] for x in items_list], axis=0)
                    mi_m  = np.nanmean([x[2] for x in items_list], axis=0)
                    per_animal.setdefault(aid, []).append((sp_m, plv_m, mi_m))
            a_ids = sorted(per_animal.keys())
            a_specs = [np.nanmean([x[0] for x in per_animal[a]], axis=0) for a in a_ids]
            a_plvs  = [np.nanmean([x[1] for x in per_animal[a]], axis=0) for a in a_ids]
            a_mis   = [np.nanmean([x[2] for x in per_animal[a]], axis=0) for a in a_ids]
            results[f"{layer_name}_{grp}_animals"]      = np.array(a_ids)
            results[f"{layer_name}_{grp}_spec_animals"] = np.stack(a_specs, axis=0)
            results[f"{layer_name}_{grp}_plv_animals"]  = np.stack(a_plvs, axis=0)
            results[f"{layer_name}_{grp}_mi_animals"]   = np.stack(a_mis, axis=0)
            results[f"{layer_name}_{grp}_spec"] = np.nanmean(a_specs, axis=0)
            results[f"{layer_name}_{grp}_plv"]  = np.nanmean(a_plvs, axis=0)
            results[f"{layer_name}_{grp}_mi"]   = np.nanmean(a_mis, axis=0)
            results[f"{layer_name}_{grp}_n_rec"] = n_rec
            results[f"{layer_name}_{grp}_n_mice"] = len(a_ids)
            results[f"{layer_name}_{grp}_n_shanks"] = n_sh
            print(f"[{layer_name} | {grp}] {n_rec} rec / {len(a_ids)} mice ({n_sh} shanks)")

    phase_edges = np.linspace(0.0, 360.0, NUM_PHASE_BINS + 1)
    out_path = paths.output("fig3_grand_avg_sessionA.npz")
    os.makedirs(paths.output(), exist_ok=True)
    np.savez(
        out_path,
        spec_freqs=SPEC_FREQS,
        phase_edges=phase_edges,
        f_pha_vec=F_PHA,
        f_amp_vec=F_AMP,
        **results,
    )
    print(f"\nSaved {out_path} in {time.time()-t0:.1f}s total!", flush=True)

    m_sg = (SPEC_FREQS >= 30) & (SPEC_FREQS <= 48)
    m_mg = (SPEC_FREQS >= 60) & (SPEC_FREQS <= 120)
    m_th_pac = (F_PHA >= 6) & (F_PHA <= 10)
    m_sg_pac = (F_AMP >= 30) & (F_AMP <= 48)
    m_mg_pac = (F_AMP >= 60) & (F_AMP <= 120)

    print("\n=== GRAND-AVERAGE SUMMARY (Session A running >5 cm/s, animal-weighted) ===")
    for lay in ("SR", "PY"):
        print(f"\n--- {lay} ---")
        for grp in ("Control", "Exp"):
            sp = results[f"{lay}_{grp}_spec"]
            plv = results[f"{lay}_{grp}_plv"]
            mi = results[f"{lay}_{grp}_mi"]
            sg_mod = np.nanmax(sp[m_sg], axis=1) - np.nanmin(sp[m_sg], axis=1)
            mg_mod = np.nanmax(sp[m_mg], axis=1) - np.nanmin(sp[m_mg], axis=1)
            print(f"  {grp:7s} SPEC | slow-g [30-48]: min={np.nanmin(sp[m_sg]):.3f} max={np.nanmax(sp[m_sg]):.3f} mean_mod={np.nanmean(sg_mod):.3f} | mid-g [60-120]: min={np.nanmin(sp[m_mg]):.3f} max={np.nanmax(sp[m_mg]):.3f} mean_mod={np.nanmean(mg_mod):.3f}")
            print(f"  {grp:7s} PLV  | slow-g [30-48]: mean={np.nanmean(plv[np.ix_(m_sg_pac, m_th_pac)]):.4f} max={np.nanmax(plv[np.ix_(m_sg_pac, m_th_pac)]):.4f} | mid-g [60-120]: mean={np.nanmean(plv[np.ix_(m_mg_pac, m_th_pac)]):.4f} max={np.nanmax(plv[np.ix_(m_mg_pac, m_th_pac)]):.4f}")
            print(f"  {grp:7s} MI   | slow-g [30-48]: mean={np.nanmean(mi[np.ix_(m_sg_pac, m_th_pac)]):.5f} max={np.nanmax(mi[np.ix_(m_sg_pac, m_th_pac)]):.5f} | mid-g [60-120]: mean={np.nanmean(mi[np.ix_(m_mg_pac, m_th_pac)]):.5f} max={np.nanmax(mi[np.ix_(m_mg_pac, m_th_pac)]):.5f}")


# ================================================================================================
# sr_gamma_on_py_theta
# ================================================================================================
"""Stratum-radiatum gamma against the pyramidal-layer theta phase of the same shank (Fig 3, lower
halves of panels E, F, I, J).

As ``cr_ca1_analysis.lfp.run_theta_cycle_grand_average``, with the power and the amplitude taken from the
stratum-radiatum LFP and the theta cycles and the phase from a pyramidal-layer LFP of the same
recording: the pyramidal-layer channel with the largest correlation with the stratum-radiatum channel
over the first 20,000 running samples. Phase 0 is the pyramidal-layer theta peak. Only the
phase-locking value is computed, not the modulation index.

Reads   tables/lfp_with_gamma_event_coupling.pkl
        fig3_grand_avg_sessionA.npz in the output folder
Writes  the same .npz file with the keys ``SR_PYth_*`` added; the keys already in it are kept

Run:  python -m cr_ca1_analysis.lfp sr_gamma_on_py_theta
"""
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
from scipy.fft import fft, ifft, next_fast_len
from scipy.signal import butter, sosfiltfilt, argrelextrema, hilbert, decimate
import pynapple as nap







def compute_sr_on_py_theta(job):
    """Amplitude/power from SR signal; theta cycle & phase strictly from matched same-shank PY signal."""
    grp, aid, rec_idx, sr_raw, py_raw = job
    n_min = min(len(sr_raw), len(py_raw))
    if n_min < int(FS * 5):
        return (grp, aid, rec_idx, None, None, np.nan)
    sr_raw = sr_raw[:n_min]
    py_raw = py_raw[:n_min]

    sig_sr = decimate(sr_raw.astype(np.float64), DECIM, zero_phase=True).astype(np.float32)
    sig_py = decimate(py_raw.astype(np.float64), DECIM, zero_phase=True).astype(np.float32)
    sig_sr = (sig_sr - sig_sr.mean()) / (sig_sr.std() + 1e-8)
    sig_py = (sig_py - sig_py.mean()) / (sig_py.std() + 1e-8)

    N = len(sig_sr)
    N_fft = next_fast_len(N)
    freqs_fft = np.fft.fftfreq(N_fft, d=1.0 / FS_D).astype(np.float32)
    pos_f = freqs_fft > 0
    f_pos = freqs_fft[pos_f]
    X_sr_fft = fft(sig_sr, n=N_fft).astype(np.complex64)
    X_sr_pos = X_sr_fft[pos_f]

    # --- 1. PY theta cycles & PY theta phase (0 deg = PY peak, +/-180 deg = PY trough) ---
    sos = butter(4, [6.0 / (0.5 * FS_D), 12.0 / (0.5 * FS_D)], btype='band', output='sos')
    theta_py = sosfiltfilt(sos, sig_py.astype(np.float64))
    theta_sr = sosfiltfilt(sos, sig_sr.astype(np.float64))
    # Measure exact SR-vs-PY theta phase shift for diagnostic verification!
    ph_py = np.angle(hilbert(theta_py))
    ph_sr = np.angle(hilbert(theta_sr))
    phase_shift_deg = float(np.rad2deg(np.angle(np.mean(np.exp(1j * (ph_sr - ph_py))))))

    minima_idx = argrelextrema(theta_py, np.less)[0]
    cycle_pairs = [
        (minima_idx[i], minima_idx[i + 1])
        for i in range(len(minima_idx) - 1)
        if 80.0 <= (minima_idx[i + 1] - minima_idx[i]) / FS_D * 1000.0 <= 170.0
    ]
    if len(cycle_pairs) < 20:
        return (grp, aid, rec_idx, None, None, phase_shift_deg)

    mean_trough = np.angle(np.mean(np.exp(1j * ph_py[minima_idx])))
    aligned_phase = (ph_py - mean_trough + np.pi) % (2.0 * np.pi)

    in_cycle = np.zeros(N, dtype=bool)
    for st, en in cycle_pairs:
        in_cycle[st:en] = True
    vidx = np.where(in_cycle)[0]
    if len(vidx) < 300:
        return (grp, aid, rec_idx, None, None, phase_shift_deg)
    b_edges = np.linspace(0.0, 2.0 * np.pi, NUM_PHASE_BINS + 1)
    b_idx = np.clip(np.digitize(aligned_phase[vidx], b_edges) - 1, 0, NUM_PHASE_BINS - 1)
    counts = np.bincount(b_idx, minlength=NUM_PHASE_BINS).astype(np.float64)
    if np.any(counts == 0):
        return (grp, aid, rec_idx, None, None, phase_shift_deg)

    spec = np.full((len(SPEC_FREQS), NUM_PHASE_BINS), np.nan, dtype=np.float32)
    for fi, f0 in enumerate(SPEC_FREQS):
        if NOTCH_SPEC[fi]:
            continue
        sf = f0 / 7.0
        buf = np.zeros(N_fft, dtype=np.complex64)
        buf[pos_f] = X_sr_pos * (2.0 * np.exp(-0.5 * ((f_pos - f0) / sf) ** 2))
        an = ifft(buf)[:N]
        pwr = (an.real * an.real + an.imag * an.imag).astype(np.float64)
        p_sum = np.bincount(b_idx, weights=pwr[vidx], minlength=NUM_PHASE_BINS)
        avg_p = p_sum / counts
        spec[fi] = (avg_p / avg_p.mean()).astype(np.float32)

    # --- 2. Cross-layer PAC PLV: phase from PY, amplitude from SR ---
    N_env = N // SUB
    N_env_fft = next_fast_len(N_env)
    f_env_fft = np.fft.fftfreq(N_env_fft, d=1.0 / FS_ENV).astype(np.float32)
    pos_env = f_env_fft > 0
    f_env_pos = f_env_fft[pos_env]

    sig_py_low = decimate(sig_py.astype(np.float64), SUB, zero_phase=True)[:N_env].astype(np.float32)
    X_py_low_fft = fft(sig_py_low, n=N_env_fft).astype(np.complex64)

    sf_p = np.float32(0.65)
    W_pos = (2.0 * np.exp(-0.5 * ((f_env_pos[None, :] - F_PHA[:, None]) / sf_p) ** 2)).astype(np.float32)
    P_buf = np.zeros((len(F_PHA), N_env_fft), dtype=np.complex64)
    P_buf[:, pos_env] = W_pos * X_py_low_fft[None, pos_env]
    an_p = ifft(P_buf, axis=1)[:, :N_env]
    phi_unit = np.exp(-1j * np.angle(an_p)).astype(np.complex64)

    plv = np.full((len(F_AMP), len(F_PHA)), np.nan, dtype=np.float32)
    sf_a = np.float32(10.0 / 2.355)
    E_buf = np.zeros((len(F_PHA), N_env_fft), dtype=np.complex64)
    for ai, fa in enumerate(F_AMP):
        if NOTCH_AMP[ai]:
            continue
        buf = np.zeros(N_fft, dtype=np.complex64)
        buf[pos_f] = X_sr_pos * (2.0 * np.exp(-0.5 * ((f_pos - fa) / sf_a) ** 2))
        an_a = ifft(buf)[:N]
        env = np.hypot(an_a.real, an_a.imag)
        env_pos = env[:N_env * SUB].reshape(N_env, SUB).mean(axis=1)
        env_zm = env_pos - env_pos.mean()
        E_fft = fft(env_zm, n=N_env_fft).astype(np.complex64)

        E_buf.fill(0)
        E_buf[:, pos_env] = W_pos * E_fft[None, pos_env]
        an_e = ifft(E_buf, axis=1)[:, :N_env]
        e_unit = an_e / (np.abs(an_e) + 1e-12)
        plv[ai] = np.abs(np.mean(e_unit * phi_unit, axis=1)).astype(np.float32)

    return (grp, aid, rec_idx, spec, plv, phase_shift_deg)


def run_sr_gamma_on_py_theta():
    warnings.filterwarnings("ignore")
    t0 = time.time()
    n_workers = os.cpu_count() or 8
    df1 = pd.read_pickle(paths.project("tables/lfp_with_gamma_event_coupling.pkl"))
    dfA = df1[df1["session_id"].apply(lambda s: s.split("_")[3] == "A")].reset_index(drop=True)

    jobs = []
    match_corrs = []
    for rec_idx, row in dfA.iterrows():
        aid = str(row["animal_id"])
        grp = "Control" if aid in CONTROL_IDS else ("Exp" if aid in EXP_IDS else None)
        if grp is None:
            continue
        sr_list = row["lfp_sr"]
        py_list = row["lfp_py"]
        if not isinstance(sr_list, (list, np.ndarray)) or len(sr_list) == 0:
            continue
        if not isinstance(py_list, (list, np.ndarray)) or len(py_list) == 0:
            continue
        starts, stops = find_run_indices(row["smoothed_speed"], threshold=0.05)
        if len(starts) == 0:
            continue
        t_st = row["time_stemp"]
        run_ep = nap.IntervalSet(start=t_st[starts], end=t_st[stops], time_units="s")

        py_sigs = [np.asarray(tsd.restrict(run_ep).values, dtype=np.float32).flatten() for tsd in py_list]
        for sr_tsd in sr_list:
            sr_sig = np.asarray(sr_tsd.restrict(run_ep).values, dtype=np.float32).flatten()
            if len(sr_sig) < int(FS * 5):
                continue
            # Match exact same shank's PY channel via maximum correlation on first 20k running samples
            best_k, best_r = 0, -2.0
            n_chk = min(20000, len(sr_sig))
            s0 = sr_sig[:n_chk] - sr_sig[:n_chk].mean()
            s0_n = np.linalg.norm(s0) + 1e-8
            for k, ps in enumerate(py_sigs):
                if len(ps) < n_chk:
                    continue
                p0 = ps[:n_chk] - ps[:n_chk].mean()
                r = float(np.dot(s0, p0) / (s0_n * (np.linalg.norm(p0) + 1e-8)))
                if r > best_r:
                    best_r, best_k = r, k
            match_corrs.append(best_r)
            jobs.append((grp, aid, rec_idx, sr_sig, py_sigs[best_k]))

    print(f"Prepared {len(jobs)} SR-on-PY-theta shank jobs (median same-shank r={np.median(match_corrs):.3f}, min={np.min(match_corrs):.3f}) in {time.time()-t0:.1f}s", flush=True)
    t_run = time.time()
    rec_store = {}
    shifts = []
    done = 0
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(compute_sr_on_py_theta, j) for j in jobs]
        for fut in as_completed(futs):
            grp, aid, rec_idx, sp, plv, sh_deg = fut.result()
            done += 1
            if not np.isnan(sh_deg):
                shifts.append(sh_deg)
            if sp is not None:
                rec_store.setdefault((grp, aid, rec_idx), []).append((sp, plv))
            if done % 20 == 0 or done == len(jobs):
                print(f"  Completed {done}/{len(jobs)} SR shanks ({time.time()-t_run:.1f}s)", flush=True)

    print(f"Measured SR-minus-PY theta phase shift across {len(shifts)} shanks: median={np.median(shifts):+.1f} deg, IQR=[{np.percentile(shifts,25):+.1f}, {np.percentile(shifts,75):+.1f}] deg", flush=True)

    # Load existing npz and add SR_PYth_* arrays
    npz_path = paths.output("fig3_grand_avg_sessionA.npz")
    existing = dict(np.load(npz_path))

    for grp in ("Control", "Exp"):
        per_animal = {}
        n_rec = 0
        for (g, aid, ridx), items_list in rec_store.items():
            if g == grp:
                n_rec += 1
                sp_m  = np.nanmean([x[0] for x in items_list], axis=0)
                plv_m = np.nanmean([x[1] for x in items_list], axis=0)
                per_animal.setdefault(aid, []).append((sp_m, plv_m))
        a_ids = sorted(per_animal.keys())
        a_specs = [np.nanmean([x[0] for x in per_animal[a]], axis=0) for a in a_ids]
        a_plvs  = [np.nanmean([x[1] for x in per_animal[a]], axis=0) for a in a_ids]
        existing[f"SR_PYth_{grp}_spec_animals"] = np.stack(a_specs, axis=0)
        existing[f"SR_PYth_{grp}_plv_animals"]  = np.stack(a_plvs, axis=0)
        existing[f"SR_PYth_{grp}_spec"] = np.nanmean(a_specs, axis=0)
        existing[f"SR_PYth_{grp}_plv"]  = np.nanmean(a_plvs, axis=0)
        print(f"[SR_on_PYtheta | {grp}] {n_rec} rec / {len(a_ids)} mice")

    np.savez(npz_path, **existing)
    print(f"Updated {npz_path} in {time.time()-t0:.1f}s total!", flush=True)

    # Report exact preferred PY-theta phases for PY mid-gamma vs SR slow-gamma!
    sf = existing["spec_freqs"]
    bc = np.linspace(10, 350, 18)
    ang = np.deg2rad(bc)
    print("\n=== UNIFIED PY-THETA CLOCK PREFERRED PHASES (0 deg = PY peak, +90 = descending, 180 = trough) ===")
    for name, arr, lo, hi in [
        ("PY Mid-g (60-120) Control", existing["PY_Control_spec"], 60, 120),
        ("PY Mid-g (60-120) Exp    ", existing["PY_Exp_spec"],     60, 120),
        ("SR Slow-g (30-46) Control", existing["SR_PYth_Control_spec"], 30, 46),
        ("SR Slow-g (30-46) Exp    ", existing["SR_PYth_Exp_spec"],     30, 46),
    ]:
        m = (sf >= lo) & (sf <= hi)
        prof = np.nanmean(arr[m], axis=0)
        cmean = np.rad2deg(np.angle(np.sum((prof - prof.min()) * np.exp(1j * ang)))) % 360
        mod = np.nanmean(np.nanmax(arr[m], axis=1) - np.nanmin(arr[m], axis=1))
        print(f"  {name}: peak_bin={bc[np.argmax(prof)]:5.1f} deg | circ_mean={cmean:5.1f} deg | mean_mod={mod:.3f} | min={np.nanmin(arr[m]):.3f} max={np.nanmax(arr[m]):.3f}")

    m_th = (F_PHA >= 6) & (F_PHA <= 10)
    m_sg = (F_AMP >= 30) & (F_AMP <= 46)
    for grp in ("Control", "Exp"):
        plv = existing[f"SR_PYth_{grp}_plv"]
        print(f"  SR_on_PYth PLV {grp:7s} slow-g [30-46]: mean={np.nanmean(plv[np.ix_(m_sg, m_th)]):.4f} max={np.nanmax(plv[np.ix_(m_sg, m_th)]):.4f}")


STEPS = ("lfp", "gamma_bands_session_a", "gamma_table_session_a", "theta_cycle_grand_average", "sr_gamma_on_py_theta")


if __name__ == "__main__":
    from cr_ca1_analysis import command_line

    raise SystemExit(command_line("lfp"))
