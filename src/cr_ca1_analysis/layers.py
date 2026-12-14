"""Position of the units in the CA1 layers: ripple detection for the channel of the pyramidal layer, and the deep / superficial assignment.

Parts of this module, in this order:

    ripple functions                      functions
    ripple_detections_non_move            step ripple_detections_non_move
    depth functions                       functions
    deep_superficial                      step deep_superficial

A step is run with ``python -m cr_ca1_analysis.layers <step>``; without a step the steps are listed.
Importing the module runs nothing.
"""
from cr_ca1_analysis import paths


# ================================================================================================
# ripple functions
# ================================================================================================
import numpy as np
import pandas as pd
from scipy.signal import hilbert, butter, filtfilt, find_peaks
from scipy.ndimage import gaussian_filter1d


def probe_table():
    """Channels of the probe (``paths.probe_file()``): one row per channel with ``group_id`` (shank),
    ``channel_id``, ``x`` and ``y``."""
    file_path = paths.probe_file()
    local_vars = {'np': np}
    with open(file_path, 'r') as file:
        exec(file.read(), local_vars)  # Execute the file content with NumPy in scope

    channel_groups = local_vars.get('channel_groups')
    if channel_groups is None:
        raise ValueError(f"'channel_groups' not found in {file_path}")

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
    return pd.DataFrame(data)


def z_score_normalization(data):
    """Z-score each column (channel) of ``data`` in place and return it.

    Same arithmetic as the function of that name in the CNN-ripple source code (``cnn.load_data``),
    which the ripple step used: mean and standard deviation in float64, a standard deviation of 0
    replaced by 1, and the result passed through float16.
    """
    for channel in range(np.shape(data)[1]):
        m = np.mean(data[:, channel], dtype='float64')
        s = np.std(data[:, channel], dtype='float64')
        s = 1 if s == 0 else s
        data[:, channel] = ((data[:, channel] - m) / s).astype('float16')
    return data


def detect_swrs(
    lfp_data,
    electrode_idx,
    sampling_rate,
    ripple_band=(70, 250),
    amplitude_threshold=4,
    min_duration=0.05,
    max_duration=2.0,
    gaussian_std_ms=12.5
):
    """
    Detect sharp wave ripples (SWRs) in LFP data from a single electrode.
    [Docstring unchanged]
    """
    # Extract LFP for the chosen electrode
    lfp = lfp_data[:, electrode_idx]

    # Apply bandpass filter
    nyquist = sampling_rate / 2
    lowcut, highcut = ripple_band
    b, a = butter(4, [lowcut / nyquist, highcut / nyquist], btype='band')
    filtered_lfp = filtfilt(b, a, lfp)

    # Compute amplitude envelope
    amplitude_envelope = np.abs(hilbert(filtered_lfp))

    # Smooth envelope with Gaussian kernel
    gaussian_std_samples = gaussian_std_ms * sampling_rate / 1000
    smoothed_envelope = gaussian_filter1d(amplitude_envelope, sigma=gaussian_std_samples)

    # Calculate detection threshold
    mean_envelope = np.mean(smoothed_envelope)
    std_envelope = np.std(smoothed_envelope)
    threshold = mean_envelope + amplitude_threshold * std_envelope

    # Find peaks above threshold
    peak_indices = find_peaks(smoothed_envelope, height=threshold)[0]

    # Detect SWR events
    swr_events = []
    min_samples = int(min_duration * sampling_rate)
    max_samples = int(max_duration * sampling_rate)

    for peak_idx in peak_indices:
        # Find start of event
        start_idx = peak_idx
        while start_idx > 0 and smoothed_envelope[start_idx] > mean_envelope:
            start_idx -= 1
        if start_idx > 0:
            start_idx += 1

        # Find end of event
        end_idx = peak_idx
        while end_idx < len(smoothed_envelope) - 1 and smoothed_envelope[end_idx] > mean_envelope:
            end_idx += 1
        if end_idx < len(smoothed_envelope) - 1:
            end_idx -= 1

        # Validate event duration
        if min_samples <= (end_idx - start_idx) <= max_samples:
            swr_events.append((start_idx, end_idx, peak_idx))

    return swr_events

def butter_bandpass(lowcut, highcut, fs, order=4):
    """Design a bandpass Butterworth filter."""
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def bandpass_filter(data, lowcut, highcut, fs, order=4):
    """Apply a bandpass filter to the data."""
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    return filtfilt(b, a, data, axis=0)

def find_max_electrode(data, fs, n_electrodes, events):
    """
    Identify the electrode with the largest average ripple power.
    [Docstring unchanged]
    """
    # Filter signal in ripple band
    filtered_data = bandpass_filter(data, 100, 250, fs)
    squared_data = filtered_data ** 2

    # Compute average power across events
    average_powers = np.zeros(n_electrodes)
    times_rip = np.zeros(n_electrodes)
    for start, end, peak in events:
        segment = squared_data[start:peak, :]
        power = np.mean(segment, axis=0)
        average_powers += power
        times_rip += (peak-start)
    average_powers /= len(events)
    # Identify electrode with maximum power
    max_electrode = np.argmax(average_powers)
    print(f"The electrode with the largest average ripple power is {max_electrode}")
    return max_electrode

# New function wrapping the main execution
def process_swr_analysis(data, temp, electrode_idx=0, sampling_rate=1250, n_electrodes=8, amplitude_threshold=2):
    """
    Process LFP data to detect SWRs and find the electrode with maximum ripple power.

    Parameters
    ----------
    data : ndarray
        Normalized LFP data.
    temp : list
        List of electrode indices.
    electrode_idx : int, optional
        Index of the initial electrode for SWR detection (default: 0).
    sampling_rate : float, optional
        Sampling rate in Hz (default: 1250).
    n_electrodes : int, optional
        Number of electrodes (default: 8).

    Returns
    -------
    swr_events : list
        List of detected SWR events.
    max_electrode : int
        Index of the electrode with maximum ripple power.
    """
    lfp_data = data
    fs = sampling_rate

    # Detect SWRs and find max electrode
    swr_events = detect_swrs(lfp_data, electrode_idx, sampling_rate, amplitude_threshold=amplitude_threshold)
    max_electrode = find_max_electrode(data, fs, n_electrodes, swr_events)
    print(f"The max channel is {temp[max_electrode]}")

    return swr_events, max_electrode


def ripple_channels_of_session(df_file, lfp, lfp_times, pos_cord, bad_channels=()):
    """Channel with the strongest ripples on each shank during immobility, for one session.

    The body of the session loop of ``run_ripple_detections_non_move``. On each shank that holds
    units, the 8 channels nearest to the middle channel of the units are taken
    (``get_nearest_8_by_position``), their LFP is restricted to immobility (outside the epochs with
    smoothed speed > 0.05), z-scored, ripples are detected on one of the channels with a threshold of
    2, 3 and 4 SD (``detect_swrs``) and the channel with the largest mean ripple-band power over the
    events is kept (``find_max_electrode``).

    Parameters
    ----------
    df_file : DataFrame, one row per unit, with the column ``ch`` (channel of the unit)
    lfp : array (samples, channels), 1250 Hz
    lfp_times : array (samples,), seconds
    pos_cord : array (frames, 3): time, x, y, as returned by ``spatial.load_speed_fromNWB``
    bad_channels : channels left out

    Returns ``df_file`` with the columns ``ripple_ch``, ``ripple_ch_3std``, ``ripple_ch_4std`` and
    ``shank_group`` (``None`` where the channel of a unit is on no shank with a result).
    """
    import pynapple as nap
    from cr_ca1_analysis.spatial import group_channels_by_group, find_middle_channel_per_group, get_nearest_8_by_position, pos2speed, find_run_indices

    probe_df = probe_table()
    unit_table = pd.DataFrame(df_file)
    channel_list = unit_table['ch'].values

    # Channel grouping and calculations
    grouped_channels = group_channels_by_group(channel_list)
    middle_channels = find_middle_channel_per_group(grouped_channels)
    ## filter speed
    raw_pos,combined_array, mask,speeds,smoothed_speed,filtered_speed = pos2speed(pos_cord[:,0], # times
                                pos_cord[:,1], # x
                                pos_cord[:,2], # y
                                filter_speed=True, 
                                min_speed = 0.1)
    time_stemp = pos_cord[:,0]
    starts,stops = find_run_indices(smoothed_speed, threshold=0.05)
    run_ep = nap.IntervalSet(start=time_stemp[starts], end=time_stemp[stops], time_units='s')
    wake_ep = nap.IntervalSet(start=time_stemp[0], end=time_stemp[-1], time_units='s')
    rest_ep = wake_ep.set_diff(run_ep)

    ripple_channel={}
    ripple_channel_3std={}
    ripple_channel_4std={}
    for group, ch in middle_channels.items():
        temp = probe_df[probe_df['group_id']==group]
        temp_chs = temp.sort_values('y', ascending=False)
        chs = temp_chs['channel_id'].values
        numbers = list(chs)
        target = np.int64(ch)
        bad_channels=list(bad_channels)
        result = get_nearest_8_by_position(numbers, target, bad_channels)

        print(fr"group is {group}, midlle channel is {ch}")
        print(fr"results is {result}")

        temp_lfps = []
        temp = result
        # Extract LFP signals for selected electrodes
        # (the loop variable is the same name as in the step: after the loop ``ch`` is the last of
        # the 8 channels, and that is the channel the ripples are detected on)
        for ch in temp:
            temp_lfp = lfp[:, ch]
            eeg_examples = nap.Tsd(t=lfp_times, d=temp_lfp)
            signal = eeg_examples.restrict(rest_ep).values
            temp_lfps.append(signal)

        # Convert to numpy array and normalize
        raw_lfp = np.array(temp_lfps, dtype='float64').T
        data = z_score_normalization(raw_lfp)
        swr_events, max_electrode = process_swr_analysis(data, temp, electrode_idx=result.index(ch), sampling_rate=1250, n_electrodes=8, amplitude_threshold=2)
        swr_events1, max_electrode1 = process_swr_analysis(data, temp, electrode_idx=result.index(ch), sampling_rate=1250, n_electrodes=8, amplitude_threshold=3)
        swr_events2, max_electrode2 = process_swr_analysis(data, temp, electrode_idx=result.index(ch), sampling_rate=1250, n_electrodes=8, amplitude_threshold=4)
        ripple_channel[group] = temp[max_electrode]
        ripple_channel_3std[group] = temp[max_electrode1]
        ripple_channel_4std[group] = temp[max_electrode2]

    columns = {'ripple_ch': [], 'ripple_ch_3std': [], 'ripple_ch_4std': [], 'shank_group': []}
    for i in range(len(df_file)):
        unit_group = probe_df[probe_df['channel_id']==df_file['ch'].iloc[i]]['group_id']
        try:
            values = (ripple_channel[unit_group.values[0]], ripple_channel_3std[unit_group.values[0]],
                      ripple_channel_4std[unit_group.values[0]], unit_group.values[0])
        except Exception:
            values = (None, None, None, None)
        for name, value in zip(columns, values):
            columns[name].append(value)
    df_file = df_file.copy()
    for name, values in columns.items():
        df_file[name] = pd.Series(values, index=df_file.index, dtype=object)
    return df_file



# ================================================================================================
# ripple_detections_non_move
# ================================================================================================
"""Sharp-wave ripple detection restricted to immobility and the ripple-based channel assignment of units.

Needs the data to run; the data locations are read from `cr_ca1_analysis.paths`.
"""


def run_ripple_detections_non_move():
    # %% [0]
    import sys
    import pandas as pd
    import seaborn as sns
    import matplotlib.pyplot as plt
    import pandas as pd
    import matplotlib.pyplot as plt
    import numpy as np
    from cr_ca1_analysis.spatial import get_pkl_files, group_channels_by_group, find_middle_channel_per_group, map_middle_channels_to_input, get_nearest_8_by_position, load_speed_fromNWB, pos2speed, find_run_indices
    from cr_ca1_analysis.nwb_conversion import down_sample_lfp_test
    import pynapple as nap
    from cnn.load_data import z_score_normalization, downsample_data
    from cnn.utils import smooth2ripple
    from cnn.load_data import generate_overlapping_windows


    file_path = paths.probe_file()
    base_folder = paths.data("Ephys_Recording/CR_CA1")
    base_nwb_fodler  =paths.data("nwb/test4neo")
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
    base_tsne_folder = paths.data("file_with_table")
    pkl_files = get_pkl_files(rf"{base_tsne_folder}")
    base_tsne_ripplemax_folder = paths.data("file_with_table/ripple_ch")
    all_dataframes = []

    overall_error_log=[]
    #for file in pkl_files:
    file=r"65622_2024-04-30_14-59-30_units_table_withDLC.pkl"
    try:
        # Read and process the pickle file
        print(fr"working on this folder {file}")
        df_file = pd.read_pickle(fr"{base_tsne_folder}/{file}")

        unit_table = pd.DataFrame(df_file)


        file_path_nwb = unit_table['session_id'].iloc[0]
        from cr_ca1_analysis.nwb_conversion import down_sample_lfp_test
        animal_id = unit_table['matlab_animal'].iloc[0]
        nwb_file = unit_table['session_id'].iloc[0]
        phy_folder = unit_table['session_id'].iloc[0].split(".nwb")[0]
        os_fodler = unit_table['session_id'].iloc[0].split("_phy_k_manual.nwb")[0]
        temp_folder = paths.temp("temp_lfp")
        path = fr"{base_folder }/{animal_id}/{phy_folder}/"
        raw_path = fr"{base_folder}/{animal_id}/{os_fodler}"
        npdata = nap.load_file(fr"{base_nwb_fodler}/{nwb_file}")
        pos_cord = load_speed_fromNWB(npdata['XY_mid_brain'])

        ## find max
        try:
            lfp = np.load(rf"{base_folder}/{animal_id}/{phy_folder}/lfp_zscore.npy")
            lfp_times = np.load(rf"{base_folder}/{animal_id}/{phy_folder}/lfp_times.npy")
        except Exception as e:
            down_sample_lfp_test(path,raw_path)
            lfp = np.load(rf"{base_folder}/{animal_id}/{phy_folder}/lfp_zscore.npy")
            lfp_times = np.load(rf"{base_folder}/{animal_id}/{phy_folder}/lfp_times.npy")
        try:
            bad_channels = np.load(rf"{base_folder}/{animal_id}/{phy_folder}/bad_channels.npy")
        except Exception as e:
            bad_channels = []
        df_file = ripple_channels_of_session(df_file, lfp, lfp_times, pos_cord, bad_channels)
        df_file.to_pickle(fr"{base_tsne_ripplemax_folder}/{file}")
    except Exception as e:
        overall_error_log.append({file : e})

    # %% [1]
    #### Test function for getting

    import sys
    import pandas as pd
    import seaborn as sns
    import matplotlib.pyplot as plt
    import pandas as pd
    import matplotlib.pyplot as plt
    import numpy as np
    from cr_ca1_analysis.spatial import get_pkl_files, group_channels_by_group, find_middle_channel_per_group, map_middle_channels_to_input, get_nearest_8_by_position, load_speed_fromNWB, pos2speed, find_run_indices
    from cr_ca1_analysis.nwb_conversion import down_sample_lfp_test
    import pynapple as nap
    from cnn.load_data import z_score_normalization, downsample_data
    from cnn.utils import smooth2ripple
    from cnn.load_data import generate_overlapping_windows


    file_path = paths.probe_file()
    base_folder = paths.data("Ephys_Recording/CR_CA1")
    base_nwb_fodler  =paths.data("nwb/test4neo")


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
    pkl_files = get_pkl_files(paths.data("filre_with_table/adjust_y_with _meanVAlue/"))
    base_tsne_folder = paths.data("filre_with_table/adjust_y_with _meanVAlue/")
    base_tsne_ripplemax_folder = paths.data("filre_with_table/adjust_y_with _meanVAlue/clusters_with_tsneLabel/ripple_max")
    all_dataframes = []

    import pandas as pd
    file = r"65165_2023-06-29_A_units_table_withDLC.pkl"
    # Read and process the pickle file
    print(fr"working on this folder {file}")
    df_file = pd.read_pickle(fr"{base_tsne_folder}{file}")

    unit_table = pd.DataFrame(df_file)
    pyramidal_df = unit_table[unit_table['cell_type']=="pyramidal"]

    file_path_nwb = pyramidal_df['session_id'].iloc[0]
    channel_list = pyramidal_df['ch'].values

    # Channel grouping and calculations
    grouped_channels = group_channels_by_group(channel_list)
    middle_channels = find_middle_channel_per_group(grouped_channels)
    output_list = map_middle_channels_to_input(channel_list, middle_channels)
    animal_id = unit_table['matlab_animal'].iloc[0]
    nwb_file = unit_table['session_id'].iloc[0]
    phy_folder = unit_table['session_id'].iloc[0].split(".nwb")[0]
    os_fodler = unit_table['session_id'].iloc[0].split("_phy_k_manual.nwb")[0]
    temp_folder = paths.temp("temp_lfp")
    path = fr"{base_folder }/{animal_id}/{phy_folder}/"
    raw_path = fr"{base_folder}/{animal_id}/{os_fodler}"
    npdata = nap.load_file(fr"{base_nwb_fodler}/{nwb_file}")
    pos_cord = load_speed_fromNWB(npdata['XY_mid_brain'])
    ## filter speed
    raw_pos,combined_array, mask,speeds,smoothed_speed,filtered_speed = pos2speed(pos_cord[:,0], # times
                                pos_cord[:,1], # x
                                pos_cord[:,2], # y
                                filter_speed=True, 
                                min_speed = 0.1)
    time_stemp = pos_cord[:,0]
    starts,stops = find_run_indices(smoothed_speed, threshold=0.05)
    run_ep = nap.IntervalSet(start=time_stemp[starts], end=time_stemp[stops], time_units='s')
    wake_ep = nap.IntervalSet(start=time_stemp[0], end=time_stemp[-1], time_units='s')
    rest_ep = wake_ep.set_diff(run_ep)
    ## find max
    lfp = np.load(rf"{base_folder}/{animal_id}/{phy_folder}/lfp_zscore.npy")
    lfp_times = np.load(rf"{base_folder}/{animal_id}/{phy_folder}/lfp_times.npy")
    try:
        bad_channels = np.load(rf"{base_folder}/{animal_id}/{phy_folder}/bad_channels.npy")
    except Exception as e:
        bad_channels = []
    result_dict={}
    ripple_channel={}
    ripple_channel_3std={}
    ripple_channel_4std={}
    for group, ch in middle_channels.items():
        temp = probe_df[probe_df['group_id']==group]
        temp_chs = temp.sort_values('y', ascending=False)
        chs = temp_chs['channel_id'].values
        # Example usage
        numbers = list(chs)
        target = np.int64(ch)
        bad_channels=list(bad_channels)
        result = get_nearest_8_by_position(numbers, target, bad_channels)

        print(fr"group is {group}, midlle channel is {ch}")
        print(fr"results is {result}")

        # Data preprocessing (unchanged)
        temp_lfps = []
        temp_lfps_times = []
        temp = result
        # Extract LFP signals for selected electrodes
        for ch in temp:
            temp_lfp = lfp[:, ch]
            eeg_examples = nap.Tsd(t=lfp_times, d=temp_lfp, fs=1250)
            signal = eeg_examples.restrict(rest_ep).values
            t = eeg_examples.restrict(rest_ep).index.values
            temp_lfps.append(list(signal))
            temp_lfps_times = list(t)

        # Convert to numpy array and normalize
        raw_lfp = np.array(temp_lfps).T
        data = z_score_normalization(raw_lfp)
        swr_events, max_electrode = process_swr_analysis(data, temp, electrode_idx=result.index(ch), sampling_rate=1250, n_electrodes=8, amplitude_threshold=2)
        swr_events1, max_electrode1 = process_swr_analysis(data, temp, electrode_idx=result.index(ch), sampling_rate=1250, n_electrodes=8, amplitude_threshold=3)
        swr_events2, max_electrode2 = process_swr_analysis(data, temp, electrode_idx=result.index(ch), sampling_rate=1250, n_electrodes=8, amplitude_threshold=4)
        ripple_channel[group] = temp[max_electrode]
        ripple_channel_3std[group] = temp[max_electrode1]
        ripple_channel_4std[group] = temp[max_electrode2]
    df_file['ripple_ch']=None
    df_file['ripple_ch_3std']=None
    df_file['ripple_ch_4std']=None
    df_file['shank_group']=None
    error_log=[]
    for i in range(len(df_file)):
        unit_group = probe_df[probe_df['channel_id']==df_file['ch'].iloc[i]]['group_id']
        try:
            df_file['ripple_ch'].iloc[i] = ripple_channel[unit_group.values[0]]
            df_file['ripple_ch_3std'].iloc[i] = ripple_channel_3std[unit_group.values[0]]
            df_file['ripple_ch_4std'].iloc[i] = ripple_channel_4std[unit_group.values[0]]
            df_file['shank_group'].iloc[i] = unit_group.values[0]
        except Exception as e:
            error_log.append(e)
            continue
    df_file.to_pickle(fr"{base_tsne_ripplemax_folder}/{file}")

    # %% [2]
    import numpy as np
    from scipy.signal import hilbert, butter, filtfilt, find_peaks
    from scipy.ndimage import gaussian_filter1d




    # detect_swrs, find_max_electrode and process_swr_analysis are functions of this module


# ================================================================================================
# depth functions
# ================================================================================================
def depth_of_units(df_unit_table, probe_df=None, pyramidal_column='cell_type'):
    """Depth of the units of one session relative to the ripple channel of their shank.

    The body of the session loop of ``run_deep_superficial``. For each shank: ``addjust y r1``,
    ``addjust y r2`` and ``addjust y r3`` are the ``y`` of a unit minus the ``y`` of the channel in
    ``ripple_ch``, ``ripple_ch_3std`` and again ``ripple_ch_3std``; ``sub_population`` is ``deep``
    where ``addjust y r2`` > 0 and ``superficial`` otherwise; ``addjust y`` and ``addjust y median``
    are ``y`` relative to the mean and the median ``y`` of the units of the shank labelled
    ``pyramidal`` in ``pyramidal_column``, plus 75 (NaN without such units or without the column).

    As in the step, the ripple channels are read from the first unit of the shank and tested for
    truth: on a shank whose ``ripple_ch`` is channel 0 the three depths are ``None`` and
    ``sub_population`` repeats the value of the shank before it in this session (``None`` on the
    first shank).

    ``df_unit_table`` needs a default index (``reset_index(drop=True)``) and the columns ``ch``,
    ``y``, ``ripple_ch`` and ``ripple_ch_3std``. Returns the table, one shank after the other, with
    the column ``group`` (shank) and the columns above.
    """
    if probe_df is None:
        probe_df = probe_table()
    group = []
    for i in range(len(df_unit_table)):
        group.append(probe_df[probe_df['channel_id']==df_unit_table['ch'][i]]['group_id'].values[0])

    df_unit_table['group'] = group
    unique_groups = df_unit_table['group'].unique()  # Re
    df_list = [df_unit_table[df_unit_table['group'] == group].reset_index(drop=True) for group in unique_groups]

    df_list_actual=[]
    yr2 = None
    for i, df in enumerate(df_list):

        if pyramidal_column in df.columns and (df[pyramidal_column]== "pyramidal").any():
            median_value = np.median(df[df[pyramidal_column]== "pyramidal"]['y'])
            mean_value = np.mean(df[df[pyramidal_column]== "pyramidal"]['y'])
        else:
            median_value = np.nan
            mean_value = np.nan
        y_pos=[]
        y_pos_mean=[]
        idx=0
        y_pos_r1 = []
        y_pos_r2 = []
        y_pos_r3 = []
        y_sub=[]
        for i in df['y']:
            if df['ripple_ch'][idx]:
                r1 = df['ripple_ch'][idx]
                r2 = df['ripple_ch_3std'][idx]
                y1 = probe_df[probe_df['channel_id']==r1]['y'].values
                y2 = probe_df[probe_df['channel_id']==r2]['y'].values
                y3 = probe_df[probe_df['channel_id']==r2]['y'].values
                yr1 = i-y1
                yr2 = i-y2
                yr3 = i-y3
                y_pos_r1.append(yr1[0])
                y_pos_r2.append(yr2[0])
                y_pos_r3.append(yr3[0])
            else:
                y_pos_r1.append(None)
                y_pos_r2.append(None)
                y_pos_r3.append(None)

            if yr2 is None:
                y_sub.append(None)
            else:
                y_sub.append('deep' if yr2[0]>0 else 'superficial')
            y_pos.append(i-median_value+75)
            y_pos_mean.append(i-mean_value+75)


            idx += 0
        df['addjust y'] = y_pos_mean
        df['addjust y median'] = y_pos
        df['addjust y r1'] = y_pos_r1
        df['addjust y r2'] = y_pos_r2
        df['addjust y r3'] = y_pos_r3
        df['sub_population'] = y_sub
        df_list_actual.append(df)
    df_list_actual = pd.concat(df_list_actual, axis=0)
    return df_list_actual


def pyramidal_depth_table(tables, names=None):
    """The table ``4depth.pkl``: the pyramidal cells (``buzaki_py_cell_type``) of the per-session
    unit tables, with ``group_ani`` (``control`` or ``exp``, from ``animal_id``), ``depth`` (``deep``
    where ``addjust y r2`` > 0, else ``superficial``) and ``group_depth``.

    ``tables`` are the per-session unit tables; ``names`` their file names, for the messages.
    """
    target_prefixes_control = ['65165', '65091', '63383', '66539', '65622']
    target_prefixes_exp = ['65588', '63385', '66538', '66537', '66922']
    all_dfs = []

    for number, df in enumerate(tables):
        file = names[number] if names is not None else number
        df = df[df['buzaki_py_cell_type'] == "pyramidal"]
        if df.empty:
            print(f"Warning: File {file} has no pyramidal cells")
            continue
        try:
            animal_id = df['animal_id'].iloc[0]
        except KeyError:
            print(f"Warning: File {file} does not have 'animal_id' column")
            continue
        df = df.copy()
        if any(animal_id.startswith(prefix) for prefix in target_prefixes_control):
            df['group_ani'] = 'control'
        elif any(animal_id.startswith(prefix) for prefix in target_prefixes_exp):
            df['group_ani'] = 'exp'
        else:
            print(f"Warning: animal_id {animal_id} does not match any group")
            continue
        all_dfs.append(df)
    combined_df = pd.concat(all_dfs, ignore_index=True)

    y_pos = "addjust y r2"
    combined_df['depth'] = combined_df[y_pos].apply(lambda x: 'deep' if x > 0 else 'superficial')
    combined_df['group_depth'] = combined_df['group_ani'] + '_' + combined_df['depth']
    return combined_df



# ================================================================================================
# deep_superficial
# ================================================================================================
"""Position of units relative to the pyramidal layer and the deep/superficial assignment.

Needs the data to run; the data locations are read from `cr_ca1_analysis.paths`.
"""


def run_deep_superficial():
    # %% [0]
    import pandas as pd
    import numpy as np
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

    import os
    def get_pkl_files(folder_path):
        # List all files in the directory
        all_files = os.listdir(folder_path)
        # Filter files that end with "withDLC.pkl"
        pkl_files = [f for f in all_files if f.endswith("withDLC.pkl")]
        return pkl_files

    # Example usage
    folder_path = paths.data("file_with_table/ripple_ch")  # Replace with your actual folder path
    adjust_path = paths.data("file_with_table/ripple_ch")
    pkl_files = get_pkl_files(folder_path)
    for file in pkl_files:

        df_unit_table = pd.read_pickle(fr'{folder_path}/{file}').reset_index(drop=True)

        df_list_actual = depth_of_units(df_unit_table, probe_df)
        if os.path.exists(fr"{adjust_path}/{file}"):
            os.remove(fr"{adjust_path}/{file}")
        df_list_actual.to_pickle(fr"{adjust_path}/{file}")

    # %% [2]
    import pandas as pd
    base_folder=paths.data("file_with_table/ripple_ch/Functional_connections")
    file=r"63385_2024-07-11_14-42-01_units_table_withDLC.pkl"

    df=pd.read_pickle(fr"{base_folder}/{file}")
    df[['cell_type','buzaki_cell_type','connectivity','connection_pairs']]
    df['connectivity'].iloc[8] = None
    df['connectivity'].iloc[18] = None
    df['connectivity'].iloc[13] = None
    df['connectivity'].iloc[27] = None

    df[['cell_type','buzaki_cell_type','connectivity','connection_pairs']]

    # %% [3]
    df.to_pickle(fr"{base_folder}/{file}")

    # %% [12]
    import os
    import pandas as pd
    from statsmodels.stats.anova import anova_lm
    from statsmodels.stats.multicomp import pairwise_tukeyhsd
    from statsmodels.stats.multitest import multipletests

    folder_path = paths.data("file_with_table/ripple_ch")

    def get_pkl_files(folder_path):
        all_files = os.listdir(folder_path)
        pkl_files = [f for f in all_files if f.endswith("withDLC.pkl")]
        return pkl_files

    target_prefixes_control = ['65165', '65091', '63383', '66539', '65622']
    target_prefixes_exp = ['65588', '63385', '66538', '66537', '66922']

    pkl_files = get_pkl_files(folder_path)
    all_dfs = []

    combined_df = pyramidal_depth_table([pd.read_pickle(os.path.join(folder_path, file)) for file in pkl_files], pkl_files)


    # %% [14]
    combined_df.to_pickle(paths.project("tables/4depth.pkl"))

    # %% [20]
    from probeinterface import get_probe

    # %% [21]
    import pandas as pd
    from scipy import stats

    df_loaded = pd.read_pickle(paths.project('tables/functional_properties_with_python_measurements.pkl'))

    df_loaded['buzaki_cell_type']=None

    for i in range(len(df_loaded)):
        if df_loaded['peak_to_valley'].iloc[i] <= 0.000425:
            df_loaded['buzaki_cell_type'].iloc[i] = "narrow_spike_interneurons"
        elif  (df_loaded['peak_to_valley'].iloc[i] > 0.000425) & (df_loaded['matlab_acg_tau_rise_1'].iloc[i]> 6):
            df_loaded['buzaki_cell_type'].iloc[i] = "wide_spike_interneurons"
        else:
            df_loaded['buzaki_cell_type'].iloc[i] = "pyramidal"

    df_loaded.to_pickle(paths.project('tables/good_units_with_tsnLabels.pkl'))


STEPS = ("ripple_detections_non_move", "deep_superficial")


if __name__ == "__main__":
    from cr_ca1_analysis import command_line

    raise SystemExit(command_line("layers"))
