"""Open-field behaviour: speed, distance and occupancy per session.

Parts of this module, in this order:

    locomotion functions                  functions
    locomotion                            step locomotion

A step is run with ``python -m cr_ca1_analysis.behaviour <step>``; without a step the steps are listed.
Importing the module runs nothing.
"""
from cr_ca1_analysis import paths


# ================================================================================================
# locomotion functions
# ================================================================================================
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter


def locomotion_of_session(pos_cord, filename, animal_id, session):
    """Locomotion measures of one session; the body of the file loop of ``run_locomotion``.

    ``pos_cord`` is the array of ``spatial.load_speed_fromNWB`` (time, x, y; positions scaled to
    0-1). Speeds are those of ``spatial.pos2speed`` (smoothed with a Gaussian of 250 ms), times 50
    for cm/s. The centre is 0.25-0.75 of both axes.

    Returns a dict, the row of the session in ``speed_analysis_results.pkl``: ``filename``,
    ``animal_id``, ``session``, ``filter_speed_in_center`` and ``filter_speed_in_edge`` (mean speed
    in the centre and outside it), ``center_border_ratio``, ``active_times`` (fraction of frames
    with smoothed speed >= 0.05), ``mean_speed``, ``smoothed_speed``, ``time_in_center``,
    ``H_counts_smoothed`` and ``speed_heatmap_smoothed`` (occupancy in percent and mean speed in
    50 x 50 bins, smoothed with a Gaussian of 2 bins), ``x`` and ``y``.
    """
    from cr_ca1_analysis.spatial import pos2speed

    # Process position and speed data
    raw_pos, combined_array, mask, speeds, smoothed_speed, filtered_speed = pos2speed(
        pos_cord[:,0], pos_cord[:,1], pos_cord[:,2],
        filter_speed=True, min_speed=0.05
    )
    combined_array = raw_pos
    combined_array[np.isnan(combined_array)] = 0
    smoothed_speed[np.isnan(smoothed_speed)] = 0

    # Create bins for heatmap
    x_bins = np.linspace(min(combined_array[:,1]), max(combined_array[:,1]), 51)
    y_bins = np.linspace(min(combined_array[:,2]), max(combined_array[:,2]), 51)

    # Calculate speed heatmap
    speed_heatmap = np.zeros((len(x_bins)-1, len(y_bins)-1))
    counts = np.zeros((len(x_bins)-1, len(y_bins)-1))
    counts1 = np.zeros((len(x_bins)-1, len(y_bins)-1))

    for i in range(len(combined_array)):
        x_idx = np.searchsorted(x_bins, combined_array[i,1]) - 1
        y_idx = np.searchsorted(y_bins, combined_array[i,2]) - 1
        if 0 <= x_idx < len(x_bins)-1 and 0 <= y_idx < len(y_bins)-1:
            speed_heatmap[x_idx, y_idx] += smoothed_speed[i]
            counts[x_idx, y_idx] += 100/len(combined_array)
            counts1[x_idx, y_idx] += 1

    # Process heatmaps
    speed_heatmap = np.divide(speed_heatmap, counts1, where=counts!=0) * 50
    speed_heatmap[counts1 == 0] = np.nan
    speed_heatmap_smoothed = gaussian_filter(speed_heatmap, sigma=2)
    H_counts_smoothed = gaussian_filter(counts, sigma=2)

    # Calculate metrics
    active_times = len(smoothed_speed[smoothed_speed>=0.05])/len(smoothed_speed)

    center_x_min, center_x_max = 0.25, 0.75
    center_y_min, center_y_max = 0.25, 0.75

    df = pd.DataFrame({'x': combined_array[:,1], 'y': combined_array[:,2]})
    df['in_center'] = (
        (df['x'] >= center_x_min) & (df['x'] <= center_x_max) & 
        (df['y'] >= center_y_min) & (df['y'] <= center_y_max)
    ).astype(int)

    time_in_center = len(np.where(df['in_center'] == 1)[0])/len(df)
    mean_speed = np.mean(smoothed_speed)*50

    speed_in_center = smoothed_speed[df['in_center'] == 1]
    speed_in_edge = smoothed_speed[df['in_center'] == 0]
    filter_speed_in_center = speed_in_center
    filter_speed_in_edge = speed_in_edge

    center_border_ratio = np.mean(filter_speed_in_center)/np.mean(filter_speed_in_edge)

    # Store results
    return {
        'filename': filename,
        'animal_id': animal_id,
        'session': session,
        'filter_speed_in_center': np.mean(filter_speed_in_center)*50,
        'filter_speed_in_edge': np.mean(filter_speed_in_edge)*50,
        'center_border_ratio': center_border_ratio,
        'active_times': active_times,
        'mean_speed': mean_speed,
        'smoothed_speed': smoothed_speed,
        'time_in_center': time_in_center,
        'H_counts_smoothed': H_counts_smoothed,
        'speed_heatmap_smoothed': speed_heatmap_smoothed,
        'x':df['x'],
        'y':df['y']
    }


# ================================================================================================
# locomotion
# ================================================================================================
"""Locomotion measures per session (speed, distance, centre and border occupancy); builds the speed-analysis table.

Needs the data to run; the data locations are read from `cr_ca1_analysis.paths`.
"""


def run_locomotion():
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
    from scipy.ndimage import gaussian_filter
    from itertools import chain

    # %% [1]
    import numpy as np
    import pandas as pd
    from scipy.ndimage import gaussian_filter
    import os

    # Directory containing NWB files
    folder_path = paths.data("nwb/test4neo/")

    # Lists to store results
    results = []

    # Loop through all .nwb files in the folder
    for filename in os.listdir(folder_path):
        if filename.endswith('.nwb'):
            filepath = os.path.join(folder_path, filename)

            # Extract animal_id and session from filename
            animal_id = filename.split("neo/")[-1][:5] if "neo/" in filename else filename[:5]
            session = filename.split("_phy")[0][-1] if "_phy" in filename else "unknown"

            # try:
                # Load data
            npdata = nap.load_file(filepath)
            pos_cord = load_speed_fromNWB(npdata['XY_mid_brain'])

            result = locomotion_of_session(pos_cord, filename, animal_id, session)
            results.append(result)

            print(f"Processed: {filename}")
            print(f"speed in center: {result['filter_speed_in_center']:.2f} cm/s")
            print(f"speed in border: {result['filter_speed_in_edge']:.2f} cm/s")
            print(f"center/border speed ratio: {result['center_border_ratio']:.2f}")
            print(f"animal is active during: {result['active_times']*100:.2f}% of time")
            print(f"Average speed is: {result['mean_speed']:.2f} cm/s")
            print(f"time in center: {result['time_in_center']*100:.2f}%")
            print("-" * 50)

            #     continue

    # Convert results to DataFrame for easy analysis
    results_df = pd.DataFrame([{
        'filename': r['filename'],
        'animal_id': r['animal_id'],
        'session': r['session'],
        'filter_speed_in_center': r['filter_speed_in_center'],
        'filter_speed_in_edge': r['filter_speed_in_edge'],
        'center_border_ratio': r['center_border_ratio'],
        'active_times': r['active_times'],
        'mean_speed': r['mean_speed'],
        'smoothed_speed':r['smoothed_speed'],
        'time_in_center': r['time_in_center'],
        'H_counts_smoothed': r['H_counts_smoothed'],
        'speed_heatmap_smoothed': r['speed_heatmap_smoothed'],
        'x':r['x'],
        'y':r['y']
    } for r in results])

    # Save results to CSV (optional)
    results_df.to_csv(paths.data('nwb/test4neo/test/speed_analysis_results.csv'), index=False)
    results_df.to_pickle(paths.data('nwb/test4neo/test/speed_analysis_results.pkl'))

    # You can access the heatmaps separately from the results list
    # For example: results[0]['H_counts_smoothed'] for the first file's time heatmap


STEPS = ("locomotion",)


if __name__ == "__main__":
    from cr_ca1_analysis import command_line

    raise SystemExit(command_line("behaviour"))
