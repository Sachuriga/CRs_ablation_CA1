"""From the NWB files of session A to the tables that the figure modules read.

Parts of this module, in this order:

    stages                                functions, one per stage
    pipeline                              step pipeline

The pipeline runs the analysis steps of the other modules for every session A recording
(``<animal>_<date>_<time>_A_phy_k_manual.nwb``) of one folder. It reads the units, the tracking and
the LFP from the NWB files, opens them read-only and writes only tables.

Stages (``--list`` prints what each reads and writes):

     1  unit_tables      one unit table per session, from the units of the NWB file
     2  ripple_channel   channel with the strongest ripples on each shank during immobility
     3  depth            depth of each unit relative to that channel; deep and superficial
     4  cell_types       autocorrelogram fits and cell types; the functional-properties table
     5  place_cells      spatial measures and the shuffling test
     6  speed_scores     speed score of each unit and its shuffles
     7  pycirc           the table that Fig 4 reads, and its rate-map images
     8  infield          in-field and out-of-field firing rates
     9  lfp              band power, gamma events and theta-gamma coupling per session
    10  locomotion       speed, distance and occupancy per session

Reads   the NWB files of ``--nwb-dir`` (default ``<data_root>/nwb``). Each needs
        - the units with ``spike_times``, ``unit_name``, ``x``, ``y`` and the quality and waveform
          metrics, and the ``matlab_*`` columns (``REQUIRED_UNIT_COLUMNS``); where a file has no
          ``matlab_*`` column they are read from the CSV file of the same name next to it;
        - the tracking ``XY_mid_brain`` and ``Mid_brain_cords``;
        - the LFP ``lfp_raw`` of all channels of the probe and its times ``lfp_times``.
Writes  in the project folder:
        file_with_table/<animal>_<date>_<time>_units_table_withDLC.pkl      stage 1
        file_with_table/ripple_ch/<animal>_<date>_A_units_table_withDLC.pkl stages 2-5
        tables/4depth.pkl                                                   stage 4
        tables/functional_properties_with_python_measurements.pkl           stages 4 and 6
        tables/functional_properties_with_python_measurements_with_stability.pkl   stage 5
        tables/functional_properties_with_python_measurements_pycirc.pkl           stage 7
        tables/functional_properties_with_python_measurements_pycirc_infield.pkl   stage 8
        tables/lfp_with_gamma_event_coupling.pkl                            stage 9
        tables/speed_analysis_results.pkl                                   stage 10
        and in the output folder ``Results/rate map histogram/<group>/<layer>/jet/<n>.png`` (stage 7).

What differs from the steps that the stages are taken from:

- The LFP is the ``lfp_raw`` of the NWB file, which the published files hold at 1000 Hz. The
  steps read ``lfp_zscore.npy`` of the recording folder: the wide-band signal with the bad
  channels interpolated, a 50 Hz notch and a 1-500 Hz band-pass, resampled to 1250 Hz. Here
  ``lfp_raw`` is resampled to 1250 Hz and then filtered with the same notch and band-pass
  (``read_lfp``). The list of bad channels is not in the NWB file: a channel is treated as bad
  in stages 2 and 9 only when ``<name of the NWB file>_bad_channels.npy`` lies next to the NWB
  file (``read_bad_channels``), and no channel is interpolated.
- The pyramidal cells that give the channels of stage 9, and the reference of ``addjust y`` and
  ``addjust y median`` in stages 3 and 4, are those of ``buzaki_py_cell_type``. The steps used the
  column ``cell_type`` of a clustering of all units of all sessions, which cannot be computed for
  a part of the recordings.
- ``4depth.pkl`` holds pyramidal cells only and is therefore written by stage 4, after the
  classification; stage 3 writes the depth columns of the per-session tables.
- Stage 5 takes the running epochs from the unsmoothed speed, and for ``stability_ma`` from the
  smoothed speed with rate maps smoothed by 0.1. With these the measures of the paper's table are
  reproduced; ``spatial.run_functional_place_cells`` takes the smoothed speed and a smoothing of
  0.05 for all of them, which gives other values.
- Stage 6 writes ``speed_scores`` and ``shuffle_speed_scores`` in the row of their unit. In
  ``cell_types.run_speed_scores`` the two columns follow the order of the units in the NWB file,
  which is not the order of the rows of the table.
- Stage 7 writes the table without the theta-phase columns of
  ``place_fields.run_phase_precession_bandpass_extended``; no figure or later step reads them.
- Columns of the paper's tables that no step of this repository computes are absent
  (``connectivity``, ``connection_pairs``, ``location_cell_type``, ``unique_unit_id``), and so
  are ``waveform`` and ``assy``: the NWB files hold no mean waveform of the units.

Run:  python -m cr_ca1_analysis.pipeline [--nwb-dir DIR] [--from N] [--to N] [--list]
                                         [--sessions NAME ...] [--shuffles 1000] [--seed N]

A stage reads the files of the stages before it and can be run alone (``--from N --to N``); after
a stage is run again, the stages after it have to be run again as well.
"""
import os
import sys
import time

from cr_ca1_analysis import paths

# number, name, reads, writes
STAGES = (
    (1, "unit_tables",
     "NWB files: units",
     "file_with_table/<animal>_<date>_<time>_units_table_withDLC.pkl"),
    (2, "ripple_channel",
     "stage 1 tables; NWB files: XY_mid_brain, lfp_raw, lfp_times",
     "file_with_table/ripple_ch/<animal>_<date>_A_units_table_withDLC.pkl"),
    (3, "depth",
     "file_with_table/ripple_ch/*.pkl",
     "file_with_table/ripple_ch/*.pkl (depth columns, sub_population)"),
    (4, "cell_types",
     "file_with_table/ripple_ch/*.pkl",
     "tables/functional_properties_with_python_measurements.pkl; tables/4depth.pkl; "
     "file_with_table/ripple_ch/*.pkl (good units, cell types)"),
    (5, "place_cells",
     "tables/functional_properties_with_python_measurements.pkl; NWB files: XY_mid_brain",
     "tables/functional_properties_with_python_measurements_with_stability.pkl; "
     "file_with_table/ripple_ch/*.pkl (spatial measures)"),
    (6, "speed_scores",
     "tables/functional_properties_with_python_measurements_with_stability.pkl; NWB files: XY_mid_brain",
     "tables/functional_properties_with_python_measurements.pkl (with the speed columns)"),
    (7, "pycirc",
     "tables/functional_properties_with_python_measurements_with_stability.pkl; NWB files: XY_mid_brain",
     "tables/functional_properties_with_python_measurements_pycirc.pkl; "
     "output: Results/rate map histogram/<group>/<layer>/jet/<n>.png"),
    (8, "infield",
     "tables/functional_properties_with_python_measurements_pycirc.pkl; NWB files: XY_mid_brain",
     "tables/functional_properties_with_python_measurements_pycirc_infield.pkl"),
    (9, "lfp",
     "file_with_table/ripple_ch/*.pkl of stage 4; NWB files: Mid_brain_cords, lfp_raw, lfp_times",
     "tables/lfp_with_gamma_event_coupling.pkl"),
    (10, "locomotion",
     "NWB files: XY_mid_brain",
     "tables/speed_analysis_results.pkl"),
)

SESSION_SUFFIX = "_A_phy_k_manual.nwb"
TABLE = "tables/functional_properties_with_python_measurements"

# Unit columns of the NWB file that the stages read.
REQUIRED_UNIT_COLUMNS = (
    "spike_times", "unit_name", "x", "y", "isi_violations_ratio", "l_ratio", "amplitude_median",
    "peak_to_valley", "firing_range", "matlab_speedScores", "matlab_acg_tau_rise",
    "matlab_acg_tau_rise_1", "matlab_reject_h0", "matlab_test_stat_si", "matlab_maxfsize",
    "matlab_day",
)

# Columns of stage 5, in the order of ``spatial.run_functional_place_cells``.
PLACE_CELL_COLUMNS = (
    "Information_rate", "Information_content_rate", "Sparsity", "Selectivity", "Averate_rate",
    "Information_rate_shuffle", "Information_content_rate_shuffle", "Sparsity_shuffle",
    "Selectivity_shuffle", "Fields_number", "Field_size", "Boarder_score", "Coherence",
    "stability_ma",
)


# ================================================================================================
# stages
# ================================================================================================
def session_files(nwb_dir, names=None):
    """Session A NWB files of ``nwb_dir``, sorted; with ``names``, only those (with or without
    ``.nwb``). Hidden files, such as unfinished downloads, are left out."""
    if not os.path.isdir(nwb_dir):
        raise SystemExit(f"the folder of the NWB files does not exist: {nwb_dir}")
    found = sorted(f for f in os.listdir(nwb_dir)
                   if f.endswith(SESSION_SUFFIX) and not f.startswith("."))
    if names:
        wanted = [n if n.endswith(".nwb") else n + ".nwb" for n in names]
        missing = [n for n in wanted if n not in found]
        if missing:
            raise SystemExit(f"no session A file in {nwb_dir} named: {', '.join(missing)}")
        found = [f for f in found if f in wanted]
    if not found:
        raise SystemExit(f"no file *{SESSION_SUFFIX} in {nwb_dir}")
    return found


def unit_table_file(nwb_file):
    """Path of the unit table of stage 1 for an NWB file name."""
    stem = nwb_file.split(SESSION_SUFFIX)[0]
    return paths.project(f"file_with_table/{stem}_units_table_withDLC.pkl")


def session_table_file(nwb_file):
    """Path of the per-session unit table of stages 2-5 for an NWB file name."""
    animal, day = nwb_file.split("_")[:2]
    return paths.project(f"file_with_table/ripple_ch/{animal}_{day}_A_units_table_withDLC.pkl")


def require(path, stage, written_by):
    """Stop with a message when an input of a stage is missing."""
    if not os.path.exists(path):
        raise SystemExit(f"stage {stage}: missing {path}\n"
                         f"         it is written by {written_by}")
    return path


def read_units(nwb_path):
    """Units of an NWB file as a table (``nwb.units.to_dataframe()``); the file is opened read-only.

    Where the units have no ``matlab_*`` column, the columns of the CSV file of the same name next
    to the NWB file are added as ``matlab_<column>``, one row per unit in the order of the units, as
    ``nwb_conversion.run_append_property2nwb`` adds them to the file.
    """
    import pandas as pd
    from pynwb import NWBHDF5IO

    with NWBHDF5IO(nwb_path, "r") as io:
        nwb = io.read()
        unit_table = nwb.units.to_dataframe()
    if not any(str(c).startswith("matlab_") for c in unit_table.columns):
        csv_path = os.path.splitext(nwb_path)[0] + ".csv"
        if not os.path.exists(csv_path):
            raise SystemExit(f"stage 1: the units of {nwb_path} have no matlab_* columns and "
                             f"there is no {csv_path}")
        properties = pd.read_csv(csv_path)
        if len(properties) != len(unit_table):
            raise SystemExit(f"stage 1: {csv_path} has {len(properties)} rows and {nwb_path} "
                             f"{len(unit_table)} units")
        for col in properties.columns:
            unit_table[f"matlab_{col}"] = properties[col].tolist()
    return unit_table


def read_position(nwb_path, key="XY_mid_brain"):
    """Tracking of an NWB file: the pynapple ``TsdFrame`` ``key`` and the array of
    ``spatial.load_speed_fromNWB`` (time, x, y; positions scaled to 0-1)."""
    import pynapple as nap
    from cr_ca1_analysis.spatial import load_speed_fromNWB

    npdata = nap.load_file(nwb_path)
    position = npdata[key]
    return position, load_speed_fromNWB(position)


def read_lfp(nwb_path, filtered=True):
    """LFP of an NWB file at 1250 Hz: array (samples, channels) and the times in seconds.

    The LFP is ``processing['lfp_raw']['LFP']['lfp_raw']`` and its times are
    ``processing['Behavioral data']['Head(snout2neck)_Direction']['lfp_times']``. The analysis
    steps work at 1250 Hz, the rate of the ``lfp_zscore.npy`` they read, so an LFP stored at
    another rate (1000 Hz in the published files) is resampled to 1250 Hz (polyphase filter) and
    its times are interpolated. With ``filtered`` a 50 Hz notch (Q = 100) and a 1-500 Hz
    Butterworth band-pass of order 5 are then applied forward and backward, the filters that
    ``nwb_conversion.down_sample_lfp_test`` applied for ``lfp_zscore.npy``.
    """
    from fractions import Fraction

    import h5py
    import numpy as np
    from scipy import signal

    fs = 1250
    with h5py.File(nwb_path, "r") as handle:
        series = handle["processing/lfp_raw/LFP/lfp_raw"]
        lfp = series["data"][:]
        rate = float(series["starting_time"].attrs["rate"])
        lfp_times = handle["processing/Behavioral data/Head(snout2neck)_Direction/lfp_times/data"][:]
    lfp_times = np.asarray(lfp_times, dtype=float).ravel()
    if len(lfp_times) != lfp.shape[0]:
        raise SystemExit(f"{nwb_path}: lfp_raw has {lfp.shape[0]} samples and lfp_times {len(lfp_times)}")
    ratio = Fraction(fs / rate).limit_denominator(1000)
    n_out = int(np.ceil(lfp.shape[0] * ratio.numerator / ratio.denominator))
    out = np.empty((n_out, lfp.shape[1]), dtype="float32")
    if filtered:
        b, a = signal.iirnotch(50 / (fs / 2), 100)
        sos = signal.butter(5, [1 / (fs / 2), 500 / (fs / 2)], btype="bandpass", output="sos")
    for channel in range(lfp.shape[1]):
        trace = lfp[:, channel].astype("float64")
        if ratio != 1:
            trace = signal.resample_poly(trace, ratio.numerator, ratio.denominator)
        if filtered:
            trace = signal.sosfiltfilt(sos, signal.filtfilt(b, a, trace))
        out[:, channel] = trace
    if ratio != 1:
        # times of the new samples: interpolated, and continued with the last interval after the
        # last sample of the file
        position = np.arange(n_out) * float(1 / ratio)
        last = len(lfp_times) - 1
        new_times = np.interp(position, np.arange(len(lfp_times)), lfp_times)
        after = position > last
        new_times[after] = lfp_times[last] + (position[after] - last) * (lfp_times[last] - lfp_times[last - 1])
        lfp_times = new_times
    return out, lfp_times


def read_bad_channels(nwb_path):
    """Bad channels of a recording: the integers of ``<name of the NWB file>_bad_channels.npy``
    next to the NWB file (a copy of the ``bad_channels.npy`` of the recording folder), or none
    when there is no such file. The NWB file itself does not name the bad channels."""
    import numpy as np

    file = os.path.splitext(nwb_path)[0] + "_bad_channels.npy"
    if not os.path.exists(file):
        return []
    return [int(c) for c in np.load(file).ravel()]


def stage_unit_tables(nwb_dir, sessions, options):
    """Stage 1: one table per session with the units of the NWB file and their labels
    (``unit_tables.label_units``)."""
    from cr_ca1_analysis.unit_tables import label_units

    os.makedirs(paths.project("file_with_table"), exist_ok=True)
    for nwb_file in sessions:
        unit_table = read_units(os.path.join(nwb_dir, nwb_file))
        missing = [c for c in REQUIRED_UNIT_COLUMNS if c not in unit_table.columns]
        if missing:
            raise SystemExit(f"stage 1: the units of {nwb_file} have no column {', '.join(missing)}\n"
                             "         the matlab_* columns are added to the NWB files by "
                             "cr_ca1_analysis.nwb_conversion append_property2nwb")
        units_df = label_units(unit_table, nwb_file)
        units_df.to_pickle(unit_table_file(nwb_file))
        print(f"  {nwb_file}: {len(units_df)} units, {(units_df['unit_quality'] == 'good').sum()} good")


def stage_ripple_channel(nwb_dir, sessions, options):
    """Stage 2: ripple channel of each shank during immobility
    (``layers.ripple_channels_of_session``)."""
    import pandas as pd
    from cr_ca1_analysis.layers import ripple_channels_of_session

    os.makedirs(paths.project("file_with_table/ripple_ch"), exist_ok=True)
    for nwb_file in sessions:
        df_file = pd.read_pickle(require(unit_table_file(nwb_file), 2, "stage 1"))
        nwb_path = os.path.join(nwb_dir, nwb_file)
        _, pos_cord = read_position(nwb_path)
        lfp, lfp_times = read_lfp(nwb_path)
        bad_channels = read_bad_channels(nwb_path)
        df_file = ripple_channels_of_session(df_file, lfp, lfp_times, pos_cord, bad_channels)
        df_file.to_pickle(session_table_file(nwb_file))
        channels = df_file.dropna(subset=["shank_group"]).groupby("shank_group")["ripple_ch_3std"].first()
        print(f"  {nwb_file}: bad channels {bad_channels}; ripple channel (3 SD) per shank "
              f"{channels.to_dict()}")


def stage_depth(nwb_dir, sessions, options):
    """Stage 3: depth of the units relative to the ripple channel and the deep / superficial
    assignment (``layers.depth_of_units``)."""
    import pandas as pd
    from cr_ca1_analysis.layers import depth_of_units

    for nwb_file in sessions:
        file = require(session_table_file(nwb_file), 3, "stage 2")
        df_unit_table = pd.read_pickle(file).reset_index(drop=True)
        df_unit_table = depth_of_units(df_unit_table, pyramidal_column="buzaki_py_cell_type")
        df_unit_table.to_pickle(file)
        print(f"  {nwb_file}: {df_unit_table['sub_population'].value_counts().to_dict()}")


def stage_cell_types(nwb_dir, sessions, options):
    """Stage 4: cell types of the good units (``cell_types.classify_units``), the
    functional-properties table and ``4depth.pkl`` (``layers.pyramidal_depth_table``)."""
    import pandas as pd
    from cr_ca1_analysis.cell_types import classify_units
    from cr_ca1_analysis.layers import depth_of_units, pyramidal_depth_table

    os.makedirs(paths.project("tables"), exist_ok=True)
    all_dfs = []
    for nwb_file in sessions:
        file = require(session_table_file(nwb_file), 4, "stages 2 and 3")
        df = pd.read_pickle(file)
        if "sub_population" not in df.columns:
            raise SystemExit(f"stage 4: {file} has no depth columns; they are written by stage 3")
        df_good = df[df["unit_quality"] == "good"]
        if df_good.empty:
            print(f"  {nwb_file}: no good unit")
            continue
        df_good = classify_units(df_good).reset_index(drop=True)
        # the depth again: addjust y and addjust y median refer to the pyramidal cells
        df_good = depth_of_units(df_good, pyramidal_column="buzaki_py_cell_type").reset_index(drop=True)
        df_good.to_pickle(file)
        all_dfs.append(df_good)
        print(f"  {nwb_file}: {df_good['buzaki_py_cell_type'].value_counts(dropna=False).to_dict()}")
    if not all_dfs:
        raise SystemExit("stage 4: no session with good units")
    combines = pd.concat(all_dfs, ignore_index=True)
    combines.to_pickle(paths.project(TABLE + ".pkl"))
    depth = pyramidal_depth_table(all_dfs, sessions)
    depth.to_pickle(paths.project("tables/4depth.pkl"))
    print(f"  {len(combines)} good units, {len(depth)} pyramidal cells")


def stage_place_cells(nwb_dir, sessions, options):
    """Stage 5: spatial measures of each unit (``spatial.place_cell_measures``) and the shuffling
    test (``spatial.shuffling_test``).

    The running epochs are those of the paper's table, which differ from those of
    ``spatial.run_functional_place_cells``: speed > 0.05 of the unsmoothed speed
    (``spatial.position_speed``) for all measures and the shuffles, and of the smoothed speed of
    ``pos2speed`` for ``stability_ma``, whose rate maps are smoothed by 0.1
    (``spatial.half_session_stability``).
    """
    import random

    import numpy as np
    import pandas as pd
    import pynapple as nap
    from cr_ca1_analysis.spatial import (half_session_stability, place_cell_measures, pos2speed,
                                         position_speed, running_position, shuffling_test)

    df_loaded = pd.read_pickle(require(paths.project(TABLE + ".pkl"), 5, "stage 4"))
    if options.seed is not None:
        random.seed(options.seed)
    all_tabbles = []
    for nwb_file in sessions:
        df_temp = df_loaded[df_loaded["session_id"] == nwb_file].copy()
        if df_temp.empty:
            continue
        _, position_cord = read_position(os.path.join(nwb_dir, nwb_file))
        raw_pos, combined_array, mask, speeds, smoothed_speed, filtered_speed = pos2speed(
            position_cord[:, 0], position_cord[:, 1], position_cord[:, 2],
            filter_speed=True, min_speed=0.05)
        speed = position_speed(position_cord[:, 0], position_cord[:, 1], position_cord[:, 2])
        run_ep, speed_filtered = running_position(position_cord, speed)
        run_ep_smoothed, smoothed_filtered = running_position(position_cord, smoothed_speed)
        columns = {name: [] for name in PLACE_CELL_COLUMNS}
        started = time.time()
        for i in range(len(df_temp)):
            spikes = nap.Ts(list(df_temp["spike_times"].iloc[i]), time_units="s")
            measures = place_cell_measures(speed_filtered["X"].values, speed_filtered["Y"].values,
                                           speed_filtered.index.values,
                                           spikes.restrict(run_ep).times(),
                                           n_shuffles=options.shuffles)
            measures["stability_ma"] = half_session_stability(
                smoothed_filtered["X"].values, smoothed_filtered["Y"].values,
                smoothed_filtered.index.values, spikes.restrict(run_ep_smoothed).times(),
                smoothing=0.1)
            for name in PLACE_CELL_COLUMNS:
                columns[name].append(measures[name])
        for name in PLACE_CELL_COLUMNS:
            df_temp[name] = pd.Series(columns[name], index=df_temp.index, dtype=object)
        all_tabbles.append(df_temp)
        print(f"  {nwb_file}: {len(df_temp)} units, {time.time() - started:.0f} s")
    final_df = pd.concat(all_tabbles, ignore_index=True)
    final_df["h_0_place_cell"] = shuffling_test(final_df)
    final_df.to_pickle(paths.project(TABLE + "_with_stability.pkl"))

    # the per-session tables, which Fig 4 reads, receive the same columns
    for nwb_file in sessions:
        file = session_table_file(nwb_file)
        rows = final_df[final_df["session_id"] == nwb_file]
        if rows.empty or not os.path.exists(file):
            continue
        table = pd.read_pickle(file)
        if list(table["unit_name"]) != list(rows["unit_name"]):
            raise SystemExit(f"stage 5: the units of {file} are not those of the table of stage 4; "
                             "run stage 4 again")
        for name in PLACE_CELL_COLUMNS + ("h_0_place_cell",):
            table[name] = pd.Series(list(rows[name]), index=table.index, dtype=object)
        table.to_pickle(file)
    print(f"  {int(np.sum(final_df['h_0_place_cell'] == 1))} of {len(final_df)} units pass the "
          f"shuffling test ({options.shuffles} shuffles)")


def stage_speed_scores(nwb_dir, sessions, options):
    """Stage 6: speed score of each unit (``cell_types.speed_score``): with a rate smoothed by
    100 ms and 100 shuffles (``speed_scores``, ``shuffle_speed_scores``) and with a rate smoothed
    by 250 ms (``speed_score``, ``speed_fr``)."""
    import numpy as np
    import pandas as pd
    from scipy import stats
    from cr_ca1_analysis.cell_types import speed_score
    from cr_ca1_analysis.spatial import pos2speed

    table = pd.read_pickle(require(paths.project(TABLE + "_with_stability.pkl"), 6, "stage 5"))
    if options.seed is not None:
        np.random.seed(options.seed)
    columns = {name: [None] * len(table) for name in
               ("speed_scores", "speed_collect", "speed_fr", "shuffle_speed_scores", "speed",
                "speed_t", "speed_score")}
    session_of_row = list(table["session_id"])
    missing = sorted(set(session_of_row) - set(sessions))
    if missing:
        raise SystemExit(f"stage 6: the table holds sessions that are not selected: {', '.join(missing)}")
    for nwb_file in sessions:
        rows = [n for n, name in enumerate(session_of_row) if name == nwb_file]
        if not rows:
            continue
        _, pos_cord = read_position(os.path.join(nwb_dir, nwb_file))
        t = pos_cord[:, 0]
        raw_pos, combined_array, mask, speeds, smoothed_speed, filtered_speed = pos2speed(
            pos_cord[:, 0], pos_cord[:, 1], pos_cord[:, 2], filter_speed=True, min_speed=0.05)
        mode_val = round(stats.mode(np.diff(t), keepdims=True).mode[0], 2)
        for n in rows:
            spike_times = table["spike_times"].iloc[n]
            r, firing_rate, shuffles = speed_score(spike_times, t, smoothed_speed, sigma_ms=100,
                                                   dt=mode_val, n_shuffles=100)
            columns["speed_scores"][n] = r
            columns["shuffle_speed_scores"][n] = shuffles
            columns["speed_collect"][n] = smoothed_speed
            columns["speed_t"][n] = t
            r, firing_rate, _ = speed_score(spike_times, t, smoothed_speed, sigma_ms=250)
            columns["speed_score"][n] = r
            columns["speed_fr"][n] = firing_rate
        print(f"  {nwb_file}: {len(rows)} units")
    for name, values in columns.items():
        if name in ("speed_scores", "speed_score"):
            table[name] = values
        else:
            table[name] = pd.Series(values, index=table.index, dtype=object)
    table = table.reset_index(drop=True)
    table.to_pickle(paths.project(TABLE + ".pkl"))


def stage_pycirc(nwb_dir, sessions, options):
    """Stage 7: the table that Fig 4 reads (``place_fields.remove_duplicate_columns`` of the table
    of stage 5) and the rate-map image of each pyramidal cell (``cell_types.save_rate_map_image``),
    numbered as Fig 4 numbers the cells of a group and layer."""
    import numpy as np
    import pandas as pd
    from cr_ca1_analysis.cell_types import save_rate_map_image
    from cr_ca1_analysis.place_fields import remove_duplicate_columns
    from cr_ca1_analysis.spatial import pos2speed, Speed_filtered_spikes
    from cr_ca1_analysis.unit_tables import ABLATED_ANIMALS, CONTROL_ANIMALS

    table = pd.read_pickle(require(paths.project(TABLE + "_with_stability.pkl"), 7, "stage 5"))
    df_cleaned = remove_duplicate_columns(table)
    df_cleaned.to_pickle(paths.project(TABLE + "_pycirc.pkl"))

    df = df_cleaned[df_cleaned["buzaki_py_cell_type"] == "pyramidal"]
    df = df[df["session"] == "A"]
    positions = {}
    map_color = "jet"
    n_images = 0
    for group, animals in (("control", CONTROL_ANIMALS), ("exp", ABLATED_ANIMALS)):
        group_df = df[df["animal_id"].isin(animals)]
        for sublayer in ("deep", "superficial"):
            layer_df = group_df[group_df["sub_population"] == sublayer].reset_index(drop=True)
            folder = paths.output(f"Results/rate map histogram/{group}/{sublayer}/{map_color}")
            os.makedirs(folder, exist_ok=True)
            for temp_name in np.unique(layer_df["session_id"]) if len(layer_df) else []:
                if temp_name not in sessions:
                    continue
                if temp_name not in positions:
                    _, pos_cord = read_position(os.path.join(nwb_dir, temp_name))
                    raw_pos, combined_array, mask, speeds, smoothed_speed, filtered_speed = pos2speed(
                        pos_cord[:, 0], pos_cord[:, 1], pos_cord[:, 2],
                        filter_speed=True, min_speed=0.05)
                    positions[temp_name] = (pos_cord, combined_array, mask)
                pos_cord, combined_array, mask = positions[temp_name]
                temp_table = layer_df[layer_df["session_id"] == temp_name]
                for i in range(len(temp_table)):
                    spike_times = Speed_filtered_spikes(temp_table["spike_times"].iloc[i],
                                                        pos_cord[:, 0], mask)
                    save_rate_map_image(combined_array, spike_times,
                                        os.path.join(folder, f"{temp_table.index[i]}.png"), map_color)
                    n_images += 1
    print(f"  {len(df_cleaned)} units; {n_images} rate-map images")


def stage_infield(nwb_dir, sessions, options):
    """Stage 8: in-field and out-of-field firing rates
    (``place_fields.run_compute_infield_outfield``)."""
    from cr_ca1_analysis import place_fields

    table_in = require(paths.project(TABLE + "_pycirc.pkl"), 8, "stage 7")
    argv = sys.argv
    sys.argv = [argv[0], "--table-in", table_in,
                "--table-out", paths.project(TABLE + "_pycirc_infield.pkl"), "--nwb-dir", nwb_dir]
    try:
        place_fields.run_compute_infield_outfield()
    finally:
        sys.argv = argv


def stage_lfp(nwb_dir, sessions, options):
    """Stage 9: LFP of the pyramidal layer and of stratum radiatum of each shank
    (``lfp.lfp_of_session``) and its measures (``lfp.lfp_measures_of_session``)."""
    import pandas as pd
    from cr_ca1_analysis.lfp import lfp_measures_of_session, lfp_of_session

    os.makedirs(paths.project("tables"), exist_ok=True)
    all_temp_rows = []
    for nwb_file in sessions:
        file = require(session_table_file(nwb_file), 9, "stages 2-4")
        unit_table = pd.read_pickle(file)
        if "buzaki_py_cell_type" not in unit_table.columns:
            raise SystemExit(f"stage 9: {file} has no cell types; they are written by stage 4")
        nwb_path = os.path.join(nwb_dir, nwb_file)
        forward_ep, _ = read_position(nwb_path, "Mid_brain_cords")
        eeg_raw, lfp_times = read_lfp(nwb_path)
        iteration_df = lfp_of_session(unit_table, eeg_raw, lfp_times, forward_ep,
                                      bad_channels=read_bad_channels(nwb_path),
                                      file=os.path.basename(file),
                                      pyramidal_column="buzaki_py_cell_type")
        del eeg_raw
        if iteration_df is None:
            print(f"  {nwb_file}: no pyramidal-layer or no stratum-radiatum channel, left out")
            continue
        for index, row in iteration_df.iterrows():
            all_temp_rows.append(lfp_measures_of_session(row).to_frame().T)
        print(f"  {nwb_file}: {len(iteration_df['lfp_py'].iloc[0])} pyramidal-layer and "
              f"{len(iteration_df['lfp_sr'].iloc[0])} stratum-radiatum channels")
    if not all_temp_rows:
        raise SystemExit("stage 9: no session with LFP channels")
    combined_temp_nwb = pd.concat(all_temp_rows, ignore_index=True)
    combined_temp_nwb.to_pickle(paths.project("tables/lfp_with_gamma_event_coupling.pkl"))


def stage_locomotion(nwb_dir, sessions, options):
    """Stage 10: locomotion of each session (``behaviour.locomotion_of_session``)."""
    import pandas as pd
    from cr_ca1_analysis.behaviour import locomotion_of_session

    os.makedirs(paths.project("tables"), exist_ok=True)
    results = []
    for nwb_file in sessions:
        _, pos_cord = read_position(os.path.join(nwb_dir, nwb_file))
        result = locomotion_of_session(pos_cord, nwb_file, nwb_file[:5], "A")
        results.append(result)
        print(f"  {nwb_file}: mean speed {result['mean_speed']:.2f} cm/s, "
              f"time in centre {result['time_in_center'] * 100:.1f}%")
    pd.DataFrame(results).to_pickle(paths.project("tables/speed_analysis_results.pkl"))


# ================================================================================================
# pipeline
# ================================================================================================
def run_pipeline():
    import argparse
    import warnings

    parser = argparse.ArgumentParser(
        prog="python -m cr_ca1_analysis.pipeline",
        description="Tables of the figure modules from the session A NWB files.")
    parser.add_argument("--nwb-dir", default=paths.data("nwb"),
                        help="folder of the NWB files (default: <data_root>/nwb)")
    parser.add_argument("--from", dest="first", type=int, default=1, metavar="N",
                        help="first stage to run (default 1)")
    parser.add_argument("--to", dest="last", type=int, default=len(STAGES), metavar="N",
                        help=f"last stage to run (default {len(STAGES)})")
    parser.add_argument("--list", action="store_true",
                        help="print the stages with what they read and write, and stop")
    parser.add_argument("--sessions", nargs="+", metavar="NAME",
                        help="file names of the sessions to process (default: every session A file)")
    parser.add_argument("--shuffles", type=int, default=1000,
                        help="iterations of the shuffling test of stage 5 (default 1000)")
    parser.add_argument("--seed", type=int, default=None,
                        help="seed of the random shifts of stages 5 and 6 (default: not seeded)")
    options = parser.parse_args()

    if options.list:
        for number, name, reads, writes in STAGES:
            print(f"{number:2d}  {name}")
            print(f"      reads   {reads}")
            print(f"      writes  {writes}")
        return
    if not 1 <= options.first <= options.last <= len(STAGES):
        raise SystemExit(f"--from and --to must be stages 1 to {len(STAGES)}, --from not after --to")

    warnings.filterwarnings("ignore")
    sessions = session_files(options.nwb_dir, options.sessions)
    print(f"{len(sessions)} session A recordings in {options.nwb_dir}")
    functions = {
        1: stage_unit_tables, 2: stage_ripple_channel, 3: stage_depth, 4: stage_cell_types,
        5: stage_place_cells, 6: stage_speed_scores, 7: stage_pycirc, 8: stage_infield,
        9: stage_lfp, 10: stage_locomotion,
    }
    for number, name, reads, writes in STAGES:
        if not options.first <= number <= options.last:
            continue
        print(f"stage {number}: {name}", flush=True)
        started = time.time()
        functions[number](options.nwb_dir, sessions, options)
        print(f"stage {number}: {name} done in {time.time() - started:.0f} s", flush=True)


STEPS = ("pipeline",)
# The module has one step: python -m cr_ca1_analysis.pipeline [options] runs it.
DEFAULT_STEP = "pipeline"


if __name__ == "__main__":
    from cr_ca1_analysis import command_line

    raise SystemExit(command_line("pipeline"))
