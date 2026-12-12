"""From the sorted recordings to NWB files: LFP extraction, tracking, waveforms, quality metrics, export to phy, the NWB file of a session and the properties appended to it.

Parts of this module, in this order:

    load_data                             step load_data
    down_sample                           functions
    extract_lfp                           step extract_lfp
    down_sample_lfp                       step down_sample_lfp
    head_direction                        functions
    Get_positions                         step Get_positions
    get_potential_merge                   step get_potential_merge
    extract_wf                            step extract_wf
    quality_metrix                        step quality_metrix
    add_wfcor                             step add_wfcor
    nwbPHYnOPHYS                          step nwbPHYnOPHYS
    main_create_nwb                       step main_create_nwb
    append_property2nwb                   step append_property2nwb

A step is run with ``python -m cr_ca1_analysis.nwb_conversion <step>``; without a step the steps are listed.
Importing the module runs nothing.
"""
from cr_ca1_analysis import paths


# ================================================================================================
# load_data
# ================================================================================================
import os
def run_load_data() -> object:
    path=" "
    load_data(path)


def load_data(root_folder, file_suffix='_phy_k_manual'):
    """
    List all folder names under the specified root folder, including their absolute paths,
    and files that end with a specific suffix.

    Args:
    - root_folder (str): The path to the root folder from which to list subfolders and specific files.
    - file_suffix (str): The suffix that the files must end with to be included in the list.

    Returns:
    - dict: A dictionary with two keys: 'folders' containing paths to subfolders,
            and 'files' containing paths to files that end with the specified suffix.
    """

    file_paths = []

    # Walk through the directory
    folder_paths = [
        os.path.join(root_folder, name)
        for name in os.listdir(root_folder)
        if os.path.isdir(os.path.join(root_folder, name))
    ]

        # Add files that end with the specified suffix
    for name in folder_paths:
        if name.endswith(file_suffix):
            file_paths.append(os.path.join(root_folder, name))

    print(file_paths)

    return file_paths


# ================================================================================================
# down_sample
# ================================================================================================
import math
import numpy as np

def down_sample(msg_cache,msg_n):
    import math

    inc = len(msg_cache) / msg_n  # Calculate increment ratio
    inc_total = 0
    times = np.empty(msg_n)  # Initialize times dictionary
    n = 0
    
    for i in range(msg_n):
        index = math.floor(inc_total)
        if index < len(msg_cache):  # Check to avoid IndexError
            msg_downsampled = msg_cache[index]
            times[i] = msg_downsampled  # Assign to times array
            inc_total += inc
        else:
            break  # Exit loop if index exceeds msg_cache size

    return times


# ================================================================================================
# extract_lfp
# ================================================================================================
import spikeinterface as si
import spikeinterface.extractors as se
import spikeinterface.postprocessing as post
from spikeinterface.preprocessing import (bandpass_filter,
                                           common_reference,resample)
import spikeinterface.qualitymetrics as sqm
from pathlib import Path
import numpy as np
import probeinterface as pi
import math

def run_extract_lfp():
    print("main")
    file=paths.data('Ephys_Recording/CR_CA1/65409/65409_2023-12-04_15-42-35_A')
    extract_lfp(file)

def extract_lfp(file):
    raw_path=file
    stream_name = 'Record Node 101#OE_FPGA_Acquisition_Board-100.Rhythm Data'
    try:
        recording = se.read_openephys(raw_path, stream_name=stream_name, load_sync_timestamps=True)
    except AssertionError:
        try:
            stream_name = 'Record Node 102#OE_FPGA_Acquisition_Board-101.Rhythm Data'
            recording = se.read_openephys(raw_path, stream_name=stream_name, load_sync_timestamps=True)
        except AssertionError:
            stream_name = 'Record Node 101#Acquisition_Board-100.Rhythm Data'
            recording = se.read_openephys(raw_path, stream_name=stream_name, load_sync_timestamps=True)

    manufacturer = 'cambridgeneurotech'
    probe_name = 'ASSY-236-F'
    probe = pi.get_probe(manufacturer, probe_name)
    print(probe)
    # map channels to device indices
    mapping_to_device = [
        # connector J2 TOP
        41, 39, 38, 37, 35, 34, 33, 32, 29, 30, 28, 26, 25, 24, 22, 20,
        46, 45, 44, 43, 42, 40, 36, 31, 27, 23, 21, 18, 19, 17, 16, 14,
        # connector J1 BOTTOM
        55, 53, 54, 52, 51, 50, 49, 48, 47, 15, 13, 12, 11, 9, 10, 8,
        63, 62, 61, 60, 59, 58, 57, 56, 7, 6, 5, 4, 3, 2, 1, 0
    ]

    probe.set_device_channel_indices(mapping_to_device)
    probe.to_dataframe(complete=True).loc[:, ["contact_ids", "shank_ids", "device_channel_indices"]]
    probegroup = pi.ProbeGroup()
    probegroup.add_probe(probe)

    pi.write_prb(f"{probe_name}.prb", probegroup, group_mode="by_shank")

    rec = bandpass_filter(recording, freq_min=1, freq_max=475, dtype='int16')
    rec_car = common_reference(rec, reference='global', operator='average', dtype='int16')
    lfp = resample(rec, 1000, margin_ms=100.0)
    lfp_car = resample(rec_car, 1000, margin_ms=100.0)
    lfp_times = down_sample(recording.get_times(),lfp.get_num_samples())

    lfp= lfp.set_probe(probe, group_mode="by_shank")
    lfp_car= lfp_car.set_probe(probe, group_mode="by_shank")
    path_iron = Path(paths.data('Ephys_Recording/CR_CA1/65409/65409_2023-12-04_15-42-35_A_phy_k_manual'))

    np.save(path_iron / 'lfp_times.npy', lfp_times)
    lfp1 = lfp.get_traces()
    np.save(path_iron / 'lfp.npy', lfp1) # type: ignore
    lfp1_car = lfp_car.get_traces()
    np.save(path_iron / 'lfp_car.npy', lfp1_car) # type: ignore


# ================================================================================================
# down_sample_lfp
# ================================================================================================
import sys

import spikeinterface.extractors as se
from spikeinterface.preprocessing import (bandpass_filter,
                                           common_reference,resample,notch_filter,zscore,interpolate_bad_channels)
from pathlib import Path
import numpy as np
import probeinterface as pi
from pathlib import Path
from pynwb import NWBHDF5IO
from pynwb import NWBHDF5IO
import numpy as np
from pynwb.ecephys import LFP, ElectricalSeries
import numpy as np
import pandas as pd
import spikeinterface.preprocessing as spre
import spikeinterface as si
from spikeinterface.extractors.neoextractors.openephys import OpenEphysBinaryRecordingExtractor
from spikeinterface.preprocessing import (bandpass_filter,
                                           common_reference,
                                           whiten)
import spikeinterface.exporters as sex
temp_folder=paths.temp("temp_lfp")
def run_down_sample_lfp():
    print(run_down_sample_lfp)

def down_sample_lfp(file_path,raw_path):
    GLOBAL_KWARGS = dict(n_jobs=12, total_memory="64G", progress_bar=True, mp_context= "spawn", chunk_size=5000, chunk_duration="1s")
    si.set_global_job_kwargs(**GLOBAL_KWARGS)
    stream_name  = OpenEphysBinaryRecordingExtractor(raw_path,stream_id='0').get_streams(raw_path)[0][0]
    print(fr"Merging step_Before mannual search the stream_name. Auto search result is {stream_name}")
    record_node = stream_name.split("#")[0]
    print(fr"LFP downsampling steps. Auto search result is {stream_name}")
    try:
        recordingo = se.read_openephys(raw_path, stream_name=stream_name, load_sync_timestamps=True)
    except AssertionError:
        try:
            stream_name = 'Record Node 102#OE_FPGA_Acquisition_Board-101.Rhythm Data'
            recordingo = se.read_openephys(raw_path, stream_name=stream_name, load_sync_timestamps=True)
        except AssertionError:
            try:
                stream_name = 'Record Node 102#OE_FPGA_Acquisition_Board-117.Rhythm Data'
                recordingo = se.read_openephys(raw_path, stream_name=stream_name, load_sync_timestamps=True)
            except AssertionError:
                stream_name = 'Record Node 101#Acquisition_Board-100.Rhythm Data'
                recordingo = se.read_openephys(raw_path, stream_name=stream_name, load_sync_timestamps=True)

    manufacturer = 'cambridgeneurotech'
    probe_name = 'ASSY-236-F'
    probe = pi.get_probe(manufacturer, probe_name)
    print(probe)
    # map channels to device indices
    mapping_to_device = [
        # connector J2 TOP
        41, 39, 38, 37, 35, 34, 33, 32, 29, 30, 28, 26, 25, 24, 22, 20,
        46, 45, 44, 43, 42, 40, 36, 31, 27, 23, 21, 18, 19, 17, 16, 14,
        # connector J1 BOTTOM
        55, 53, 54, 52, 51, 50, 49, 48, 47, 15, 13, 12, 11, 9, 10, 8,
        63, 62, 61, 60, 59, 58, 57, 56, 7, 6, 5, 4, 3, 2, 1, 0
    ]

    probe.set_device_channel_indices(mapping_to_device)
    probe.to_dataframe(complete=True).loc[:, ["contact_ids", "shank_ids", "device_channel_indices"]]
    probegroup = pi.ProbeGroup()
    probegroup.add_probe(probe)

    pi.write_prb(f"{probe_name}.prb", probegroup, group_mode="by_shank")
    recording_prb = recordingo.set_probe(probe, group_mode="by_shank")
    recp = bandpass_filter(recording_prb, freq_min=1, freq_max=475)
    bad_channel_ids, channel_labels = spre.detect_bad_channels(recording_prb, 
                                                               method='coherence+psd',
                                                               n_neighbors = 11)
    
    bad_channels=[]
    if any(bad_channel_ids):
        for ch in bad_channel_ids:
            bad_channels.append(np.int64(ch.split("CH")[1])-1)
        path_iron = Path(file_path)
        np.save(path_iron / 'bad_channels.npy', bad_channels) 

    print(rf"bad channels are {bad_channels}")
    print(rf"bad channels labels {channel_labels}")
    
    recording_good_channels_f = recp.remove_channels(bad_channel_ids)
    lfp = resample(recording_prb, resample_rate=1250, margin_ms=100.0)

    lfp_times = down_sample(recordingo.get_times(), lfp.get_num_samples())

    origin = recording_prb.get_property('channel_names')

    new = recording_prb.get_property('channel_names')
    region = []
    for id in new:
        region.append(np.int32(np.where(origin==id)[0])[0])

    path_iron = Path(file_path)
    np_lfp = load_lfp2mem(lfp)
    np.save(path_iron / fr'lfp_raw.npy',  np_lfp.get_traces(return_scaled=True))
    del np_lfp 

    np.save(path_iron / 'lfp_times.npy', lfp_times) # type: ignore
    
    return region

def down_sample_lfp_test(file_path,raw_path):
    GLOBAL_KWARGS = dict(n_jobs=12, total_memory="64G", progress_bar=True, mp_context= "spawn", chunk_size=5000, chunk_duration="1s")
    si.set_global_job_kwargs(**GLOBAL_KWARGS)
    stream_name  = OpenEphysBinaryRecordingExtractor(raw_path,stream_id='0').get_streams(raw_path)[0][0]
    print(fr"Merging step_Before mannual search the stream_name. Auto search result is {stream_name}")
    record_node = stream_name.split("#")[0]
    print(fr"LFP downsampling steps. Auto search result is {stream_name}")
    try:
        recordingo = se.read_openephys(raw_path, stream_name=stream_name, load_sync_timestamps=True)
    except AssertionError:
        try:
            stream_name = 'Record Node 102#OE_FPGA_Acquisition_Board-101.Rhythm Data'
            recordingo = se.read_openephys(raw_path, stream_name=stream_name, load_sync_timestamps=True)
        except AssertionError:
            try:
                stream_name = 'Record Node 102#OE_FPGA_Acquisition_Board-117.Rhythm Data'
                recordingo = se.read_openephys(raw_path, stream_name=stream_name, load_sync_timestamps=True)
            except AssertionError:
                stream_name = 'Record Node 101#Acquisition_Board-100.Rhythm Data'
                recordingo = se.read_openephys(raw_path, stream_name=stream_name, load_sync_timestamps=True)

    manufacturer = 'cambridgeneurotech'
    probe_name = 'ASSY-236-F'
    probe = pi.get_probe(manufacturer, probe_name)
    print(probe)
    # map channels to device indices
    mapping_to_device = [
        # connector J2 TOP
        41, 39, 38, 37, 35, 34, 33, 32, 29, 30, 28, 26, 25, 24, 22, 20,
        46, 45, 44, 43, 42, 40, 36, 31, 27, 23, 21, 18, 19, 17, 16, 14,
        # connector J1 BOTTOM
        55, 53, 54, 52, 51, 50, 49, 48, 47, 15, 13, 12, 11, 9, 10, 8,
        63, 62, 61, 60, 59, 58, 57, 56, 7, 6, 5, 4, 3, 2, 1, 0
    ]

    probe.set_device_channel_indices(mapping_to_device)
    probe.to_dataframe(complete=True).loc[:, ["contact_ids", "shank_ids", "device_channel_indices"]]
    probegroup = pi.ProbeGroup()
    probegroup.add_probe(probe)

    pi.write_prb(f"{probe_name}.prb", probegroup, group_mode="by_shank")

    recording_prb = recordingo.set_probe(probe, group_mode="by_shank")
    bad_channel_ids, channel_labels = spre.detect_bad_channels(recording_prb, 
                                                               method='coherence+psd',
                                                               n_neighbors = 11)
    path_iron = Path(file_path)
    bad_channels=[]
    if any(bad_channel_ids):
        for ch in bad_channel_ids:
            bad_channels.append(np.int64(ch.split("CH")[1])-1)
        path_iron = Path(file_path)
        np.save(path_iron / 'bad_channels.npy', bad_channels) 

    print(rf"bad channels are {bad_channels}")
    print(rf"bad channels labels {channel_labels}")

    
    recording_good_channels_f =  interpolate_bad_channels(recording_prb, bad_channel_ids)
    rec_notch = notch_filter(recording_good_channels_f, freq=50, q=100, margin_ms=5.0, dtype=None)
    recp = bandpass_filter(rec_notch, freq_min=1, freq_max=500)

    lfp = resample(recp, resample_rate=1250, margin_ms=100.0)

    lfp_times = down_sample(recordingo.get_times(), lfp.get_num_samples())
    np.save(path_iron / 'new_channels_name.npy', lfp.get_channel_ids()) 

    print(lfp.get_channel_ids())
    path_iron = Path(file_path)

    np_lfp = load_lfp2mem(lfp)
    np.save(path_iron / fr'lfp_zscore.npy',  np_lfp.get_traces(return_scaled=True))
    del np_lfp 
    lfp_raw =resample(recording_good_channels_f, resample_rate=1250, margin_ms=100.0) 
    np_lfp_raw = load_lfp2mem(lfp_raw)
    np.save(path_iron / fr'lfp_raw.npy', np_lfp_raw .get_traces(return_scaled=True))
    del np_lfp_raw
    np.save(path_iron / 'lfp_times.npy', lfp_times) # type: ignore

    rec = bandpass_filter(recording_prb, freq_min=600, freq_max=8000)
    bad_channel_ids, channel_labels = spre.detect_bad_channels(recording_prb, method='coherence+psd',n_neighbors = 11)
    print(fr"removed {bad_channel_ids}")
    recording_good_ch= rec.remove_channels(bad_channel_ids)

    rec_save = common_reference(recording_good_ch, reference='global', operator='median')
    rec_w = whiten(rec_save, int_scale=200, mode='local', radius_um=100.0)
    memory_size=64
    sorting = se.read_phy(folder_path=file_path, load_all_cluster_properties=True,exclude_cluster_groups = ["noise", "mua"])
    sorting.set_property(key='group', values = sorting.get_property("channel_group"))
    print(f"get times for raw sorts{sorting.get_times()}")
    ## step to analyzer
    GLOBAL_KWARGS = dict(n_jobs=16, total_memory=fr"{memory_size}G", progress_bar=True, mp_context= "spawn", chunk_size=5000, chunk_duration="1s")
    si.set_global_job_kwargs(**GLOBAL_KWARGS)

    analyzer = si.create_sorting_analyzer(sorting=sorting, recording=rec_w, format='memory', folder=fr"{temp_folder}",overwrite=True)
    we1 = analyzer.compute("random_spikes","waveforms")
    we1 = analyzer.compute("noise_levels")
    we1 = analyzer.compute("templates")
    #get potential merging sorting objects
    print("processing potential merge...\n")
    ## Step to creating analyzers
    unit_locations = analyzer.compute(input="unit_locations", method="monopolar_triangulation")
    unit_ids = sorting.unit_ids

    unit_loc_mt = []

    np.save(path_iron / 'unit_loc_ids.npy' ,unit_ids) 
    np.save(path_iron / 'unit_loc_mt.npy' ,unit_locations.data['unit_locations'])
    phy_TRD = Path(file_path + "_manual_reports")
    sex.export_report(sorting_analyzer = analyzer, output_folder=phy_TRD, remove_if_exists=True)

    analyzer1 = si.create_sorting_analyzer(sorting=sorting, recording=rec_w, format='memory', folder=fr"{temp_folder}",overwrite=True)
    analyzer1.compute("random_spikes","waveforms")
    analyzer1.compute("noise_levels")
    analyzer1.compute("templates")
    #get potential merging sorting objects
    print("processing potential merge...\n")
    ## Step to creating analyzers
    unit_locations = analyzer1.compute(input="unit_locations", method="center_of_mass")
    unit_ids = sorting.unit_ids
    unit_loc_cm = []
    np.save(path_iron / 'unit_loc_cm_ids.npy' ,unit_ids) 
    np.save(path_iron / 'unit_loc_cm_mt.npy' ,unit_locations.data['unit_locations'])
    phy_TRD = Path(file_path + "_manual_mass")
    sex.export_report(sorting_analyzer = analyzer1, output_folder=phy_TRD, remove_if_exists=True)

    analyzer2 = si.create_sorting_analyzer(sorting=sorting, recording=rec_w, format='memory', folder=fr"{temp_folder}",overwrite=True)
    analyzer2.compute("random_spikes","waveforms")
    analyzer2.compute("noise_levels")
    analyzer2.compute("templates")
    #get potential merging sorting objects
    print("processing potential merge...\n")
    ## Step to creating analyzers
    unit_locations = analyzer2.compute(input="unit_locations", method="grid_convolution")
    unit_ids = sorting.unit_ids
    unit_loc_gc = []
    np.save(path_iron / 'unit_loc_gc_ids.npy' ,unit_ids) 
    np.save(path_iron / 'unit_loc_gc_mt.npy' ,unit_locations.data['unit_locations'])
    phy_TRD = Path(file_path + "_manual_reports_grid")
    sex.export_report(sorting_analyzer = analyzer2, output_folder=phy_TRD, remove_if_exists=True)

def load_lfp2mem(lfp):
    from pathlib import Path
    GLOBAL_KWARGS = dict(n_jobs=12, total_memory="64G", progress_bar=True, mp_context= "spawn", chunk_size=5000, chunk_duration="1s")
    si.set_global_job_kwargs(**GLOBAL_KWARGS)
    print("processing lfp data...")
    base_folder = Path(paths.temp("temp_lfp"))
    preprocessed = "_" + "preprocessed_temp"
    lfp.save(folder=base_folder / preprocessed, overwrite=True)
    recording_rec = si.load_extractor(base_folder / preprocessed)
    return recording_rec

def add_lfp2nwb(filename,channel2selec,folder1_path):

    with NWBHDF5IO(filename, "r+") as io:
        read_nwbfile = io.read()
        region=channel2selec
        # create a TimeSeries and add it to the file under the acquisition group
        device1 = read_nwbfile.electrodes.to_dataframe()
        regions=read_nwbfile.create_electrode_table_region(region, "a", name='electrodes')

        lfp_times = np.load(fr"{folder1_path}/lfp_times.npy")
        lfp_raw = np.load(fr"{folder1_path}/lfp_raw.npy")
        lfp_car = np.load(fr"{folder1_path}/lfp_car.npy")
        lfp_electrical_series = ElectricalSeries(
            name="lfp_raw",
            data=lfp_raw,
            electrodes=regions,
            starting_time=lfp_times[0],
            rate=1000.0)
        lfp = LFP(electrical_series=lfp_electrical_series)
        ecephys_module = read_nwbfile.create_processing_module(name="lfp_raw", 
                                                        description="1-475Hz, 1000Hz sampling rate, raw extracellular electrophysiology data")
        ecephys_module.add(lfp)
        
        ecephys_car_module = read_nwbfile.create_processing_module(name="lfp_car", 
                                                        description="1-475Hz, 1000Hz sampling rate, common average reference extracellular electrophysiology data")

        lfp_car_electrical_series = ElectricalSeries(
            name="lfp_car",
            data=lfp_car,
            electrodes=regions,
            starting_time=lfp_times[0],
            rate=1000.0)
        lfp_car = LFP(electrical_series=lfp_car_electrical_series)
        ecephys_car_module.add(lfp_car)
        
        io.write(read_nwbfile)


# ================================================================================================
# head_direction
# ================================================================================================
import numpy as np


def calc_head_direction(positions):
    """
    Calculate head direction.

    Calculates the head direction for each position sample pair. Direction
    is defined as east = 0 degrees, north = 90 degrees, west = 180 degrees,
    south = 270 degrees. Direction is set to NaN for missing samples.
    Position matrix contains information about snout and neck. Head
    direction is the counter-clockwise direction from back LED to the front.

    Parameters:
    positions (np.array): Animal's position data, Nx5. Position data should
                          contain timestamps (1 column), X/Y coordinates of
                          left ear (2 and 3 columns correspondingly), X/Y
                          coordinates of the right ear (4 and 5 columns
                          correspondingly).
                          it is assumed that positions[:, 1:2] correspond to
                          front LED, and positions[:, 3:4] to the back LED.
                          The resulting hd is the direction from back LED to
                          the front LED.

    Returns:
    np.array: Vector of head directions in degrees.
    """

    if positions.shape[1] < 5:
        raise ValueError('Position data should be 2D (type ''help calc_head_direction'' for details).')

    x1 = positions[:, 1]
    y1 = positions[:, 2]
    x2 = positions[:, 3]
    y2 = positions[:, 4]

    hd = np.remainder(np.arctan2(y2-y1, x2-x1) * 180 / np.pi + 180, 360)
    return degrees_to_pi_range(hd)


def degrees_to_pi_range(degrees):
    radians = np.radians(degrees)
    return radians


# ================================================================================================
# Get_positions
# ================================================================================================
import glob
import os
import pandas as pd
import numpy as np
from pathlib import Path



def run_Get_positions():
    # NOTE: illustrative scaffolding only — `path` and `UD` must be supplied by the caller.
    vedio_search_directory = paths.data('Ephys_Vedio/CR_CA1/')
    folder_path = paths.data("Ephys_Recording/CR_CA1/65410/65410_2023-12-04_13-38-02_A/Record Node 102/")
    dlc =  load_positions(path,vedio_search_directory,folder_path,UD)  # noqa: F821

def test_positions_h5(path,vedio_search_directory,folder_path,UD, post_fix_dlc: str = None):
    import glob
    import os
    import pandas as pd
    import numpy as np
    from pathlib import Path

    ''' # Parameters:

        path: This parameter is not used in the function and can be removed.
        vedio_search_directory: This is the directory where the function will look for CSV files containing position data.
        folder_path: This is the directory where the function will look for .npy files containing timestamps and states.
        UD: This is a list or array-like object containing parameters used to construct the search pattern for the CSV files.
        Usage:

        Call the function with the appropriate parameters. For example:
        The function will print the search pattern it uses to find the CSV files.
        The function returns a numpy array containing the position data with timestamps inserted as the first column.
        Output:

        The function returns a numpy array where each row corresponds to a position sample. The first column of the array contains the timestamps, and the remaining columns contain the position data.
        Notes:

        The function assumes a specific directory structure and file naming convention. Make sure your files and directories match these expectations.
        The function only uses the first unique CSV file and the first unique .npy files it finds. If there are multiple matching files, only the first one is used.
        The function extracts specific columns from the CSV file. If your CSV file has a different structure, you may need to modify the column names in the code.
        The function assumes that state 3 in the states.npy file corresponds to the desired timestamps. If your states represent something different, you may need to modify the code.'''
    if path.endswith("phy_k_manual"):
        num2cal = int(41)
    elif path.endswith("phy_k"):
        num2cal = int(35)

    temp = path[0 - num2cal:]
    path1 = temp.split("/")
    UD = path1[1].split("_")

    if post_fix_dlc:
        search_pattern = os.path.join(vedio_search_directory, f"*{UD[0]}*{UD[3]}{UD[1]}*{post_fix_dlc}")
    else:
        search_pattern = os.path.join(vedio_search_directory, f"*{UD[0]}*{UD[3]}{UD[1]}*800000_sk_filtered.h5")


    print(search_pattern)
    search_pattern1 = os.path.join(folder_path, '**/**/TTL/timestamps.npy')
    search_pattern3 = os.path.join(folder_path, '**/**/TTL/states.npy')

    # Use glob to find files matching the pattern

    matching_files = glob.glob(search_pattern,recursive=True)
    matching_files = np.unique(matching_files)
    print(matching_files)
    try:
        dlc_path=Path(matching_files[0])
        print(f"Used a {search_pattern} iteration files")
        model_num = f"{post_fix_dlc}"
    except IndexError:
        try:
            search_pattern = os.path.join(vedio_search_directory, f"*{UD[0]}*{UD[3]}{UD[1]}*600000_sk_filtered.h5")
            matching_files = glob.glob(search_pattern,recursive=True)
            matching_files = np.unique(matching_files)
            dlc_path=Path(matching_files[0])
            print(f"dlc path: {dlc_path}. Used a 600000 iteration files")
            model_num = f"{search_pattern}"
        except IndexError:
            raise IndexError('No file found')
        
    try:
        df = pd.read_hdf(dlc_path, "df_with_missing")
    except KeyError:
        df = pd.read_hdf(dlc_path)   
    bodyparts = df.columns.get_level_values("bodyparts").unique().to_list()
    scorer = df.columns.get_level_values(0)[0]
    
    coords = df[scorer, 'individual1'][[('snout', 'x'), ('snout', 'y'), ('neck', 'x'), ('neck', 'y'), ('back4', 'x'), ('back4', 'y')]]
    positions = np.float32(coords.to_numpy())
    
    full_coords = df[scorer, 'individual1'][[('snout', 'x'), ('snout', 'y'), ('neck', 'x'), ('neck', 'y'), ('back4', 'x'), ('back4', 'y')]]
    full_positions = np.float32(full_coords.to_numpy())

    print(positions.shape)
    matching_files = glob.glob(search_pattern1,recursive=True)
    matching_files = np.unique(matching_files)
    print(matching_files)
    v_time = np.load(matching_files[0])
    matching_files = glob.glob(search_pattern3,recursive=True)
    matching_files = np.unique(matching_files)
    v_state = np.load(matching_files[0])
    f_time = v_time[np.where(v_state==3)[0]]
    if f_time.shape[0] == 0:
        try:
            f_time = v_time[np.where(v_state==6)[0]]
        except ValueError:
            f_time = v_time[np.where(v_state==3)[0]]
        print('Vedio is 25Hz')
    if len(positions)>=len(f_time):
        arr_with_new_col =  np.insert(positions[:len(f_time)] , 0, f_time[:], axis=1) # type: ignore
        full_cords_arr = np.insert(full_positions[:len(f_time)] , 0, f_time[:], axis=1) 
    else:
        arr_with_new_col =  np.insert(positions , 0, f_time[:len(positions)], axis=1) # type: ignore
        full_cords_arr =  np.insert(full_positions , 0, f_time[:len(positions)], axis=1)

    return arr_with_new_col, model_num, dlc_path

def load_positions_h5(path,vedio_search_directory,folder_path,UD,post_fix_dlc: str = None):
    import glob
    import os
    import pandas as pd
    import numpy as np
    from pathlib import Path

    ''' # Parameters:

        path: This parameter is not used in the function and can be removed.
        vedio_search_directory: This is the directory where the function will look for CSV files containing position data.
        folder_path: This is the directory where the function will look for .npy files containing timestamps and states.
        UD: This is a list or array-like object containing parameters used to construct the search pattern for the CSV files.
        Usage:

        Call the function with the appropriate parameters. For example:
        The function will print the search pattern it uses to find the CSV files.
        The function returns a numpy array containing the position data with timestamps inserted as the first column.
        Output:

        The function returns a numpy array where each row corresponds to a position sample. The first column of the array contains the timestamps, and the remaining columns contain the position data.
        Notes:

        The function assumes a specific directory structure and file naming convention. Make sure your files and directories match these expectations.
        The function only uses the first unique CSV file and the first unique .npy files it finds. If there are multiple matching files, only the first one is used.
        The function extracts specific columns from the CSV file. If your CSV file has a different structure, you may need to modify the column names in the code.
        The function assumes that state 3 in the states.npy file corresponds to the desired timestamps. If your states represent something different, you may need to modify the code.'''
    if path.endswith("phy_k_manual"):
        num2cal = int(41)
    elif path.endswith("phy_k"):
        num2cal = int(35)

    temp = path[0 - num2cal:]
    path1 = temp.split("/")
    UD = path1[1].split("_")
    if post_fix_dlc:
        search_pattern = os.path.join(vedio_search_directory, f"*{UD[0]}*{UD[3]}{UD[1]}*{post_fix_dlc}")
    else:
        search_pattern = os.path.join(vedio_search_directory, f"*{UD[0]}*{UD[3]}{UD[1]}*800000_sk_filtered.h5")

    print(search_pattern)
    search_pattern1 = os.path.join(folder_path, '**/**/TTL/timestamps.npy')
    search_pattern3 = os.path.join(folder_path, '**/**/TTL/states.npy')

    # Use glob to find files matching the pattern

    matching_files = glob.glob(search_pattern,recursive=True)
    matching_files = np.unique(matching_files)
    print(matching_files)
    try:
        dlc_path=Path(matching_files[0])
        print(f"Used a {search_pattern} iteration files")

    except IndexError:
        try:
            search_pattern = os.path.join(vedio_search_directory, f"*{UD[0]}*{UD[3]}{UD[1]}*600000_sk_filtered.h5")
            matching_files = glob.glob(search_pattern,recursive=True)
            matching_files = np.unique(matching_files)
            dlc_path=Path(matching_files[0])
            print("Used a 600000 iteration files")

        except IndexError:
            raise IndexError('No file found')
        
    try:
        df = pd.read_hdf(dlc_path, "df_with_missing")
    except KeyError:
        df = pd.read_hdf(dlc_path)   
    bodyparts = df.columns.get_level_values("bodyparts").unique().to_list()
    scorer = df.columns.get_level_values(0)[0]
    
    coords = df[scorer, 'individual1'][[('snout', 'x'), ('snout', 'y'), ('mid_brain', 'x'), ('mid_brain', 'y'), ('back4', 'x'), ('back4', 'y')]]
    positions = np.float32(coords.to_numpy())
    
    full_coords = df[scorer, 'individual1'][[('snout', 'x'), ('snout', 'y'), 
                                             ('left_ear', 'x'), ('left_ear', 'y'),
                                             ('right_ear', 'x'), ('right_ear', 'y'),
                                             ('mid_brain', 'x'), ('mid_brain', 'y'),
                                             ('neck', 'x'), ('neck', 'y'),
                                             ('back1', 'x'), ('back1', 'y'), 
                                             ('back2', 'x'), ('back2', 'y'), 
                                             ('back3', 'x'), ('back3', 'y'), 
                                             ('back4', 'x'), ('back4', 'y'),
                                             ('tail1', 'x'), ('tail1', 'y'), 
                                             ('tail2', 'x'), ('tail2', 'y'), 
                                             ('tail3', 'x'), ('tail3', 'y'), 
                                             ('tail4', 'x'), ('tail4', 'y')]]
    
    full_positions = np.float32(full_coords.to_numpy())

    print(positions.shape)
    matching_files = glob.glob(search_pattern1,recursive=True)
    matching_files = np.unique(matching_files)
    print(matching_files)
    v_time = np.load(matching_files[0])
    matching_files = glob.glob(search_pattern3,recursive=True)
    matching_files = np.unique(matching_files)
    v_state = np.load(matching_files[0])
    f_time = v_time[np.where(v_state==3)[0]]
    if f_time.shape[0] == 0:
        try:
            f_time = v_time[np.where(v_state==6)[0]]
        except ValueError:
            f_time = v_time[np.where(v_state==3)[0]]
        print('Vedio is 25Hz')

    if len(positions)>=len(f_time):
        arr_with_new_col =  np.insert(positions[:len(f_time)] , 0, f_time[:], axis=1) # type: ignore
        full_cords_arr = np.insert(full_positions[:len(f_time)] , 0, f_time[:], axis=1) 
    else:
        arr_with_new_col =  np.insert(positions , 0, f_time[:len(positions)], axis=1) # type: ignore
        full_cords_arr =  np.insert(full_positions , 0, f_time[:len(positions)], axis=1)

    return arr_with_new_col, full_cords_arr

def load_positions(path,vedio_search_directory,folder_path,UD,post_fix_dlc: str = None):

    ''' # Parameters:

        path: This parameter is not used in the function and can be removed.
        vedio_search_directory: This is the directory where the function will look for CSV files containing position data.
        folder_path: This is the directory where the function will look for .npy files containing timestamps and states.
        UD: This is a list or array-like object containing parameters used to construct the search pattern for the CSV files.
        Usage:

        Call the function with the appropriate parameters. For example:
        The function will print the search pattern it uses to find the CSV files.
        The function returns a numpy array containing the position data with timestamps inserted as the first column.
        Output:

        The function returns a numpy array where each row corresponds to a position sample. The first column of the array contains the timestamps, and the remaining columns contain the position data.
        Notes:

        The function assumes a specific directory structure and file naming convention. Make sure your files and directories match these expectations.
        The function only uses the first unique CSV file and the first unique .npy files it finds. If there are multiple matching files, only the first one is used.
        The function extracts specific columns from the CSV file. If your CSV file has a different structure, you may need to modify the column names in the code.
        The function assumes that state 3 in the states.npy file corresponds to the desired timestamps. If your states represent something different, you may need to modify the code.'''
    
    if post_fix_dlc:
        search_pattern = os.path.join(vedio_search_directory, f"*{UD[0]}*{UD[3]}{UD[1]}*{post_fix_dlc}")
    else:
        search_pattern = os.path.join(vedio_search_directory, f"*{UD[0]}*{UD[3]}{UD[1]}*800000_sk_filtered.h5")
    print(search_pattern)
    search_pattern1 = os.path.join(folder_path, '**/**/TTL/timestamps.npy')
    search_pattern3 = os.path.join(folder_path, '**/**/TTL/states.npy')

    # Use glob to find files matching the pattern

    matching_files = glob.glob(search_pattern,recursive=True)
    matching_files = np.unique(matching_files)

    dlc_path=Path(matching_files[0])

    df = pd.read_csv(dlc_path)
    pos = df[['DLC_dlcrnetms5_CR_implant_DLCnetNov30shuffle3_600000',
                'DLC_dlcrnetms5_CR_implant_DLCnetNov30shuffle3_600000.1',
                'DLC_dlcrnetms5_CR_implant_DLCnetNov30shuffle3_600000.12',
                'DLC_dlcrnetms5_CR_implant_DLCnetNov30shuffle3_600000.13',
                'DLC_dlcrnetms5_CR_implant_DLCnetNov30shuffle3_600000.24',
                'DLC_dlcrnetms5_CR_implant_DLCnetNov30shuffle3_600000.25']]
    
    positions = np.float32(pos[3:].to_numpy())

    matching_files = glob.glob(search_pattern1,recursive=True)
    matching_files = np.unique(matching_files)
    v_time = np.load(matching_files[0])

    matching_files = glob.glob(search_pattern3,recursive=True)
    matching_files = np.unique(matching_files)
    v_state = np.load(matching_files[0])
    f_time = v_time[np.where(v_state==3)[0]]
    if f_time.shape[0] == 0:
        try:
            f_time = v_time[np.where(v_state==6)[0]]
        except ValueError:
            f_time = v_time[np.where(v_state==3)[0]]
        print('Vedio is 25Hz')

    arr_with_new_col =  np.insert(positions , 0, f_time[:len(positions)], axis=1) # type: ignore
    return arr_with_new_col

def moving_direction(pos, window_points=[1, 1], step=1):
    newPos = pos.copy()
    nBefore, nAfter = window_points

    if np.isnan(nBefore) or np.isnan(nAfter) or np.isnan(step):
        raise ValueError("Either 'windowPoints' or 'step' contains NaN values. This is not supported")

    num_samples = pos.shape[0]
    mdInd = np.arange(nBefore, num_samples - nAfter, step)

    kernel = np.concatenate([np.ones(nBefore)/nBefore, [0], -np.ones(nAfter)/nAfter])

    dropped_samples = np.setdiff1d(np.arange(num_samples), mdInd)
    newPos[dropped_samples, 1:] = np.nan

    if pos.shape[1] > 3:
        md = np.full((num_samples, 2), np.nan)
        md[mdInd, 0] = calc_direction(pos[:, 1], pos[:, 2], kernel, mdInd)
        md[mdInd, 1] = calc_direction(pos[:, 3], pos[:, 4], kernel, mdInd)
    else:
        md = np.full((num_samples, 1), np.nan)
        md[mdInd, 0] = calc_direction(pos[:, 1], pos[:, 2], kernel, mdInd)

    return degrees_to_pi_range(md), newPos

def calc_direction(x, y, kernel, ind):
    X = np.convolve(x, kernel, 'same')[ind]
    Y = np.convolve(y, kernel, 'same')[ind]
    return np.mod(np.degrees(np.arctan2(Y, X)), 360)


# ================================================================================================
# get_potential_merge
# ================================================================================================
import spikeinterface as si
from typing import Tuple
from spikeinterface.curation import MergeUnitsSorting, get_potential_auto_merge,remove_duplicated_spikes,remove_excess_spikes,remove_redundant_units

def get_potential_merge_main():
    """
    :rtype: object
    """
    print("main")

def get_potential_merge(sorting, wf):
    """
    :param sorting:
    :param wf:
    :rtype: Tuple[si.BaseSorting, si.WaveformExtractor]
    """
    print("get_potential_merge")
    global_job_kwargs = dict(n_jobs=12, total_memory="64G",mp_context= "spawn",progress_bar=True, chunk_size=5000, chunk_duration="1s")
    si.set_global_job_kwargs(**global_job_kwargs)
    merges = get_potential_auto_merge(wf, min_spikes=1000,  max_distance_um=150.)
    

    if merges:  # This will be False if units_to_merge is an empty list
        clean_sorting = MergeUnitsSorting(sorting, units_to_merge=merges, properties_policy='keep', delta_time_ms=0.4)
    else:
        clean_sorting=sorting
    # handle the case when there are no units to merge
   
    return remove_duplicated_spikes(clean_sorting)

def run_get_potential_merge():
    get_potential_merge_main()
    get_potential_merge(si.BaseSorting, si.WaveformExtractor)


# ================================================================================================
# extract_wf
# ================================================================================================
import spikeinterface as si
import spikeinterface.extractors as se
import spikeinterface.postprocessing as post
from spikeinterface.preprocessing import (bandpass_filter,
                                           common_reference)
import spikeinterface.exporters as sex
import spikeinterface.qualitymetrics as sqm
from pathlib import Path
import pandas as pd


def run_extract_wf():  
    run_extract_wf()

## Reading the waveform files from phy out_put
def wf4unim(path):
    from pathlib import Path
    import os
    wf = Path(fr"{path}\waveforms_allch\waveforms")
    # List all files in the directory
    file_list = os.listdir(wf)
    # Filter out files that end with '.npy'
    wf_files = [Path(fr"{path}\waveforms_allch\waveforms" + '\\' + file) for file in file_list if file.startswith('waveform') and file.endswith('.npy')]
    index_files = [Path(fr"{path}\waveforms_allch\waveforms" + '\\' + file) for file in file_list if file.startswith('sampled') and file.endswith('.npy')]
    
    return wf_files, index_files
    
def divide_wf(path,sorting):
    import os
    import numpy as np
    spk = pd.DataFrame(sorting.to_spike_vector())
    ids = sorting.get_unit_ids()
    counter=0

    directory = fr"{path}\RawWaveforms"
    if not os.path.exists(directory):
        os.makedirs(directory)

    for id in ids:
        spk_train=spk[spk['unit_index']==counter]['sample_index'].tolist()
        filtered_numbers_f = [index for index,num in enumerate(spk_train) if num < spk_train[-1]/2]
        wf=np.load(fr"{path}\waveforms_allch\waveforms\waveforms_{id}.npy")
        first_half = wf[filtered_numbers_f,:,:]
        print("first" + str(first_half.shape))

        filtered_numbers_s = [index for index,num in enumerate(spk_train) if num > spk_train[-1]/2]
        secound_half = wf[filtered_numbers_s,:,:]
        print("secound" + str(secound_half.shape))
        avg1 = np.mean(first_half, axis=0)
        avg2 = np.mean(secound_half, axis=0)
        
        # Step 2: Combine the two averages
        combined = np.stack((avg1, avg2), axis=-1)
        file_path = os.path.join(directory, f"Unit{counter}_RawSpikes.npy")
        np.save(file_path, combined)
        print(combined.shape)
        counter += 1


# ================================================================================================
# quality_metrix
# ================================================================================================
from pickle import TRUE
import spikeinterface as si
import spikeinterface.extractors as se
import spikeinterface.postprocessing as post
from spikeinterface.preprocessing import (bandpass_filter,
                                           common_reference,
                                           whiten)
import spikeinterface.exporters as sex
import spikeinterface.qualitymetrics as sqm
from pathlib import Path
import pandas as pd
import spikeinterface.preprocessing as spre
import numpy as np

from spikeinterface.extractors.neoextractors.openephys import OpenEphysBinaryRecordingExtractor


def run_quality_metrix() -> object:
    """
    :rtype: object
    """
    print("main")

def test_clusterInfo(path, temp_folder,save_path_test,vedio_search_directory,cluster_vedio_path,post_fix_dlc: str = None):
    import shutil
    import probeinterface as pi

    sorting = se.read_phy(folder_path=path, load_all_cluster_properties=True,exclude_cluster_groups = ["noise", "mua"])
    global_job_kwargs = dict(n_jobs=48, total_memory="64G",progress_bar=True,chunk_size=10000, chunk_duration="3s")
    si.set_global_job_kwargs(**global_job_kwargs)

    temp_path = path.split("_phy")
    raw_path = temp_path[0]
    stream_name  = OpenEphysBinaryRecordingExtractor(raw_path,stream_id='0').get_streams(raw_path)[0][0]
    print(stream_name)
    recording = se.read_openephys(raw_path, stream_name=stream_name, load_sync_timestamps=True)


    manufacturer = 'cambridgeneurotech'
    probe_name = 'ASSY-236-F'
    probe = pi.get_probe(manufacturer, probe_name)
    print(probe)
    # map channels to device indices
    mapping_to_device = [
        # connector J2 TOP
        41, 39, 38, 37, 35, 34, 33, 32, 29, 30, 28, 26, 25, 24, 22, 20,
        46, 45, 44, 43, 42, 40, 36, 31, 27, 23, 21, 18, 19, 17, 16, 14,
        # connector J1 BOTTOM
        55, 53, 54, 52, 51, 50, 49, 48, 47, 15, 13, 12, 11, 9, 10, 8,
        63, 62, 61, 60, 59, 58, 57, 56, 7, 6, 5, 4, 3, 2, 1, 0
    ]

    probe.set_device_channel_indices(mapping_to_device)
    probe.to_dataframe(complete=True).loc[:, ["contact_ids", "shank_ids", "device_channel_indices"]]
    probegroup = pi.ProbeGroup()
    probegroup.add_probe(probe)

    pi.write_prb(f"{probe_name}.prb", probegroup, group_mode="by_shank")
    recording_prb = recording.set_probe(probe, group_mode="by_shank")
    rec = bandpass_filter(recording_prb, freq_min=300, freq_max=6000)
    recording_preprocessed = common_reference(rec, reference='global', operator='median')
    rec_save = recording_preprocessed.save(format="memory")

    sorting.set_property(key='group', values = sorting.get_property("channel_group"))
    print(f"Checking the sorting properties")
    
    new_data = pd.DataFrame(columns=['File', 'competability','dlc'])
    temp = path[0 - int(35):]
    path1 = temp.split("/")
    file = path.split("_phy_")
    UD = path1[1].split("_")
    print(fr"Getting the sorting algorisms, {file[1]}")
    print("Start analyzer_test mode")
    try:
        
        analyzer22 = si.create_sorting_analyzer(sorting=sorting, 
                                        recording=rec_save, 
                                        format='memory')
        try:
            arr_with_new_col,model_num, dlc_path = test_positions_h5(path,vedio_search_directory,raw_path,UD,post_fix_dlc)
            temp_vname = dlc_path.name.split("DLC_Dlcrnet")
            vname=temp_vname[0]
            path_ori = dlc_path.parent
            if model_num == f"{post_fix_dlc}":
                new_row = pd.DataFrame({'File': [raw_path], 'competability': "can be merged",'dlc_model': f"{post_fix_dlc}"})
                new_row['video_name']= [fr"{vname}.avi"]
                new_row['video_file']= ['file should be there']
            else:  
                new_row = pd.DataFrame({'File': [raw_path], 'competability': "can be merged",'dlc_model': "600000_iteraion"})
                try:
                    shutil.copy2(Path(fr'{path_ori}/{vname}.avi'), Path(fr'{cluster_vedio_path}/{vname}.avi'))
                    new_row['video_name']= [fr"{vname}.avi"]
                    new_row['video_file']= ['file transefered']
                except FileNotFoundError:
                    new_row['video_name']= [fr"{vname}.avi"]
                    new_row['video_file']= ['file not exist']
        except IndexError:
            new_row = pd.DataFrame({'File': [raw_path], 'competability': "can be merged",'dlc_model': "file not found"})
            new_row['video_name']= ['please check manualy']
            new_row['video_file']= ['please check manualy']

        print(f"{raw_path} merge complete")
    except AssertionError:
            try:
                arr_with_new_col,model_num, dlc_path = test_positions_h5(path,vedio_search_directory,raw_path,UD,post_fix_dlc)
                temp_vname = dlc_path.name.split("DLC_Dlcrnet")
                vname=temp_vname[0]
                path_ori = dlc_path.parent
                if model_num == f"{post_fix_dlc}":
                    new_row = pd.DataFrame({'File': [raw_path], 'competability': "can not be merged",'dlc_model': f"{post_fix_dlc}"})
                    new_row['video_name']= [fr"{vname}.avi"]
                    new_row['video_file']= ['file should be there']
                else:  
                    new_row = pd.DataFrame({'File': [raw_path], 'competability': "can not be merged",'dlc_model': "600000_iteraion"})
                    temp_vname = dlc_path.name.split("DLC_Dlcrnet")
                    vname=temp_vname[0]
                    path_ori = dlc_path.parent
                    try:
                        shutil.copy2(Path(fr'{path_ori}/{vname}.avi'), Path(fr'{cluster_vedio_path}/{vname}.avi'))
                        new_row['video_name']= [fr"{vname}.avi"]
                        new_row['video_file']= ['file transefered']
                    except FileNotFoundError:
                        new_row['video_name']= [fr"{vname}.avi"]
                        new_row['video_file']= ['file not exist']
                        
            except IndexError:
                new_row = pd.DataFrame({'File': [raw_path], 'competability': "can not be merged",'dlc_model': "file not found"})
                new_row['video_name']= ['please check manualy']
                new_row['video_file']= ['please check manualy']

            print(f"{raw_path} no merge")
    print(model_num)
    existing_data = pd.read_csv(save_path_test)
    # Append the new data to the existing DataFrame
    updated_data = pd.concat([existing_data,new_row], ignore_index=True)
    # Save the updated DataFrame back to a CSV file
    updated_data.to_csv(save_path_test, index=False)


def test_quality(path, temp_folder, save_path_test, video_search_directory, cluster_video_path, post_fix_dlc=None):
    import shutil
    import probeinterface as pi
    import shutil
    import pandas as pd
    import spikeinterface as si
    import spikeinterface.extractors as se
    import spikeinterface.preprocessing as sp
    import probeinterface as pi
    from pathlib import Path

    # Constants
    GLOBAL_KWARGS = dict(n_jobs=61, total_memory="64G", progress_bar=True, mp_context= "spawn", chunk_size=4000, chunk_duration="1s")
    si.set_global_job_kwargs(**GLOBAL_KWARGS)
    PROBE_MAPPING = [
        41, 39, 38, 37, 35, 34, 33, 32, 29, 30, 28, 26, 25, 24, 22, 20,
        46, 45, 44, 43, 42, 40, 36, 31, 27, 23, 21, 18, 19, 17, 16, 14,
        55, 53, 54, 52, 51, 50, 49, 48, 47, 15, 13, 12, 11, 9, 10, 8,
        63, 62, 61, 60, 59, 58, 57, 56, 7, 6, 5, 4, 3, 2, 1, 0
    ]


    sorting = se.read_phy(path, load_all_cluster_properties=True, exclude_cluster_groups=["noise", "mua"])
    
    # Recording setup
    raw_path = path.split("_phy")[0]
    stream_name  = OpenEphysBinaryRecordingExtractor(raw_path,stream_id='0').get_streams(raw_path)[0][0]
    recording = se.read_openephys(raw_path, stream_name=stream_name, load_sync_timestamps=True)

  
    manufacturer = 'cambridgeneurotech'
    probe_name = 'ASSY-236-F'
    probe = pi.get_probe(manufacturer, probe_name)
    print(probe)
    # map channels to device indices
    mapping_to_device = [
        # connector J2 TOP
        41, 39, 38, 37, 35, 34, 33, 32, 29, 30, 28, 26, 25, 24, 22, 20,
        46, 45, 44, 43, 42, 40, 36, 31, 27, 23, 21, 18, 19, 17, 16, 14,
        # connector J1 BOTTOM
        55, 53, 54, 52, 51, 50, 49, 48, 47, 15, 13, 12, 11, 9, 10, 8,
        63, 62, 61, 60, 59, 58, 57, 56, 7, 6, 5, 4, 3, 2, 1, 0
    ]

    probe.set_device_channel_indices(mapping_to_device)
    probe.to_dataframe(complete=True).loc[:, ["contact_ids", "shank_ids", "device_channel_indices"]]
    probegroup = pi.ProbeGroup()
    probegroup.add_probe(probe)

    pi.write_prb(f"{probe_name}.prb", probegroup, group_mode="by_shank")

    # Preprocessing
    recording_prb = recording.set_probe(probe, group_mode="by_shank")
    rec_filtered = sp.bandpass_filter(recording_prb, freq_min=300, freq_max=6000)
    rec_save  = sp.common_reference(rec_filtered, reference='global', operator='median')


    GLOBAL_KWARGS = dict(n_jobs=8, total_memory="64G", progress_bar=True, mp_context= "spawn", chunk_size=5000, chunk_duration="1s")
    si.set_global_job_kwargs(**GLOBAL_KWARGS)
    # Sorting properties
    sorting.set_property(key='group', values=sorting.get_property("channel_group"))
    
    # Data preparation
    UD = path.split("/")[-2].split("_")
    file_parts = path.split("_phy_")

    def process_video_data(raw_path, dlc_path, model_num, vname, path_ori):
        new_row = pd.DataFrame({'File': [raw_path], 'competability': "can be merged"})
        
        if model_num == post_fix_dlc:
            new_row['dlc_model'] = post_fix_dlc
            new_row['video_name'] = [f"{vname}.avi"]
            new_row['video_file'] = ['file should be there']
        else:
            new_row['dlc_model'] = "600000_iteraion"
            new_row['video_name'] = [f"{vname}.avi"]
            try:
                shutil.copy2(Path(f'{path_ori}/{vname}.avi'), Path(f'{cluster_video_path}/{vname}.avi'))
                new_row['video_file'] = ['file transferred']
            except FileNotFoundError:
                new_row['video_file'] = ['file not exist']
        return new_row
    print("step to sorting analyzer")
    # Main processing
    new_data = pd.DataFrame(columns=['File', 'competability', 'dlc_model', 'video_name', 'video_file'])
    try:
        analyzer = si.create_sorting_analyzer(sorting=sorting, recording=rec_save, format='memory')
        try:
            arr_with_new_col, model_num, dlc_path = test_positions_h5(path, video_search_directory, raw_path, UD, post_fix_dlc)
            vname = dlc_path.name.split("DLC_Dlcrnet")[0]
            path_ori = dlc_path.parent
            new_data = process_video_data(raw_path, dlc_path, model_num, vname, path_ori)
            print(f"{raw_path} merge complete")
        except IndexError:
            new_data = pd.DataFrame({
                'File': [raw_path], 
                'competability': ["can be merged"],
                'dlc_model': ["file not found"],
                'video_name': ['please check manually'],
                'video_file': ['please check manually']
            })

    except AssertionError:
        try:
            arr_with_new_col, model_num, dlc_path = test_positions_h5(path, video_search_directory, raw_path, UD, post_fix_dlc)
            vname = dlc_path.name.split("DLC_Dlcrnet")[0]
            path_ori = dlc_path.parent
            new_data = process_video_data(raw_path, dlc_path, model_num, vname, path_ori)
            new_data['competability'] = "can not be merged"
        except IndexError:
            new_data = pd.DataFrame({
                'File': [raw_path],
                'competability': ["can not be merged"],
                'dlc_model': ["file not found"],
                'video_name': ['please check manually'],
                'video_file': ['please check manually']
            })
        print(f"{raw_path} no merge")

    # Save results
    existing_data = pd.read_csv(save_path_test)
    updated_data = pd.concat([existing_data, new_data], ignore_index=True)
    updated_data.to_csv(save_path_test, index=False)

def qualitymetrix(path, temp_folder):
    memory_size = 128
    global_job_kwargs = dict(n_jobs=32, total_memory=fr"{memory_size}G",mp_context= "spawn",progress_bar=True)
    si.set_global_job_kwargs(**global_job_kwargs)

    sorting = se.read_phy(folder_path=path, load_all_cluster_properties=True,exclude_cluster_groups = ["noise", "mua"])
    
    temp_path = path.split("_phy")
    raw_path = temp_path[0]
    stream_name  = OpenEphysBinaryRecordingExtractor(raw_path,stream_id='0').get_streams(raw_path)[0][0]
    print(fr"Before mannual search the stream_name. Auto search result is {stream_name}")
    try:
        recording = se.read_openephys(raw_path, stream_name=stream_name, load_sync_timestamps=True)
    except AssertionError:
        try:
            stream_name = 'Record Node 102#OE_FPGA_Acquisition_Board-101.Rhythm Data'
            recording = se.read_openephys(raw_path, stream_name=stream_name, load_sync_timestamps=True)
        except AssertionError:
            stream_name = 'Record Node 101#Acquisition_Board-100.Rhythm Data'
            recording = se.read_openephys(raw_path, stream_name=stream_name, load_sync_timestamps=True)

    import probeinterface as pi

    manufacturer = 'cambridgeneurotech'
    probe_name = 'ASSY-236-F'
    probe = pi.get_probe(manufacturer, probe_name)
    print(probe)
    # map channels to device indices
    mapping_to_device = [
        # connector J2 TOP
        41, 39, 38, 37, 35, 34, 33, 32, 29, 30, 28, 26, 25, 24, 22, 20,
        46, 45, 44, 43, 42, 40, 36, 31, 27, 23, 21, 18, 19, 17, 16, 14,
        # connector J1 BOTTOM
        55, 53, 54, 52, 51, 50, 49, 48, 47, 15, 13, 12, 11, 9, 10, 8,
        63, 62, 61, 60, 59, 58, 57, 56, 7, 6, 5, 4, 3, 2, 1, 0
    ]

    probe.set_device_channel_indices(mapping_to_device)
    probe.to_dataframe(complete=True).loc[:, ["contact_ids", "shank_ids", "device_channel_indices"]]
    probegroup = pi.ProbeGroup()
    probegroup.add_probe(probe)

    pi.write_prb(f"{probe_name}.prb", probegroup, group_mode="by_shank")
    recording_prb = recording.set_probe(probe, group_mode="by_shank")
    rec = bandpass_filter(recording_prb, freq_min=300, freq_max=8000)
    bad_channel_ids, channel_labels = spre.detect_bad_channels(rec, method='coherence+psd',n_neighbors = 9)
    recording_good_ch= rec.remove_channels(bad_channel_ids)

    rec_save = common_reference(recording_good_ch, reference='global', operator='median')
    rec_w = whiten(rec_save, int_scale=200, mode='local', radius_um=100.0)
    
    sorting.set_property(key='group', values = sorting.get_property("channel_group"))
    print(f"get times for raw sorts{sorting.get_times()}")
    ## step to analyzer
    GLOBAL_KWARGS = dict(n_jobs=16, total_memory=fr"{memory_size}G", progress_bar=True, mp_context= "spawn", chunk_size=5000, chunk_duration="1s")
    si.set_global_job_kwargs(**GLOBAL_KWARGS)

    analyzer = si.create_sorting_analyzer(sorting=sorting, recording=rec_w, format='memory', folder=fr"{temp_folder}",overwrite=True)
    ## step to computations
    GLOBAL_KWARGS = dict(n_jobs=16, total_memory=fr"{memory_size}", progress_bar=True, mp_context= "spawn", chunk_size=10000, chunk_duration="1s")
    si.set_global_job_kwargs(**GLOBAL_KWARGS)
    we1 = analyzer.compute("random_spikes","waveforms")
    we1 = analyzer.compute("waveforms")
    we1 = analyzer.compute("noise_levels")
    we1 = analyzer.compute("templates")
    #get potential merging sorting objects
    print("processing potential merge...\n")
    
    sort_merge = get_potential_merge(sorting, analyzer)
    sort_merge = si.curation.remove_excess_spikes(sort_merge,rec_w)
    sort_merge.set_property(key='group', values = sort_merge.get_property("channel_group"))

    ## Step to creating analyzers
    GLOBAL_KWARGS = dict(n_jobs=16, total_memory=fr"{memory_size}G", progress_bar=True, mp_context= "spawn", chunk_size=5000, chunk_duration="1s")
    si.set_global_job_kwargs(**GLOBAL_KWARGS)

    analyzer1 = si.create_sorting_analyzer(sorting=sort_merge, recording=rec_w, format='memory', folder=fr"{temp_folder}_analy",overwrite=True)

    ## step to computations
    GLOBAL_KWARGS = dict(n_jobs=16, total_memory=fr"{memory_size}", progress_bar=True, mp_context= "spawn", chunk_size=10000, chunk_duration="1s")
    si.set_global_job_kwargs(**GLOBAL_KWARGS)
    we = analyzer1.compute("random_spikes","waveforms")
    
    we = analyzer1.compute("waveforms")
    we = analyzer1.compute("noise_levels")
    we = analyzer1.compute("templates")
    we = analyzer1.compute("spike_amplitudes")
    we = analyzer1.compute("template_metrics")
    qm = analyzer1.compute("quality_metrics")
    ccg = analyzer1.compute(input="correlograms",
                            window_ms=1000.0,
                            bin_ms=10.0,
                            method="auto")
    
    sim = analyzer1.compute("template_similarity", method="cosine_similarity")
    unit_locations = analyzer1.compute(input="unit_locations", method="monopolar_triangulation")

    
    GLOBAL_KWARGS = dict(n_jobs=36, total_memory=fr"{memory_size}", progress_bar=True, mp_context= "spawn", chunk_size=10000, chunk_duration="1s")
    si.set_global_job_kwargs(**GLOBAL_KWARGS)
    qm_ext = analyzer1.compute(input={"principal_components": dict(n_components=10, mode="by_channel_local"),
                                "quality_metrics": dict(skip_pc_metrics=False)})
    qm_data = analyzer1.get_extension("quality_metrics").get_data()
    keep_mask = (qm_data["isi_violations_ratio"] <= 0.2) & (np.float64(qm_data["amplitude_median"]) <= np.float64(-40.0)) & (qm_data["l_ratio"] <= 0.05)
    q = sort_merge.get_property('quality')
    
    b=q
    b[keep_mask] = 'good'
    b[keep_mask==False]='mua'
    unit_ids=sort_merge.unit_ids
    cluster_group = pd.DataFrame(
            {"cluster_id": [i for i in range(len(unit_ids))], "group": b}
        )

    path_iron = Path(path + "_manual")
    sex.export_to_phy(analyzer1,
                      output_folder = path_iron,
                      remove_if_exists=True,
                      compute_pc_features=False,
                      compute_amplitudes=False,
                      copy_binary=False)
    
    path_iron1 = Path(path + "_4match")
    sex.export_to_phy(analyzer1,
                      output_folder = path_iron1,
                      remove_if_exists=True,
                      compute_pc_features=False,
                      compute_amplitudes=False,
                      copy_binary=False)
    
    cluster_group.to_csv(Path(path_iron1 / r"cluster_group.tsv"), sep="\t", index=False)
    cluster_group.to_csv(Path(path_iron / r"cluster_group.tsv"), sep="\t", index=False)

    phy_TRD = Path(path + "_manual_reports")
    sex.export_report(sorting_analyzer = analyzer1, output_folder=phy_TRD, remove_if_exists=True)
    analyzer1.save_as(folder=Path(path + "_manual/waveformsfm"), format="binary_folder")
    unit_groups = sort_merge.get_property("group")
    if unit_groups is None:
        unit_groups = np.zeros(len(unit_ids), dtype="int32")
    channel_group = pd.DataFrame({"cluster_id": [i for i in range(len(unit_ids))], "channel_group": unit_groups})
    channel_group.to_csv(path_iron / "cluster_channel_group.tsv", sep="\t", index=False)
    channel_group.to_csv(path_iron1 / "cluster_channel_group.tsv", sep="\t", index=False)
    print("channel_group")
    print(unit_groups)
    print("completet!!!!_export_to_phy_part")


def re_calculate_unit_locations(path, temp_folder):
    memory_size = 128
    global_job_kwargs = dict(n_jobs=32, total_memory=fr"{memory_size}G",mp_context= "spawn",progress_bar=True)
    si.set_global_job_kwargs(**global_job_kwargs)

    sorting = se.read_phy(folder_path=path, load_all_cluster_properties=True,exclude_cluster_groups = ["noise", "mua"])
    
    temp_path = path.split("_phy")
    raw_path = temp_path[0]
    stream_name  = OpenEphysBinaryRecordingExtractor(raw_path,stream_id='0').get_streams(raw_path)[0][0]
    print(fr"Before mannual search the stream_name. Auto search result is {stream_name}")
    try:
        recording = se.read_openephys(raw_path, stream_name=stream_name, load_sync_timestamps=True)
    except AssertionError:
        try:
            stream_name = 'Record Node 102#OE_FPGA_Acquisition_Board-101.Rhythm Data'
            recording = se.read_openephys(raw_path, stream_name=stream_name, load_sync_timestamps=True)
        except AssertionError:
            stream_name = 'Record Node 101#Acquisition_Board-100.Rhythm Data'
            recording = se.read_openephys(raw_path, stream_name=stream_name, load_sync_timestamps=True)

    import probeinterface as pi

    manufacturer = 'cambridgeneurotech'
    probe_name = 'ASSY-236-F'
    probe = pi.get_probe(manufacturer, probe_name)
    print(probe)
    # map channels to device indices
    mapping_to_device = [
        # connector J2 TOP
        41, 39, 38, 37, 35, 34, 33, 32, 29, 30, 28, 26, 25, 24, 22, 20,
        46, 45, 44, 43, 42, 40, 36, 31, 27, 23, 21, 18, 19, 17, 16, 14,
        # connector J1 BOTTOM
        55, 53, 54, 52, 51, 50, 49, 48, 47, 15, 13, 12, 11, 9, 10, 8,
        63, 62, 61, 60, 59, 58, 57, 56, 7, 6, 5, 4, 3, 2, 1, 0
    ]

    probe.set_device_channel_indices(mapping_to_device)
    probe.to_dataframe(complete=True).loc[:, ["contact_ids", "shank_ids", "device_channel_indices"]]
    probegroup = pi.ProbeGroup()
    probegroup.add_probe(probe)

    pi.write_prb(f"{probe_name}.prb", probegroup, group_mode="by_shank")
    recording_prb = recording.set_probe(probe, group_mode="by_shank")
    rec = bandpass_filter(recording_prb, freq_min=600, freq_max=8000)
    bad_channel_ids, channel_labels = spre.detect_bad_channels(recording_prb, method='coherence+psd',n_neighbors = 11)
    print(fr"removed {bad_channel_ids}")
    recording_good_ch= rec.remove_channels(bad_channel_ids)

    rec_save = common_reference(recording_good_ch, reference='global', operator='median')
    rec_w = whiten(rec_save, int_scale=200, mode='local', radius_um=100.0)
    sorting.set_property(key='group', values = sorting.get_property("channel_group"))
    print(f"get times for raw sorts{sorting.get_times()}")
    ## step to analyzer
    GLOBAL_KWARGS = dict(n_jobs=16, total_memory=fr"{memory_size}G", progress_bar=True, mp_context= "spawn", chunk_size=5000, chunk_duration="1s")
    si.set_global_job_kwargs(**GLOBAL_KWARGS)

    analyzer = si.create_sorting_analyzer(sorting=sorting, recording=rec_w, format='memory', folder=fr"{temp_folder}",overwrite=True)
    ## step to computations
    GLOBAL_KWARGS = dict(n_jobs=16, total_memory=fr"{memory_size}", progress_bar=True, mp_context= "spawn", chunk_size=10000, chunk_duration="1s")
    si.set_global_job_kwargs(**GLOBAL_KWARGS)
    we1 = analyzer.compute("random_spikes","waveforms")
    we1 = analyzer.compute("waveforms")
    we1 = analyzer.compute("noise_levels")
    #get potential merging sorting objects
    print("processing potential merge...\n")
    
    sort_merge = get_potential_merge(sorting, analyzer)
    sort_merge = si.curation.remove_excess_spikes(sort_merge,rec_w)
    sort_merge.set_property(key='group', values = sort_merge.get_property("channel_group"))

    ## Step to creating analyzers
    GLOBAL_KWARGS = dict(n_jobs=16, total_memory=fr"{memory_size}G", progress_bar=True, mp_context= "spawn", chunk_size=5000, chunk_duration="1s")
    si.set_global_job_kwargs(**GLOBAL_KWARGS)

    analyzer1 = si.create_sorting_analyzer(sorting=sort_merge, recording=rec_w, format='memory', folder=fr"{temp_folder}_analy",overwrite=True)

    GLOBAL_KWARGS = dict(n_jobs=16, total_memory=fr"{memory_size}", progress_bar=True, mp_context= "spawn", chunk_size=10000, chunk_duration="1s")
    si.set_global_job_kwargs(**GLOBAL_KWARGS)
    we = analyzer1.compute("random_spikes","waveforms")
    
    we = analyzer1.compute("waveforms")
    we = analyzer1.compute("noise_levels")
    we = analyzer1.compute("template_metrics")
    sim = analyzer1.compute("template_similarity", method="cosine_similarity")
    unit_locations = analyzer1.compute(input="unit_locations", method="monopolar_triangulation")
    unit_ids=sort_merge.unit_ids


# ================================================================================================
# add_wfcor
# ================================================================================================
import pandas as pd
import numpy as np
from pathlib import Path
import os
def run_add_wfcor():
    path = paths.data("Ephys_Recording/CR_CA1/65410/65410_2023-11-25_13-57-58_A_phy_k_manual")
    add_wf_cor(path)

def add_wf_cor(path):

    path_cluster_group = Path(fr"{path}/cluster_group.tsv")
    path_cluster_metrix = Path(fr"{path}/waveformsfm/extensions/quality_metrics/metrics.csv")
    path_templates = Path(fr"{path}/waveformsfm/extensions/template_metrics/metrics.csv")
    path_ulocation = Path(fr"{path}/waveformsfm/extensions/unit_locations/unit_locations.npy")
    df0 = pd.read_csv(path_cluster_group, index_col=0, sep='\t')
    df11 = pd.read_csv(path_cluster_metrix)
    df111 = pd.read_csv(path_templates)
    
    df1 = pd.merge(df11, df111,left_index=True,right_index=True)
    df2 = pd.DataFrame(np.load(path_ulocation),columns=['x', 'y','z'])
    df3 = pd.merge(df0, df1,left_index=True,right_index=True)
    df4 = pd.merge(df3, df2,left_index=True,right_index=True)
    
    file_path_save = Path(fr"{path}/cluster_info.tsv")
    if file_path_save.exists():
        file_path_save.unlink()

    # List all files in the current directory
    files = os.listdir(path)
    # Filter out files that match the pattern "cluster**.tsv"
    cluster_files = [file for file in files if file.startswith('cluster') and file.endswith('.tsv')]
    # Initialize an empty dataframe to hold the merged data

    merged_df = pd.DataFrame()
    # Loop through the filtered files, read each one, and append to the merged dataframe

    for file in cluster_files:
        file_path = os.path.join(path, file)
        df = pd.read_csv(file_path, sep='\t')
        merged_df = pd.concat([merged_df,df], axis=1)
        
    df5 =  pd.concat([df4,merged_df], axis=1)
    print(df0)

    df5.to_csv(file_path_save, 
               sep="\t", header=True, 
               index=True)


# ================================================================================================
# nwbPHYnOPHYS
# ================================================================================================
import sys
import spikeinterface as si
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
from neuroconv.datainterfaces import PhySortingInterface
from neuroconv.datainterfaces import OpenEphysRecordingInterface
from neuroconv import ConverterPipe
from pynwb import NWBHDF5IO, NWBFile
from pynwb import NWBHDF5IO, NWBFile
from dateutil.tz import tzlocal
from spikeinterface.extractors.neoextractors.openephys import OpenEphysBinaryRecordingExtractor

from pynwb.behavior import (
    Position,
    SpatialSeries,
    CompassDirection
)

import numpy as np
def run_nwbPHYnOPHYS():
    path = paths.data("Ephys_Recording/CR_CA1/65409/65409_2023-12-08_16-39-36_A_phy_k_manual")
    sex = "F"
    ages = "P60"
    species = "Mus musculus"
    vedio_search_directory = paths.data("Ephys_Vedio/CR_CA1")
    path_to_save_nwbfile = paths.data("nwb")
    nwbPHYnOPHYS(path, sex, ages, species, vedio_search_directory, path_to_save_nwbfile)  # Added missing argument

def nwbPHYnOPHYS(path,
                 sex,
                 ages,
                 species,
                 vedio_search_directory,
                 path_to_save_nwbfile,
                 skip_qmr: bool = False,
                 post_fix_dlc: str = None):

    if path.endswith("phy_k_manual"):
        num2cal = int(41)
    elif path.endswith("phy_k"):
        num2cal = int(35)
    temp = path[0 - num2cal:]
    path1 = temp.split("/")

    file = path.split("_phy_")
    UD = path1[1].split("_")
    print(file[1])

    GLOBAL_KWARGS = dict(n_jobs=61, total_memory="64G", progress_bar=True, mp_context= "spawn", chunk_size=4000, chunk_duration="1s")
    si.set_global_job_kwargs(**GLOBAL_KWARGS)



    ECEPHY_DATA_PATH = file[0]
    stream_name  = OpenEphysBinaryRecordingExtractor(ECEPHY_DATA_PATH,stream_id='0').get_streams(ECEPHY_DATA_PATH)[0][0]
    print(fr"Merging step_Before mannual search the stream_name. Auto search result is {stream_name}")
    record_node = stream_name.split("#")[0]
    aquisition_sys = stream_name.split("#")[1]
    print(fr"Merging step_Before mannual search the record_node. Auto search result is {record_node}")
    folder_path = fr"{ECEPHY_DATA_PATH}/{record_node}"

    channel2selec = down_sample_lfp(fr"{path}",fr"{ECEPHY_DATA_PATH}")
    raw_file_folder_path = Path(folder_path)
    try:
        try:
            print("tried" + fr"{stream_name}")
            interface_ophys = OpenEphysRecordingInterface(folder_path=raw_file_folder_path,stream_name=stream_name)
        except AssertionError:
            try:
                folder_path = fr"{ECEPHY_DATA_PATH}/Record Node 102"
                print("tried" + fr"{stream_name}")
                stream_name = 'Record Node 102#OE_FPGA_Acquisition_Board-101.Rhythm Data'
                interface_ophys = OpenEphysRecordingInterface(folder_path=folder_path,stream_name=stream_name)
            except AssertionError:
                try:
                    folder_path = fr"{ECEPHY_DATA_PATH}/Record Node 101"
                    stream_name = 'Record Node 101#Acquisition_Board-100.Rhythm Data'
                    print("tried" + fr"{stream_name}")
                    interface_ophys = OpenEphysRecordingInterface(folder_path=folder_path,stream_name=stream_name)
                except ValueError:
                    try:
                        stream_name = 'Record Node 101#OE_FPGA_Acquisition_Board-100.Rhythm Data'
                        print("tried" + fr"{stream_name}")
                        interface_ophys = OpenEphysRecordingInterface(folder_path=folder_path,stream_name=stream_name)
                    except ValueError:
                        stream_name = 'Record Node 101#OE_FPGA_Acquisition_Board-101.Rhythm Data'
                        print("tried" + fr"{stream_name}")
                        interface_ophys = OpenEphysRecordingInterface(folder_path=folder_path,stream_name=stream_name)
        except ValueError:
            try:
                folder_path = fr"{ECEPHY_DATA_PATH}/Record Node 102"
                stream_name = 'Record Node 102#OE_FPGA_Acquisition_Board-100.Rhythm Data'
                print("tried" + fr"{stream_name}")
                interface_ophys = OpenEphysRecordingInterface(folder_path=raw_file_folder_path,stream_name=stream_name)
            except ValueError:
                folder_path = fr"{ECEPHY_DATA_PATH}/Record Node 102"
                stream_name = 'Record Node 102#Acquisition_Board-100.Rhythm Data'
                print("tried" + fr"{stream_name}")
                interface_ophys = OpenEphysRecordingInterface(folder_path=folder_path,stream_name=stream_name)
            # Extract what metadata we can from the source files
        folder1_path = f"{path}"  # Change the folder_path to the location of the data in your system
        print(fr"Animal number is {UD[0]}")
        # if UD[0] == "65410":
        print(fr"Animal number is {UD[0]} replacing the spike times")
            
        sample_num = np.load(fr"{folder1_path}/spike_times.npy")
        folder_path = fr"{ECEPHY_DATA_PATH}/{record_node}"
        time_stemp_path = fr"{folder_path}/continuous/{aquisition_sys}/sample_numbers.npy"
        try:
            timestemp = np.load(fr'{time_stemp_path}')
        except FileNotFoundError:
            try:
                folder_path = fr"{ECEPHY_DATA_PATH}/Record Node 101"
                timestemp = np.load(fr'{folder_path}/experiment1/recording1/continuous/Acquisition_Board-100.Rhythm Data/sample_numbers.npy')
            except FileNotFoundError:
                try:
                    folder_path = fr"{ECEPHY_DATA_PATH}/Record Node 102"
                    timestemp = np.load(fr'{folder_path}/experiment1/recording1/continuous/OE_FPGA_Acquisition_Board-100.Rhythm Data/sample_numbers.npy')
                except FileNotFoundError:
                    try:
                        folder_path = fr"{ECEPHY_DATA_PATH}/Record Node 102"
                        timestemp = np.load(fr'{folder_path}/experiment1/recording1/continuous/OE_FPGA_Acquisition_Board-101.Rhythm Data/sample_numbers.npy')
                    except FileNotFoundError:
                        try:
                            folder_path = fr"{ECEPHY_DATA_PATH}/Record Node 102"
                            timestemp = np.load(fr'{folder_path}/experiment1/recording1/continuous/OE_FPGA_Acquisition_Board-117.Rhythm Data/sample_numbers.npy')
                        except FileNotFoundError:
                            folder_path = fr"{ECEPHY_DATA_PATH}/Record Node 101"
                            timestemp = np.load(fr'{folder_path}/experiment1/recording1/continuous/OE_FPGA_Acquisition_Board-100.Rhythm Data/sample_numbers.npy')
        
        print(folder_path)
        if skip_qmr:
            print("passed replacing the spike times")
            pass
        else:
            time_spk = timestemp[sample_num]
            np.save(fr"{folder1_path}/spike_times.npy",time_spk)
        
        interface_phy = PhySortingInterface(folder_path=folder1_path, verbose=False)
        # For data provenance we add the time zone information to the conversionSS
        converter = ConverterPipe(data_interfaces=[interface_ophys, interface_phy], verbose=False)
        metadata = converter.get_metadata()        
    except FileNotFoundError:
        folder1_path = f"{path}"  # Change the folder_path to the location of the data in your system
        print(fr"Animal number is {UD[0]}")
        # if UD[0] == "65410":
        print(fr"Animal number is {UD[0]} replacing the spike times")

        folder_path = fr"{ECEPHY_DATA_PATH}/{record_node}"
        time_stemp_path = fr"{folder_path}/continuous/{aquisition_sys}/sample_numbers.npy"

        sample_num = np.load(fr"{folder1_path}/spike_times.npy")

        print(fr" auto path is here {time_stemp_path}")
        try:
            
            timestemp = np.load(fr'{time_stemp_path}')
        except FileNotFoundError:
            try:
                folder_path = fr"{ECEPHY_DATA_PATH}/Record Node 101"
                timestemp = np.load(fr'{folder_path}/experiment1/recording1/continuous/Acquisition_Board-100.Rhythm Data/sample_numbers.npy')
            except FileNotFoundError:
                try:
                    folder_path = fr"{ECEPHY_DATA_PATH}/Record Node 102"
                    timestemp = np.load(fr'{folder_path}/experiment1/recording1/continuous/OE_FPGA_Acquisition_Board-100.Rhythm Data/sample_numbers.npy')
                except FileNotFoundError:
                    try:
                        folder_path = fr"{ECEPHY_DATA_PATH}/Record Node 102"
                        timestemp = np.load(fr'{folder_path}/experiment1/recording1/continuous/OE_FPGA_Acquisition_Board-101.Rhythm Data/sample_numbers.npy')
                    except FileNotFoundError:
                        try:
                            folder_path = fr"{ECEPHY_DATA_PATH}/Record Node 102"
                            timestemp = np.load(fr'{folder_path}/experiment1/recording1/continuous/OE_FPGA_Acquisition_Board-117.Rhythm Data/sample_numbers.npy')
                        except FileNotFoundError:
                            folder_path = fr"{ECEPHY_DATA_PATH}/Record Node 101"
                            timestemp = np.load(fr'{folder_path}/experiment1/recording1/continuous/OE_FPGA_Acquisition_Board-100.Rhythm Data/sample_numbers.npy')
        
        print(folder_path)
        if skip_qmr:
            print("passed replacing the spike times")
            pass
        else:
            time_spk = timestemp[sample_num]
            np.save(fr"{folder1_path}/spike_times.npy",time_spk)
        interface_phy = PhySortingInterface(folder_path=folder1_path, verbose=False)
        # For data provenance we add the time zone information to the conversionSS
        converter = ConverterPipe(data_interfaces=[interface_phy], verbose=False)    
        metadata = converter.get_metadata()
        session_start_time = datetime.now(tzlocal())
        metadata["NWBFile"].update(session_start_time=session_start_time)

    arr_with_new_col = load_positions_h5(path,vedio_search_directory,folder_path,UD,post_fix_dlc=post_fix_dlc)
    snout2neck = arr_with_new_col[:,[0,1,2,3,4]]
    neck2back4 = arr_with_new_col[:,[0,3,4,5,6]]


    hd=calc_head_direction(snout2neck)
    bd=calc_head_direction(neck2back4)
    md,new_pos = moving_direction(arr_with_new_col)
    nwbfile = NWBFile(
        session_description="Mouse exploring an open field",  # required
        identifier="sachuriga",  # required
        session_start_time=datetime(2025, 3, 3, 12, tzinfo=ZoneInfo("Norway/Trondheim")))  # required)
    behavior_module = nwbfile.create_processing_module(name="Behavioral data", 
                                                        description="position, head direction, and body direction of the mouse in an open field.")

    position_snout = SpatialSeries(
        name="XY",
        description="Position of snout (x, y) in an open field.",
        data=arr_with_new_col[:,[1,2]],
        timestamps=arr_with_new_col[:,0],
        reference_frame="(0,0) is top left corner")
    position_s = Position(spatial_series = position_snout, name='Snout_position')
    behavior_module.add(position_s)

    position_spatial_series = SpatialSeries(
        name="XY_snout",
        description="Position (x, y) in an open field.",
        data=arr_with_new_col[:,[3,4]],
        timestamps=arr_with_new_col[:,0],
        reference_frame="(0,0) is top left corner")
    position = Position(spatial_series=position_spatial_series, name='Neck_postition')
    behavior_module.add(position)

    hd_direction_spatial_series = SpatialSeries(name="HD",
                                             description="View angle of the subject measured in radians.",
                                             data=hd,
                                             timestamps=snout2neck[:,0],
                                             reference_frame="straight ahead",
                                             unit="radians",)
    bd_direction_spatial_series = SpatialSeries(name="BD",
                                             description="View angle of the subject measured in radians.",
                                             data=bd,
                                             timestamps=neck2back4[:,0],
                                             reference_frame="straight back",
                                             unit="radians",)
    md_direction_spatial_series = SpatialSeries(name="MD",
                                             description="moving angle of the subject measured in radians.",
                                             data=md,
                                             timestamps=neck2back4[:,0],
                                             reference_frame="moving direction",
                                             unit="radians",)   

    lfp_times = np.load(fr"{folder1_path}/lfp_times.npy")

    hd_direction_spatial_series = SpatialSeries(name="lfp_times",
                                             description="lfp_times",
                                             data=lfp_times,
                                             timestamps=lfp_times ,
                                             reference_frame="start of aquisitions",
                                             unit="secounds")

    
    hd_direction = CompassDirection(spatial_series=hd_direction_spatial_series, name="Head(snout2neck)_Direction")
    bd_direction = CompassDirection(spatial_series=bd_direction_spatial_series, name="Body(neck2back4)_Direction")
    md_direction = CompassDirection(spatial_series=md_direction_spatial_series, name="Moving_Direction")

    behavior_module.add(hd_direction)
    behavior_module.add(bd_direction)
    behavior_module.add(md_direction)
    print(behavior_module)

    nwbfile_path = fr"{path_to_save_nwbfile}/{path1[1]}.nwb"
    io = NWBHDF5IO(nwbfile_path, mode="w")
    io.write(nwbfile)
    io.close()

    metadata["NWBFile"]["experimenter"] = ["sachuriga,sachuriga"]
    metadata["Subject"] = dict(
        subject_id=UD[0],
        sex=sex,
        age=ages,
        species=species)
    metadata["general_session_id "] = UD[3]
    metadata["lab"] = "quattrocolo lab"
    metadata["institution"] = 'kavili institute for system neuroscience'
    metadata["session_description"] = f"{UD[3]}_room open-field CA1 recording"
    
    print(metadata)
    # For data provenance we add the time zone information to the conversionSS
    converter.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata)
    print("completet!!!!adding conversion to nwb file")
    add_lfp2nwb(nwbfile_path,channel2selec,folder1_path)
    print("completet!!!!adding lfp to nwb file")

def OE_DLC2nwb(path,
                 sex,
                 ages,
                 species,
                 vedio_search_directory,
                 path_to_save_nwbfile,
                 skip_qmr: bool = False,
                 skip_lfp: bool = False,
                 post_fix_dlc: str = None):
    
    global_job_kwargs = dict(n_jobs=32, total_memory="64G",mp_context= "spawn",progress_bar=True)
    si.set_global_job_kwargs(**global_job_kwargs)

    if path.endswith("phy_k_manual"):
        num2cal = int(41)
    elif path.endswith("phy_k"):
        num2cal = int(35)
    temp = path[0 - num2cal:]
    path1 = temp.split("/")

    file = path.split("_phy_")
    UD = path1[1].split("_")
    print(file[1])

    ECEPHY_DATA_PATH = file[0]
    stream_name  = OpenEphysBinaryRecordingExtractor(ECEPHY_DATA_PATH,stream_id='0').get_streams(ECEPHY_DATA_PATH)[0][0]
    print(fr"Merging step_Before mannual search the stream_name. Auto search result is {stream_name}")
    record_node = stream_name.split("#")[0]
    aquisition_sys = stream_name.split("#")[1]
    print(fr"Merging step_Before mannual search the record_node. Auto search result is {record_node}")
    folder_path = fr"{ECEPHY_DATA_PATH}/{record_node}"
    if skip_lfp == True:
        pass
    else:
        channel2selec = down_sample_lfp(fr"{path}",fr"{ECEPHY_DATA_PATH}")

    raw_file_folder_path = Path(folder_path)
    interface_ophys = OpenEphysRecordingInterface(folder_path=raw_file_folder_path,stream_name=stream_name)

    folder1_path = f"{path}"
    sample_num = np.load(fr"{folder1_path}/spike_times.npy")
    folder_path = fr"{ECEPHY_DATA_PATH}/{record_node}"
    print(fr"searching for the sample numbers: auto match--{folder_path}")
    time_stemp_path = fr"{folder_path}/experiment1/recording1/continuous/{aquisition_sys}/sample_numbers.npy"
    timestemp = np.load(Path(fr'{time_stemp_path}'))

    if skip_qmr:
        print("passed replacing the spike times")
        pass
    else:
        time_spk = timestemp[sample_num]
        np.save(fr"{folder1_path}/spike_times.npy",time_spk)
    
    interface_phy = PhySortingInterface(folder_path=folder1_path, verbose=False)
    # For data provenance we add the time zone information to the conversionSS
    converter = ConverterPipe(data_interfaces=[interface_ophys, interface_phy], verbose=False)
    metadata = converter.get_metadata()        
  

    arr_with_new_col, full_cords_arr = load_positions_h5(path,vedio_search_directory,folder_path,UD,post_fix_dlc=post_fix_dlc)
    snout2neck = arr_with_new_col[:,[0,1,2,3,4]]
    neck2back4 = arr_with_new_col[:,[0,3,4,5,6]]


    hd=calc_head_direction(snout2neck)
    bd=calc_head_direction(neck2back4)
    md,new_pos = moving_direction(arr_with_new_col)
    nwbfile = NWBFile(
        session_description="Open filed exploration with CA1 neurons recording with 6 shank f probe from cambrage neuro tech,",  # required
        identifier="sachuriga",  # required
        session_start_time=datetime(2025, 3, 3, 12, tzinfo=ZoneInfo("Europe/Oslo")))  # required)
    behavior_module = nwbfile.create_processing_module(name="Behavioral data", 
                                                        description="position, head direction, and body direction of the mouse in an open field.")

    position_snout = SpatialSeries(
        name="XY",
        description="Position of snout (x, y) in an open field.",
        data=arr_with_new_col[:,[1,2]],
        timestamps=arr_with_new_col[:,0],
        reference_frame="(0,0) is top left corner")
    position_s = Position(spatial_series = position_snout, name='Snout_position')
    behavior_module.add(position_s)

    position_spatial_series = SpatialSeries(
        name="XY_mid_brain",
        description="Position (x, y) in an open field.",
        data=arr_with_new_col[:,[3,4]],
        timestamps=arr_with_new_col[:,0],
        reference_frame="(0,0) is top left corner")
    position = Position(spatial_series=position_spatial_series, name='Neck_postition')
    behavior_module.add(position)

    hd_direction_spatial_series = SpatialSeries(name="HD",
                                             description="View angle of the subject measured in radians.",
                                             data=hd,
                                             timestamps=snout2neck[:,0],
                                             reference_frame="straight ahead",
                                             unit="radians",)
    bd_direction_spatial_series = SpatialSeries(name="BD",
                                             description="View angle of the subject measured in radians.",
                                             data=bd,
                                             timestamps=neck2back4[:,0],
                                             reference_frame="straight back",
                                             unit="radians",)
    md_direction_spatial_series = SpatialSeries(name="MD",
                                             description="moving angle of the subject measured in radians.",
                                             data=md,
                                             timestamps=neck2back4[:,0],
                                             reference_frame="moving direction",
                                             unit="radians",)   

    lfp_times = np.load(fr"{folder1_path}/lfp_times.npy")

    hd_direction_spatial_series = SpatialSeries(name="lfp_times",
                                             description="lfp_times",
                                             data=lfp_times,
                                             timestamps=lfp_times ,
                                             reference_frame="start of aquisitions",
                                             unit="secounds")

    body_parts = ["Snout","Left_ear","Right_ear","Mid_brain","Neck","Back1","Back2","Back3","Back4","Tail1","Tail2","Tail3","Tail4"]
    for i in range(13):
        col1 = i*2 
        col2 = i*2 +2 
        full_cord_spatial_series = SpatialSeries(name=fr"{body_parts[i]}_cords",
                                                description=fr"X,Y cordinations for the {body_parts[i]}",
                                                data=full_cords_arr[:,col1:col2],
                                                timestamps=snout2neck[:,0],
                                                reference_frame="straight ahead",
                                                unit="pixels in the farme")
        full_cords_dlc = Position(spatial_series=full_cord_spatial_series, name=fr"{body_parts[i]}_cords")
        behavior_module.add(full_cords_dlc)

    hd_direction = CompassDirection(spatial_series=hd_direction_spatial_series, name="Head(snout2neck)_Direction")
    bd_direction = CompassDirection(spatial_series=bd_direction_spatial_series, name="Body(neck2back4)_Direction")
    md_direction = CompassDirection(spatial_series=md_direction_spatial_series, name="Moving_Direction")

    behavior_module.add(hd_direction)
    behavior_module.add(bd_direction)
    behavior_module.add(md_direction)
    print(behavior_module)

    nwbfile_path = fr"{path_to_save_nwbfile}/{path1[1]}.nwb"
    io = NWBHDF5IO(nwbfile_path, mode="w")
    io.write(nwbfile)
    io.close()

    metadata["NWBFile"]["experimenter"] = ["sachuriga,sachuriga"]
    metadata["Subject"] = dict(
        subject_id=UD[0],
        sex=sex,
        age=ages,
        species=species)
    metadata["general_session_id "] = UD[3]
    metadata["lab"] = "Quattrocolo lab"
    metadata["institution"] = 'Kavili institute for system neuroscience'
    metadata["session_description"] = f"{UD[3]}_room open-field CA1 recording"
    

    print(metadata)
    # For data provenance we add the time zone information to the conversionSS
    converter.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata)
    print("completet!!!!adding conversion to nwb file")
    add_lfp2nwb(nwbfile_path,channel2selec,folder1_path)
    print("completet!!!!adding lfp to nwb file")


# ================================================================================================
# main_create_nwb
# ================================================================================================
from pathlib import Path
import string
import sys
import csv
from datetime import datetime

def run_main_create_nwb():
    from pathlib import Path
    import string
    import sys
    from cr_ca1_analysis.nwb_conversion import load_data
    from cr_ca1_analysis.nwb_conversion import qualitymetrix, test_clusterInfo
    from cr_ca1_analysis.nwb_conversion import nwbPHYnOPHYS
    from cr_ca1_analysis.nwb_conversion import add_wf_cor

    base_data_folder = Path(paths.data())

    from cr_ca1_analysis.nwb_conversion import load_data
    from cr_ca1_analysis.nwb_conversion import qualitymetrix
    from cr_ca1_analysis.nwb_conversion import nwbPHYnOPHYS
    from cr_ca1_analysis.nwb_conversion import add_wf_cor
    # set params for nwb
    sex = "F"
    animals = ["65165","65091","65283"] 
    age = "P45+"
    species = "Mus musculus"
    vedio_search_directory = base_data_folder/fr"Ephys_Vedio/CR_CA1/"
    path_save = base_data_folder/fr"nwb"
    temp_folder = Path(paths.temp('temp_waveform/'))
    run_qmnwb(animals,base_data_folder,sex,age,species,vedio_search_directory,path_save,temp_folder)

def test_qmnwb(animals,base_data_folder,project_name, file_suffix, temp_folder,save_path_test,vedio_search_directory,cluster_vedio_path,post_fix_dlc: str = None):
    import pandas as pd
    df = pd.DataFrame(columns=['File', 'competability','dlc_model', 'video_name','video_file'])
    df.to_csv(save_path_test, index=False)
    for indvi in animals:
        ID = indvi
        counter = 0
        #getting sorted files02
        folder_path = fr"{str(base_data_folder)}/Ephys_Recording/{project_name}/{ID}/"
        ##for quality metrix
        sorted_files = load_data(folder_path, file_suffix=fr"{file_suffix}")

        for file in sorted_files:
            test_quality(file,
                             temp_folder,
                             save_path_test,
                             vedio_search_directory,
                             cluster_vedio_path,post_fix_dlc)


def run_qmnwb(animals,
              base_data_folder,
              project_name,
              file_suffix, 
              sex,age,species,
              vedio_search_directory,
              path_save,temp_folder,
              skip_qmr: bool = False,
              skip_lfp: bool = False,
              skip_nwb: bool = False,
              post_fix_dlc: str = None):



            
    for indvi in animals:
        ID = indvi
        counter = 0
        #getting sorted files02
        folder_path = fr"{str(base_data_folder)}/Ephys_Recording/{project_name}/{ID}/"
        ##for quality metrix
        sorted_files = load_data(folder_path, file_suffix=fr"{file_suffix}")

        # Create/Open CSV file for error logging
        print("Log file created")
        error_log_file = f"error_log_{ID}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        for file in sorted_files:
            print(file)
            try:
                if skip_qmr:
                    pass
                else:
                    qualitymetrix(file,temp_folder)

                if skip_lfp:
                    pass
                else:
                    add_wf_cor(fr"{file}_manual")
                if skip_nwb:
                    pass
                else:
                    OE_DLC2nwb(fr"{file}_manual",
                            sex,
                            age,
                            species,
                            vedio_search_directory,
                            path_to_save_nwbfile = path_save,
                            skip_qmr = skip_qmr,
                            skip_lfp = skip_lfp,
                            post_fix_dlc = post_fix_dlc)
                
                
                counter += 1
                percent = counter/len(sorted_files)
                print(f"{percent} % completet!!!!{file}\ncreated new phy folder {file}_manual \ncreated nwb file at {path_save}for {ID} {age} {species}\n\n\n\n")

            except Exception as e:
                # Calculate percent even for failed attempts
                counter += 1
                percent = counter/len(sorted_files)
                
                # Log error to CSV
                with open(error_log_file, 'a', newline='') as csvfile:
                    error_writer = csv.writer(csvfile)
                    # Write header if file is new
                    if csvfile.tell() == 0:
                        error_writer.writerow(['Timestamp', 'File', 'Percent_Complete', 'Error_Message', 'ID', 'Age', 'Species'])
                    
                    error_writer.writerow([
                        datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                        file,
                        f"{percent:.2%}",
                        str(e),
                        ID,
                        age,
                        species
                    ])
                
                print(f"Error occurred with {file}: {str(e)}")
                print(f"Logged error to {error_log_file}")
                print(f"Continuing to next file...\n")
                continue


# ================================================================================================
# append_property2nwb
# ================================================================================================
"""Append per-unit properties (externally computed measures, unit quality, cell type) to the NWB files and summarise them.

Needs the data to run; the data locations are read from `cr_ca1_analysis.paths`.
"""


def run_append_property2nwb():
    # %% [0]
    # Author: Sachuriga
    # Purpose: Process CSV files and add their columns to corresponding NWB files

    import pandas as pd
    from pynwb import NWBHDF5IO
    import os


    # Set your base folder path
    base_folder = paths.data('nwb/test4neo')

    # Get all files in the directory
    all_files = os.listdir(base_folder)

    # Filter for CSV and NWB files and create pairs
    csv_files = [f for f in all_files if f.endswith('.csv')]
    nwb_files = [f for f in all_files if f.endswith('.nwb')]

    # Process each pair of files
    for csv_file in csv_files:
        # Try to find a matching NWB file (assuming similar base names)
        base_name = os.path.splitext(csv_file)[0]
        nwb_file = f"{base_name}.nwb"

        if nwb_file in nwb_files:
            csvpath = os.path.join(base_folder, csv_file)
            nwbpath = os.path.join(base_folder, nwb_file)

            try:
                # Read the CSV file
                df = pd.read_csv(csvpath)

                # Get column names
                column_names = df.columns.tolist()

                # Open and modify NWB file
                with NWBHDF5IO(nwbpath, "a") as io:
                    nwb = io.read()
                    for col in column_names:
                        print(f"Processing column: {col}")
                        nwb.units.add_column(
                            name=f"matlab_{col}",
                            description=f"values of {col}",
                            data=df[col].tolist()
                        )

                    # Uncomment these if you need to modify subject info


                    io.write(nwb)
                print(f"Successfully processed {csv_file} into {nwb_file}")

            except Exception as e:
                print(f"Error processing {csv_file}: {str(e)}")
        else:
            print(f"Warning: No matching NWB file found for {csv_file}")

    print("Processing complete!")

    # %% [1]
    import pandas as pd
    from pynwb import NWBHDF5IO
    import os
    from pathlib import Path
    from pynwb.file import Subject

    # Output path for the summary table
    output_path = paths.project('tables/')

    # Set your base folder path
    base_folder = paths.data('nwb/test4neo/')

    # Define animal groups
    target_prefixes_control = ['65165', '65091', '63383', '66539', '65622']
    target_prefixes_exp = ['65588', '63385', '66538', '66537', '66922']
    males = ['65165', '63383', '66539', '63385', '65622']
    females = ['65091', '65588', '66538', '66537', '66922']
    surgry_sachuriga = ['65165', '63383', '66539', '63385', '65091', '65588', '66538', '66537', '65283']
    surgry_ingvild = ['66922', '65622']

    # Initialize a dictionary to store summary data for each animal
    summary_data = {}

    # Get all NWB files in the directory
    all_files = os.listdir(base_folder)
    nwb_files = [f for f in all_files if f.endswith('.nwb')]
    print(f"Found {len(nwb_files)} NWB files: {nwb_files}")

    # Process each NWB file
    for nwb_file in nwb_files:
        nwbpath = os.path.join(base_folder, nwb_file)
        print(f"Processing {nwbpath}")

        # Open and modify NWB file for metadata
        with NWBHDF5IO(Path(nwbpath), "a") as io:
            nwb = io.read()
            animal_id = nwbpath.split('/')[-1][:5]
            print(f"Animal ID: {animal_id}")

            # Assign sex
            sex = "M" if animal_id in males else "F" if animal_id in females else "Unknown"

            # Initialize genotype and experimenter as None in case they aren't set
            genotype = None
            experimenter = None

            # Create or update subject
            try:
                subject = Subject(
                    subject_id=animal_id,
                    age="P90D",
                    description="mouse 5",
                    species="Mus musculus",
                    sex=sex)
                nwb.subject = subject

                if animal_id in target_prefixes_control:
                    nwb.subject.genotype = "NDNF-flp-/- and Pde1c -/-"
                elif animal_id in target_prefixes_exp:
                    nwb.subject.genotype = "NDNF-flp +/- and Pde1c +/-"

                if animal_id in surgry_sachuriga:
                    nwb.experimenter = ("Sachuriga",)  # NWB expects a tuple for experimenter
                elif animal_id in surgry_ingvild:
                    nwb.experimenter = ("Ingvild Lynneberg Glærum",)

                # Capture genotype and experimenter after setting them
                genotype = nwb.subject.genotype
                experimenter = nwb.experimenter[0] if nwb.experimenter else "Unknown"

            except AttributeError:
                print(f"AttributeError for {animal_id}, skipping subject update")
                genotype = nwb.subject.genotype
                experimenter = nwb.experimenter[0] if nwb.experimenter else "Unknown"

            io.write(nwb)

        # Open the NWB file again to process units
        with NWBHDF5IO(Path(nwbpath), "a") as io:
            nwb = io.read()
            unit_table = nwb.units.to_dataframe()

            # Initialize counters if animal_id not in summary_data
            if animal_id not in summary_data:
                summary_data[animal_id] = {
                    "Animal ID": animal_id,
                    "Sex": sex,
                    "Genotype": genotype,  # Add genotype to summary
                    "Experimenter": experimenter,  # Add experimenter to summary
                    "Sessions": 0,
                    "Good Units": 0,
                    "Pyramidal Cells": 0,
                    "Narrow Spike Interneurons": 0,
                    "Wide Spike Interneurons": 0,
                    "Speed Cells": 0,
                    "Place Cells": 0
                }

            # Increment session count
            # Assuming sessions are counted as the number of NWB files per animal (since we're iterating over files)
            # If sessions are stored in nwb.intervals['epochs'], uncomment the line below and adjust accordingly
            summary_data[animal_id]["Sessions"] += 1

            # Lists to store unit classifications
            unit_quality = []
            cell_type = []
            functional_cell_type = []

            # Classify each unit
            for i in range(len(unit_table.index)):
                # Identify good units
                if (unit_table['isi_violations_ratio'][i] <= 0.02 and 
                    unit_table['l_ratio'][i] <= 0.05 and 
                    unit_table['amplitude_median'][i] <= -40):
                    unit_quality.append("good")
                    summary_data[animal_id]["Good Units"] += 1

                    # Classify cell type
                    if unit_table['peak_to_valley'][i] <= 0.000425:
                        cell_type.append("Narrow spike interneuron")
                        summary_data[animal_id]["Narrow Spike Interneurons"] += 1
                        if unit_table['matlab_speedScores'][i] >= 0.3:
                            functional_cell_type.append("Speed cell")
                            summary_data[animal_id]["Speed Cells"] += 1
                        else:
                            functional_cell_type.append("None")
                    elif unit_table['peak_to_valley'][i] > 0.000425 and unit_table['matlab_acg_tau_rise'][i] >= 6:
                        cell_type.append("Wide Spike Interneurons")
                        summary_data[animal_id]["Wide Spike Interneurons"] += 1
                        if unit_table['matlab_speedScores'][i] >= 0.3:
                            functional_cell_type.append("Speed cell")
                            summary_data[animal_id]["Speed Cells"] += 1
                        else:
                            functional_cell_type.append("None")
                    elif unit_table['peak_to_valley'][i] > 0.000425 and unit_table['matlab_acg_tau_rise'][i] < 6:
                        cell_type.append("Pyramidal cells")
                        summary_data[animal_id]["Pyramidal Cells"] += 1
                        if (unit_table['matlab_reject_h0'][i] == 1 and 
                            unit_table['matlab_test_stat_si'][i] >= 1.71 and 
                            unit_table['matlab_maxfsize'][i] > 20):
                            functional_cell_type.append("Place cell")
                            summary_data[animal_id]["Place Cells"] += 1
                        else:
                            functional_cell_type.append("None")
                    else:
                        cell_type.append("None")
                        functional_cell_type.append("None")
                else:
                    unit_quality.append("bad")
                    cell_type.append("None")
                    functional_cell_type.append("None")

            # Add columns to the NWB file
            if "unit_quality" not in nwb.units.colnames:
                nwb.units.add_column(name="unit_quality", description="values of unit_quality", data=unit_quality)
            if "Cell Type" not in nwb.units.colnames:
                nwb.units.add_column(name="Cell Type", description="values of cell_type", data=cell_type)
            if "Functional Cell Type" not in nwb.units.colnames:
                nwb.units.add_column(name="Functional Cell Type", description="values of functional_cell_type", data=functional_cell_type)

            io.write(nwb)

    # Create a DataFrame from the summary data
    summary_df = pd.DataFrame(list(summary_data.values()))

    # Reorder columns to match the desired output, including Genotype and Experimenter
    summary_df = summary_df[[
        "Animal ID", "Sex", "Genotype", "Experimenter", "Sessions", "Good Units", 
        "Pyramidal Cells", "Narrow Spike Interneurons", "Wide Spike Interneurons", 
        "Speed Cells", "Place Cells"
    ]]

    # Save the summary table to a CSV file
    output_file = os.path.join(output_path, "animal_summary_table.csv")
    summary_df.to_csv(output_file, index=False)
    print(f"Summary table saved to {output_file}")

    # Print the summary table
    print(summary_df)

    print("Processing complete!")

    # %% [2]
    import pandas as pd
    from pynwb import NWBHDF5IO
    import os
    from pathlib import Path
    from pynwb.file import Subject

    # Output path for the summary table
    output_path = paths.project('tables/')

    # Set your base folder path
    base_folder = paths.data('nwb/test4neo/')

    # Define animal groups
    target_prefixes_control = ['65165', '65091', '63383', '66539', '65622']
    target_prefixes_exp = ['65588', '63385', '66538', '66537', '66922']
    males = ['65165', '63383', '66539', '63385', '65622']
    females = ['65091', '65588', '66538', '66537', '66922']
    surgry_sachuriga = ['65165', '63383', '66539', '63385', '65091', '65588', '66538', '66537', '65283']
    surgry_ingvild = ['66922', '65622']

    # Initialize a dictionary to store summary data for each animal
    summary_data = {}

    # Get all NWB files in the directory
    all_files = os.listdir(base_folder)
    nwb_files = [f for f in all_files if f.endswith('.nwb')]
    print(f"Found {len(nwb_files)} NWB files: {nwb_files}")

    # Process each NWB file
    for nwb_file in nwb_files:
        nwbpath = os.path.join(base_folder, nwb_file)
        print(f"Processing {nwbpath}")

        # Open and modify NWB file for metadata
        with NWBHDF5IO(Path(nwbpath), "a") as io:
            nwb = io.read()
            animal_id = nwbpath.split('/')[-1][:5]
            print(f"Animal ID: {animal_id}")

            # Assign sex
            sex = "M" if animal_id in males else "F" if animal_id in females else "Unknown"

            # Initialize genotype and experimenter as None in case they aren't set
            genotype = None
            experimenter = None

            # Create or update subject
            try:
                subject = Subject(
                    subject_id=animal_id,
                    age="P90D",
                    description="mouse 5",
                    species="Mus musculus",
                    sex=sex)
                nwb.subject = subject

                if animal_id in target_prefixes_control:
                    nwb.subject.genotype = "NDNF-flp-/- and Pde1c -/-"
                elif animal_id in target_prefixes_exp:
                    nwb.subject.genotype = "NDNF-flp +/- and Pde1c +/-"

                if animal_id in surgry_sachuriga:
                    nwb.experimenter = ("Sachuriga",)  # NWB expects a tuple for experimenter
                elif animal_id in surgry_ingvild:
                    nwb.experimenter = ("Ingvild Lynneberg Glærum",)

                # Capture genotype and experimenter after setting them
                genotype = nwb.subject.genotype
                experimenter = nwb.experimenter[0] if nwb.experimenter else "Unknown"

            except AttributeError:
                print(f"AttributeError for {animal_id}, skipping subject update")
                genotype = nwb.subject.genotype
                experimenter = nwb.experimenter[0] if nwb.experimenter else "Unknown"

            io.write(nwb)

        # Open the NWB file again to process units
        with NWBHDF5IO(Path(nwbpath), "a") as io:
            nwb = io.read()
            unit_table = nwb.units.to_dataframe()

            # Initialize counters if animal_id not in summary_data
            if animal_id not in summary_data:
                summary_data[animal_id] = {
                    "Animal ID": animal_id,
                    "Sex": sex,
                    "Genotype": genotype,  # Add genotype to summary
                    "Experimenter": experimenter,  # Add experimenter to summary
                    "Sessions": 0,
                    "Total Units": 0,  # New field for total units
                    "Good Units": 0,
                    "Pyramidal Cells": 0,
                    "Narrow Spike Interneurons": 0,
                    "Wide Spike Interneurons": 0,
                    "Speed Cells": 0,
                    "Place Cells": 0
                }

            # Increment session count
            summary_data[animal_id]["Sessions"] += 1

            # Count total units
            total_units = len(unit_table.index)
            summary_data[animal_id]["Total Units"] += total_units  # Add total units to summary

            # Lists to store unit classifications
            unit_quality = []
            cell_type = []
            functional_cell_type = []

            # Classify each unit
            for i in range(len(unit_table.index)):
                # Count every unit regardless of quality (already handled above with total_units)

                # Identify good units
                if (unit_table['isi_violations_ratio'][i] <= 0.2 and 
                    unit_table['l_ratio'][i] <= 0.05 and 
                    unit_table['amplitude_median'][i] <= -40):
                    unit_quality.append("good")
                    summary_data[animal_id]["Good Units"] += 1

                    # Classify cell type
                    if unit_table['peak_to_valley'][i] <= 0.000425:
                        cell_type.append("Narrow spike interneuron")
                        summary_data[animal_id]["Narrow Spike Interneurons"] += 1
                        if unit_table['matlab_speedScores'][i] >= 0.3:
                            functional_cell_type.append("Speed cell")
                            summary_data[animal_id]["Speed Cells"] += 1
                        else:
                            functional_cell_type.append("None")
                    elif unit_table['peak_to_valley'][i] > 0.000425 and unit_table['matlab_acg_tau_rise'][i] >= 6:
                        cell_type.append("Wide Spike Interneurons")
                        summary_data[animal_id]["Wide Spike Interneurons"] += 1
                        if unit_table['matlab_speedScores'][i] >= 0.3:
                            functional_cell_type.append("Speed cell")
                            summary_data[animal_id]["Speed Cells"] += 1
                        else:
                            functional_cell_type.append("None")
                    elif unit_table['peak_to_valley'][i] > 0.000425 and unit_table['matlab_acg_tau_rise'][i] < 6:
                        cell_type.append("Pyramidal cells")
                        summary_data[animal_id]["Pyramidal Cells"] += 1
                        if (unit_table['matlab_reject_h0'][i] == 1 and 
                            unit_table['matlab_test_stat_si'][i] >= 1.72 and 
                            unit_table['matlab_maxfsize'][i] > 20):
                            functional_cell_type.append("Place cell")
                            summary_data[animal_id]["Place Cells"] += 1
                        else:
                            functional_cell_type.append("None")
                    else:
                        cell_type.append("None")
                        functional_cell_type.append("None")
                else:
                    unit_quality.append("bad")
                    cell_type.append("None")
                    functional_cell_type.append("None")

            # Add columns to the NWB file
            if "unit_quality" not in nwb.units.colnames:
                nwb.units.add_column(name="unit_quality", description="values of unit_quality", data=unit_quality)
            if "Cell Type" not in nwb.units.colnames:
                nwb.units.add_column(name="Cell Type", description="values of cell_type", data=cell_type)
            if "Functional Cell Type" not in nwb.units.colnames:
                nwb.units.add_column(name="Functional Cell Type", description="values of functional_cell_type", data=functional_cell_type)

            io.write(nwb)

    # Create a DataFrame from the summary data
    summary_df = pd.DataFrame(list(summary_data.values()))

    # Reorder columns to match the desired output, including Total Units, Genotype, and Experimenter
    summary_df = summary_df[[
        "Animal ID", "Sex", "Genotype", "Experimenter", "Sessions", "Total Units", "Good Units", 
        "Pyramidal Cells", "Narrow Spike Interneurons", "Wide Spike Interneurons", 
        "Speed Cells", "Place Cells"
    ]]

    # Save the summary table to an Excel file
    output_file = os.path.join(output_path, "animal_summary_table.xlsx")
    summary_df.to_excel(output_file, index=False)
    print(f"Summary table saved to {output_file}")

    # Print the summary table
    print(summary_df)

    print("Processing complete!")

    # %% [6]
    from scipy.ndimage import gaussian_filter


STEPS = ("load_data", "extract_lfp", "down_sample_lfp", "Get_positions", "get_potential_merge", "extract_wf", "quality_metrix", "add_wfcor", "nwbPHYnOPHYS", "main_create_nwb", "append_property2nwb")


if __name__ == "__main__":
    from cr_ca1_analysis import command_line

    raise SystemExit(command_line("nwb_conversion"))
