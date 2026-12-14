"""Unit tables: helpers for the tables read from the NWB files and the collection of one unit table per session.

Parts of this module, in this order:

    helpers                               functions
    data_collections                      step data_collections

A step is run with ``python -m cr_ca1_analysis.unit_tables <step>``; without a step the steps are listed.
Importing the module runs nothing.
"""
from cr_ca1_analysis import paths


# ================================================================================================
# helpers
# ================================================================================================
import numpy as np
import h5py
from scipy.ndimage import gaussian_filter
import seaborn as sns
from itertools import chain
import pandas as pd
import ast

def df2results(df):
    # Assuming your data is in arrays x, y, and speed
    # If they're in a pandas DataFrame called df, you could extract them like:

    # Create 2D histogram with 200x200 bins
    bins = 200
    x_bins = np.linspace(0, 1, bins + 1)  # +1 because these are bin edges
    y_bins = np.linspace(0, 1, bins + 1)

    x_control = list(chain.from_iterable(df['x'])) 
    y_control = list(chain.from_iterable(df['y'])) 
    speeds = list(chain.from_iterable(df['smoothed_speed'])) 


    # Calculate the 2D histogram of counts
    hist_counts, x_edges, y_edges = np.histogram2d(x_control, y_control, bins=[x_bins, y_bins])

    # Calculate the sum of speeds in each bin
    hist_speed_sum, _, _ = np.histogram2d(x_control, y_control, bins=[x_bins, y_bins], weights=speeds)

    # Avoid division by zero by using where
    average_speed = np.divide(hist_speed_sum, hist_counts, 
                            out=np.zeros_like(hist_speed_sum), 
                            where=hist_counts != 0)

    # Get bin centers for x and y (instead of edges)
    x_centers = (x_edges[:-1] + x_edges[1:]) / 2
    y_centers = (y_edges[:-1] + y_edges[1:]) / 2

    # Now you have:
    # X: 200x200 array of x coordinates
    # Y: 200x200 array of y coordinates
    # average_speed: 200x200 array of averaged speeds
    smoothed_speed = gaussian_filter(average_speed*50, sigma=20/2) 
    data_speedss = pd.DataFrame(smoothed_speed, index=y_centers, columns=x_centers)

    return data_speedss


# Assuming files_df contains h5py objects in a column, e.g., 'unit_tables'
def convert_h5py_to_picklable(df, column_name):
    # Convert h5py objects to NumPy arrays or other picklable types
    df[column_name] = df[column_name].apply(lambda x: x[()] if isinstance(x, h5py.Dataset) else x)
    return df

def df2results_sns(df):
    x_control = list(chain.from_iterable(df['x'])) 
    y_control = list(chain.from_iterable(df['y'])) 


    sample_size = min(10000, len(x_control))  # Don’t exceed original size
    indices = np.random.choice(len(x_control), sample_size, replace=False)

    x_sampled = [x_control[i] for i in indices]
    y_sampled = [y_control[i] for i in indices]

    # Create sampled DataFrame
    data = pd.DataFrame({'x': x_sampled, 'y': y_sampled})
    return data

def unit_location_ch(file_path:str=paths.probe_file(), x: float = 0.0, y: float = 0.0):

    import pandas as pd
    x_input=x
    y_input=y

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

    # Create a DataFrame
    df = pd.DataFrame(data)
    # Sort by group_id and channel_id for clarity (optional)
    dataframe = df.sort_values(by=['group_id', 'channel_id']).reset_index(drop=True)

    # Function to find the nearest channel_id given x and y coordinates
        # Calculate Euclidean distance from input (x, y) to all points in the DataFrame
    distances = np.sqrt((dataframe['x'] - x_input)**2 + (dataframe['y'] - y_input)**2)
    nearest_idx = distances.idxmin()

    # Return the channel_id at that index
    channel_id=dataframe.loc[nearest_idx, 'channel_id']

    return channel_id


# Animals of the study, by group, sex and experimenter of the surgery
CONTROL_ANIMALS = ['65165', '65091', '63383', '66539', '65622']
ABLATED_ANIMALS = ['65588', '63385', '66538', '66537', '66922']
MALE_ANIMALS = ['65165', '63383', '66539', '63385', '65622']
FEMALE_ANIMALS = ['65091', '65588', '66538', '66537', '66922']
SURGERY_SACHURIGA = ['65165', '63383', '66539', '63385', '65091', '65588', '66538', '66537', '65283']
SURGERY_INGVILD = ['66922', '65622']
# Threshold of ``matlab_test_stat_si`` for a place cell, per session
SPATIAL_INFORMATION_THRESHOLD = {"A": 1.6517, "B": 1.9060, "C": 1.6501}


def label_units(unit_table, nwb_file):
    """Unit table of one session: the units of the NWB file with the labels of the session.

    The labelling of ``run_data_collections`` for one file. ``unit_table`` is
    ``nwb.units.to_dataframe()`` and needs the columns ``x``, ``y``, ``isi_violations_ratio``,
    ``l_ratio``, ``amplitude_median``, ``peak_to_valley``, ``firing_range``, ``matlab_speedScores``,
    ``matlab_acg_tau_rise``, ``matlab_reject_h0``, ``matlab_test_stat_si`` and ``matlab_maxfsize``.
    ``nwb_file`` is the file name, ``<animal>_<date>_<time>_<session>_phy_k_manual.nwb``.

    Added columns: ``animal_id``, ``session_id`` (the file name), ``session``, ``genotype``,
    ``experimenter``, ``sex``, ``ch`` (channel nearest to the unit, ``unit_location_ch``),
    ``unit_quality`` (``good`` where ``isi_violations_ratio`` <= 0.2, ``l_ratio`` <= 0.05 and
    ``amplitude_median`` <= -40, else ``bad``), and for the good units ``cell_type`` (by
    ``peak_to_valley`` and ``matlab_acg_tau_rise``), ``functional_cell_type`` and the group numbers
    ``cell_type_group_6_group`` and ``cell_type_group_2_group``. A good unit that falls in none of
    the three cell types (a missing value) is labelled ``nah_error``.
    """
    animal_id = nwb_file[:5]
    session_as = nwb_file.split('_phy')[0][-1]
    spi = SPATIAL_INFORMATION_THRESHOLD[session_as]
    sex = "M" if animal_id in MALE_ANIMALS else "F" if animal_id in FEMALE_ANIMALS else "Unknown"
    if animal_id in CONTROL_ANIMALS:
        plus = 0
        genotype = "NDNF-flp-/- and Pde1c -/-"
    elif animal_id in ABLATED_ANIMALS:
        plus = 1
        genotype = "NDNF-flp +/- and Pde1c +/-"
    else:
        raise ValueError(f"animal {animal_id} of {nwb_file} is in neither group")
    if animal_id in SURGERY_SACHURIGA:
        experimenter = "Sachuriga"
    elif animal_id in SURGERY_INGVILD:
        experimenter = "Ingvild Lynneberg Glærum"
    else:
        experimenter = "Unknown"

    # Lists to store unit classifications
    unit_quality = []
    cell_type = []
    functional_cell_type = []
    cell_type_group = []
    cell_type_group4 = []
    sessionss=[]
    ch=[]
    # Create a copy of unit_table with additional columns
    units_df = unit_table.copy()
    units_df['animal_id'] = animal_id
    units_df['session_id'] = nwb_file

    id = [0, 2, 4]
    unit_table = unit_table.reset_index(drop=True)
    for i in range(len(unit_table.index)):
        sessionss.append(session_as)
        unit_x = unit_table['x'][i]
        unit_y = unit_table['y'][i]
        ch.append(unit_location_ch(file_path=paths.probe_file(),x=unit_x,y=unit_y))

        if (unit_table['isi_violations_ratio'][i] <= 0.2 and 
            unit_table['l_ratio'][i] <= 0.05 and 
            unit_table['amplitude_median'][i] <= -40):
            unit_quality.append("good")

            # Classify cell type
            if unit_table['peak_to_valley'][i] <= 0.000425:
                cell_type.append("Narrow spike interneuron")
                cell_type_group.append(id[1] + plus)
                cell_type_group4.append(id[1] + plus)
                if unit_table['matlab_speedScores'][i] >= 0.3:
                    functional_cell_type.append("Speed cell")
                else:
                    functional_cell_type.append("normal_int")
            elif unit_table['peak_to_valley'][i] > 0.000425 and unit_table['matlab_acg_tau_rise'][i] >= 6:
                cell_type_group.append(id[2] + plus)
                cell_type_group4.append(id[1] + plus)
                cell_type.append("Wide Spike Interneurons")
                if unit_table['matlab_speedScores'][i] >= 0.3:
                    functional_cell_type.append("Speed cell")
                else:
                    functional_cell_type.append("normal_int")
            elif unit_table['peak_to_valley'][i] > 0.000425 and unit_table['matlab_acg_tau_rise'][i] < 6:
                cell_type_group.append(id[0] + plus)
                cell_type_group4.append(id[0] + plus)
                cell_type.append("Pyramidal cells")
                if (unit_table['matlab_reject_h0'][i] == 1 and 
                    unit_table['matlab_test_stat_si'][i] >= spi and 
                    unit_table['matlab_maxfsize'][i] >= 20 and 
                    unit_table['firing_range'][i] <= 10):
                    functional_cell_type.append("Place cell")
                else:
                    functional_cell_type.append("normal_py")
            else:
                cell_type.append("nah_error")
                cell_type_group.append("nah_error")
                cell_type_group4.append("nah_error")
                functional_cell_type.append("nah_error")
        else:
            cell_type_group.append("None")
            cell_type_group4.append("None")
            unit_quality.append("bad")
            cell_type.append("None")
            functional_cell_type.append("None")

    # Add classification columns to units_df
    units_df['unit_quality'] = unit_quality
    units_df['cell_type'] = cell_type
    units_df['functional_cell_type'] = functional_cell_type
    units_df['genotype'] = genotype
    units_df['experimenter'] = experimenter
    units_df['sex'] = sex
    units_df['cell_type_group_6_group'] = pd.Series(cell_type_group, index=units_df.index, dtype=object)
    units_df['cell_type_group_2_group'] = pd.Series(cell_type_group4, index=units_df.index, dtype=object)
    units_df['session'] = sessionss
    units_df['ch'] = ch
    return units_df



# ================================================================================================
# data_collections
# ================================================================================================
"""Collect the units of all NWB files into the all-units table and the per-file summary.

Needs the data to run; the data locations are read from `cr_ca1_analysis.paths`.
"""


def run_data_collections():
    # %% [0]
    import os 
    import pandas as pd
    from pynwb import NWBHDF5IO
    import os
    from pathlib import Path
    from pynwb.file import Subject
    from cr_ca1_analysis.unit_tables import unit_location_ch, convert_h5py_to_picklable
    import pynapple as nap
    from sklearn.preprocessing import MinMaxScaler
    import numpy as np

    # Output path for the summary table and unit tables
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

    # Initialize dictionaries and lists
    summary_data = {}
    file_data = []  # For files_df
    all_units_list = []  # For all_units_df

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
            day = nwbpath.split('/')[-1].split("_")[1]
            session_as = nwbpath.split('_phy')[0][-1]
            if session_as=="A":
                spi =  1.6517
            elif session_as=="B":
                spi = 1.9060
            elif session_as=="C":
                spi = 1.6501


            print(f"Using the session: {session_as} and the spi is: {spi}")
            print(f"Animal ID: {animal_id}")

            # Assign sex
            sex = "M" if animal_id in males else "F" if animal_id in females else "Unknown"

            if animal_id in target_prefixes_control:
                plus:int = 0
            elif animal_id in target_prefixes_exp:
                plus:int = 1

            # Initialize genotype and experimenter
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
                    nwb.experimenter = ("Sachuriga",)
                elif animal_id in surgry_ingvild:
                    nwb.experimenter = ("Ingvild Lynneberg Glærum",)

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
                    "Genotype": genotype,
                    "Experimenter": experimenter,
                    "Sessions": 0,
                    "Total Units": 0,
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
            summary_data[animal_id]["Total Units"] += total_units

            # Classify each unit
            units_df = label_units(unit_table, nwb_file)
            unit_quality = list(units_df['unit_quality'])
            cell_type = list(units_df['cell_type'])
            functional_cell_type = list(units_df['functional_cell_type'])
            genotype = units_df['genotype'].iloc[0] if genotype is None else genotype
            experimenter = units_df['experimenter'].iloc[0] if experimenter is None else experimenter
            units_df['genotype'] = genotype
            units_df['experimenter'] = experimenter
            summary_data[animal_id]["Good Units"] += unit_quality.count("good")
            summary_data[animal_id]["Narrow Spike Interneurons"] += cell_type.count("Narrow spike interneuron")
            summary_data[animal_id]["Wide Spike Interneurons"] += cell_type.count("Wide Spike Interneurons")
            summary_data[animal_id]["Pyramidal Cells"] += cell_type.count("Pyramidal cells")
            summary_data[animal_id]["Speed Cells"] += functional_cell_type.count("Speed cell")
            summary_data[animal_id]["Place Cells"] += functional_cell_type.count("Place cell")

            scaler = MinMaxScaler(feature_range=(0, 1))
            time = nwb.processing['Behavioral data']['Mid_brain_cords']['Mid_brain_cords'].timestamps[:]
            xy = nwb.processing['Behavioral data']['Mid_brain_cords']['Mid_brain_cords'].data[:]
            pos = np.column_stack((
                time,
                scaler.fit_transform(xy[:, 0].reshape(-1, 1)).flatten(),
                scaler.fit_transform(xy[:, 1].reshape(-1, 1)).flatten()
            ))
            lfp = nwb.processing['lfp_raw']['LFP']['lfp_raw'].data[:]
            lfp_times = nwb.processing['Behavioral data']['Head(snout2neck)_Direction']['lfp_times'].data[:]
            # Add file data for files_df
            file_data=[]
            file_data.append({
                'filename': nwb_file,
                'animal_id': animal_id,
                'session_id': nwb_file,
                'genotype': genotype,
                'experimenter': experimenter,
                'sex': sex,
                'unit_table': units_df,
                'pos':pos,
                'lfp_times':lfp_times,
                'lfp':lfp,
                'day': day,
                'session': session_as
                 #'npdata': npdata
            })
            files_df = pd.DataFrame(file_data)
            # Add to all_units_list for all_units_df
            output_path = paths.data("filre_with_table/")
            print(fr"save to {output_path}")
            all_units_output_file = os.path.join(output_path, fr"{animal_id}_{day}_{session_as}_units_table_withDLC.pkl")
            files_df.to_pickle(all_units_output_file)

            # Add columns to the NWB file
            if "unit_quality" not in nwb.units.colnames:
                nwb.units.add_column(name="unit_quality", description="values of unit_quality", data=unit_quality)
            if "cell Type" not in nwb.units.colnames:
                nwb.units.add_column(name="cell Type", description="values of cell_type", data=cell_type)
            if "functional Cell Type" not in nwb.units.colnames:
                nwb.units.add_column(name="functional Cell Type", description="values of functional_cell_type", data=functional_cell_type)

            io.write(nwb)

    # %% [1]
    # Author: Sachuriga
    # Purpose: Process CSV files and add their columns to corresponding NWB files

    import pandas as pd
    from pynwb import NWBHDF5IO
    import os

    target_prefixes_control= ['65165', '65091', '63383', '66539','65622','65283']
    target_prefixes_exp = ['65588', '63385', '66538', '66537','66922']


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

    # %% [2]
    # Create summary DataFrame
    summary_df = pd.DataFrame(list(summary_data.values()))
    summary_df = summary_df[[
        "Animal ID", "Sex", "Genotype", "Experimenter", "Sessions", "Total Units", "Good Units", 
        "Pyramidal Cells", "Narrow Spike Interneurons", "Wide Spike Interneurons", 
        "Speed Cells", "Place Cells"
    ]]

    # Create files DataFrame with unit tables
    files_df = pd.DataFrame(file_data)

    # Create all units DataFrame
    all_units_df = pd.concat(all_units_list, ignore_index=True)

    # Save summary table
    summary_output_file = os.path.join(output_path, "animal_summary_table.xlsx")
    summary_df.to_excel(summary_output_file, index=False)
    print(f"Summary table saved to {summary_output_file}")

    # Save files DataFrame as pickle (contains DataFrame objects)
    files_output_file = os.path.join(output_path, "files_with_unit_tables.pkl")

    # Save all units DataFrame
    all_units_output_file = os.path.join(output_path, "all_units_table.pkl")
    all_units_df.to_pickle(all_units_output_file)
    print(f"All units table saved to {all_units_output_file}")

    # Print summaries
    print("\nSummary Table:")
    print(summary_df)
    print("\nFiles DataFrame (without unit_table column):")
    print(files_df[['filename', 'animal_id', 'genotype', 'experimenter', 'sex']])
    print("\nAll Units DataFrame shape:", all_units_df.shape)
    print("First few rows of All Units DataFrame:")
    print(all_units_df.head())
    print("\nNumber of files processed:", len(files_df))
    print("Total number of units:", len(all_units_df))

    print("Processing complete!")

    # %% [3]
    all_units_output_file = os.path.join(output_path, "all_units_table.pkl")
    files_df.to_pickle(files_output_file)

    # %% [4]
    import os
    file_path = paths.project('tables/files_with_unit_tables.pkl')
    if os.path.exists(file_path):
        size = os.path.getsize(file_path)
        print(f"File exists. Size: {size} bytes")
    else:
        print("File does not exist at the specified path.")

    # %% [5]
    import pickle

    file_path = paths.project('tables/files_with_unit_tables.pkl')
    try:
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
        print("File loaded successfully with pickle.")
    except EOFError:
        print("EOFError: The file is empty or corrupted.")
    except Exception as e:
        print(f"An error occurred: {e}")


STEPS = ("data_collections",)


if __name__ == "__main__":
    from cr_ca1_analysis import command_line

    raise SystemExit(command_line("unit_tables"))
