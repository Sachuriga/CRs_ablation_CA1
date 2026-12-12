# CRs_ablation_CA1

Code of the paper on the ablation of Cajal-Retzius cells and its effect on hippocampal CA1:
the data preprocessing and analysis, and the code that draws the figures.

## Layout
```
src/cr_ca1_analysis/   from raw recordings to the numbers
    paths.py            the only place that knows where data and output are
    nwb_conversion.py   Open Ephys recordings and DeepLabCut tracking to NWB, LFP extraction,
                        quality metrics, properties appended to the NWB files
    unit_tables.py      table helpers; one unit table per session
    layers.py           ripple channel of each shank; deep and superficial cells
    cell_types.py       cell types; speed scores
    spatial.py          library (rate maps, fields, spatial scores, speed filtering) and the
                        place-cell measures
    place_fields.py     circular statistics, theta phase precession, in-field and out-of-field firing
    lfp.py              band power, gamma events, theta-gamma coupling, theta-cycle averages
    spike_gamma.py      phase locking of spikes to gamma
    behaviour.py        locomotion in the open field
    statistics.py       mixed-effects models, the rows of the statistics table, the cell counts
    data/               probe layout (ASSY-236-F.prb)
src/cr_ca1_figures/    one module per figure
tests/                 unit tests and the rules of this repository
```

A module of `cr_ca1_analysis` holds steps (see "Pipeline"); each step is a function `run_<step>()`.
`python -m cr_ca1_analysis.lfp` lists the steps of a module and
`python -m cr_ca1_analysis.lfp gamma_bands_session_a` runs one. Below, a step is written as what
follows `python -m`, for example `cr_ca1_analysis.lfp gamma_bands_session_a`. A figure module has a
`main()` and is run with `python -m cr_ca1_figures.fig3`. Importing a module runs nothing.

## Installation

```bash
pip install -e .            # core: what the unit tests need
pip install -e ".[all]"     # everything the analysis and figure modules import from PyPI
pip install -e ".[dev]"     # pytest and ruff
```

The extras are `nwb` (conversion to NWB, preprocessing, quality metrics), `analysis`, `atlas`
(the outlines of S3 Fig, panels C-D) and `all`.
`cr_ca1_analysis.layers ripple_detections_non_move` also imports `cnn` from the CNN-ripple source
code, which is not on PyPI and must be put on the Python path separately.

## Data locations

The code holds no absolute path. `cr_ca1_analysis.paths` reads the locations from environment
variables, or from a `paths.json` file (copy `paths.example.json`; `paths.json` is not tracked):

| key in `paths.json` | environment variable | default | content |
|---|---|---|---|
| `data_root` | `CR_CA1_DATA_ROOT` | `data` | recordings and derivatives: `Ephys_Recording/CR_CA1`, `Ephys_Vedio/CR_CA1`, `nwb`, `file_with_table` |
| `project_dir` | `CR_CA1_PROJECT_DIR` | `<data_root>/CR_CA1_paper` | `tables/`, written by the analyses and read by the figures |
| `output_dir` | `CR_CA1_OUTPUT_DIR` | `output` | figures and statistics tables |
| `temp_dir` | `CR_CA1_TEMP_DIR` | `<output_dir>/temp` | temporary files |

`paths.json` is looked for at the path in `CR_CA1_PATHS_FILE`, then in the working directory,
then at the root of a source checkout.

The per-session unit tables (`file_with_table/ripple_ch`) are addressed below `data_root` in most
analysis modules and below `project_dir` in the figure modules and a few analysis modules.

## Figures and tables of the paper

This repository covers the in vivo electrophysiology of the paper. The modules need the data to
run. Run from this repository against the data: pipeline steps 12-16, all steps of
`cr_ca1_analysis.statistics`, and the figure modules except `cr_ca1_figures.fig4`. `fig3`,
`suppfig6`, the 30-48 and 60-120 Hz table of step 12 and the rows of S1 Table written by
`sensitivity_stats_rows`, `spike_gamma_stats_rows` and `speed_coding_stats_rows` came out equal to
the paper's files. In `suppfig3`, `suppfig4` and `suppfig5` the horizontal jitter of the points is
not seeded, so the points differ from run to run. Pipeline steps 1-11 and `fig4` have not been run to
their end in this repository; most of them need the NWB files. Tables are files below `project_dir/tables` unless
another folder is given.

| In the paper | Module | Tables read | Written by |
|---|---|---|---|
| Fig 3, LFP in CA1 | `cr_ca1_figures.fig3`; its tests are those of `cr_ca1_analysis.lfp gamma_bands_session_a` | `lfp_with_gamma_event_coupling.pkl`; `lfp_sessionA_schomburg_30_48__60_120.pkl`; `fig3_grand_avg_sessionA.npz` in the output folder | `cr_ca1_analysis.lfp lfp`; `cr_ca1_analysis.lfp gamma_bands_session_a`, then `cr_ca1_analysis.lfp gamma_table_session_a`; `cr_ca1_analysis.lfp theta_cycle_grand_average`, then `cr_ca1_analysis.lfp sr_gamma_on_py_theta` |
| Fig 4, deep and superficial CA1 pyramidal cells | `cr_ca1_figures.fig4` | `functional_properties_with_python_measurements_pycirc.pkl`; the per-session unit tables `file_with_table/ripple_ch/*_units_table_withDLC.pkl`; the NWB files; the rate-map images `Results/rate map histogram/.../*.png` in the output folder, written by `cr_ca1_analysis.cell_types functional_cell_types` | `cr_ca1_analysis.place_fields phase_precession_bandpass_extended` and `cr_ca1_analysis.place_fields visualize_precession`; `cr_ca1_analysis.layers ripple_detections_non_move`, `cr_ca1_analysis.layers deep_superficial` and `cr_ca1_analysis.cell_types functional_cell_types`; `cr_ca1_analysis.nwb_conversion main_create_nwb` |
| S3 Fig, panels E-N, open-field locomotion | `cr_ca1_figures.suppfig3` | `speed_analysis_results.pkl` | `cr_ca1_analysis.behaviour locomotion`, which writes it to `data_root/nwb/test4neo/test` |
| S3 Fig, panels C-D, probe targeting and units per shank | `cr_ca1_figures.suppfig3_cd`, after `cr_ca1_figures.suppfig3_outlines` | `4depth.pkl`; `ccf_outlines.npz` in the output folder | `cr_ca1_analysis.layers deep_superficial`; `cr_ca1_figures.suppfig3_outlines`, which traces the outlines from the annotation volume of the Allen CCFv3 through `brainglobe-atlasapi` |
| S4 Fig, unit quality and cell types | `cr_ca1_figures.suppfig4` | `functional_properties_with_python_measurements_with_stability.pkl` | `cr_ca1_analysis.spatial functional_place_cells` |
| S5 Fig, panels A-K, in-field and out-of-field firing | `cr_ca1_figures.suppfig5` | `functional_properties_with_python_measurements_pycirc_infield.pkl` | `cr_ca1_analysis.place_fields compute_infield_outfield` |
| S5 Fig, panels L-S, spike-gamma phase locking | `cr_ca1_figures.suppfig5_ls` | `deep_sup_spike_gamma_locking.csv` and `spike_gamma_examples_cache.pkl`, both in the output folder | `cr_ca1_analysis.spike_gamma spike_gamma_locking`; `cr_ca1_analysis.spike_gamma spike_gamma_examples` |
| S6 Fig, interneuron specificity | `cr_ca1_figures.suppfig6`, which writes `suppfig6_interneuron_speed_coding`; its tests are those of `cr_ca1_analysis.statistics speed_coding_stats_rows` | `functional_properties_with_python_measurements.pkl`, through `cr_ca1_analysis.statistics speed_coding_stats` | `cr_ca1_analysis.cell_types functional_cell_types`; the speed columns by `cr_ca1_analysis.cell_types speed_scores` |
| S1 Table, statistics | `cr_ca1_analysis.statistics generate_stats_tables`, with `cr_ca1_analysis.statistics mixed_effects_stats` and `cr_ca1_analysis.statistics speed_coding_stats` | `functional_properties_with_python_measurements_pycirc_infield.pkl`; `functional_properties_with_python_measurements.pkl`; `lfp_with_gamma_event_coupling.pkl` | `cr_ca1_analysis.place_fields compute_infield_outfield`; `cr_ca1_analysis.cell_types functional_cell_types` and `cr_ca1_analysis.cell_types speed_scores`; `cr_ca1_analysis.lfp lfp` |
| S1 Table, firing rate and speed coding of S6 Fig | `cr_ca1_analysis.statistics speed_coding_stats_rows` | `functional_properties_with_python_measurements.pkl` | `cr_ca1_analysis.cell_types functional_cell_types` and `cr_ca1_analysis.cell_types speed_scores` |
| S1 Table, sensitivity of Fig 3 to the frequency band and to the statistical unit | `cr_ca1_analysis.statistics lfp_band_decomposition`, then `cr_ca1_analysis.statistics sensitivity_stats_rows`; `cr_ca1_analysis.lfp gamma_bands_session_a` for the bands of Fig 3 | `lfp_with_gamma_event_coupling.pkl` | `cr_ca1_analysis.lfp lfp` |
| S1 Table, spike-gamma phase locking of S5 Fig, panels P-S, its correction for multiple comparisons and its in-field control | `cr_ca1_analysis.statistics spike_gamma_stats_rows`; `cr_ca1_analysis.statistics sensitivity_stats_rows` | `deep_sup_spike_gamma_locking.csv`, `infield_outfield_spike_gamma.csv` and `fig3_band_decomposition.json`, in the output folder | `cr_ca1_analysis.spike_gamma spike_gamma_locking`; `cr_ca1_analysis.spike_gamma infield_spike_gamma`; `cr_ca1_analysis.statistics lfp_band_decomposition` |
| S1 Fig, panel H, CR-cell density | `cr_ca1_analysis.statistics crs_counting` | `CRs_counting.xlsx`, the cell counts | no module; the counts are data |

`generate_stats_tables` writes the rows of the spatial-coding measures of Fig 4 (genotype within
each layer, and the genotype-by-layer interaction), of the composite index and of speed coding;
`cr_ca1_analysis.statistics mixed_effects_stats` prints LFP models for the columns of the
LFP table, that is for the bands of `cr_ca1_analysis.lfp lfp` (20-40 and 40-90 Hz, written there as
(20, 41) and (39, 91)). The bands of Fig 3 are slow gamma 30-48 Hz and mid gamma 60-120 Hz: their
values and tests come from `cr_ca1_analysis.lfp gamma_bands_session_a`, and the figure module fits the
same mixed model again for the p-values it draws. `sensitivity_stats_rows`,
`spike_gamma_stats_rows` and `speed_coding_stats_rows` write their rows of S1 Table as CSV files with the columns of that table;
`lfp_band_decomposition` holds the values of the first of them and gives the 20-40 and 40-90 Hz rows
twice: computed again, and from the columns of the LFP table.
`crs_counting` is given to S1 Fig, panel H, by its content (it compares cell counts); the code
does not name the panel; it writes `counting.pdf` to the working directory.

## Pipeline

The steps behind the tables above, in the order of their dependencies. Each step reads what the
steps before it write.

1. `cr_ca1_analysis.nwb_conversion main_create_nwb`: for each sorted session, quality metrics and export
   to phy (`cr_ca1_analysis.nwb_conversion quality_metrix`), the metrics and unit locations merged
   into `cluster_info.tsv` (`cr_ca1_analysis.nwb_conversion add_wfcor`), LFP extraction
   (`cr_ca1_analysis.nwb_conversion down_sample_lfp`) and the NWB file with units, tracking and LFP
   (`cr_ca1_analysis.nwb_conversion nwbPHYnOPHYS`). `cr_ca1_analysis.nwb_conversion extract_lfp` is an
   earlier LFP extraction; it is the only step that writes `lfp_car.npy`, which
   the function `add_lfp2nwb` reads. `cr_ca1_analysis.nwb_conversion load_data`,
   `cr_ca1_analysis.nwb_conversion Get_positions`, `cr_ca1_analysis.nwb_conversion get_potential_merge`
   and `cr_ca1_analysis.nwb_conversion extract_wf` run single parts of the conversion on their own.
2. `cr_ca1_analysis.nwb_conversion append_property2nwb` and `cr_ca1_analysis.unit_tables data_collections`: add
   the columns of the per-session CSV files to the NWB files (as `matlab_*` columns), label the
   units and write one unit table per session. No module here writes the CSV files.
3. `cr_ca1_analysis.layers ripple_detections_non_move`: ripple detection during immobility; adds
   the channel with the strongest ripples on each shank to the per-session unit tables.
4. `cr_ca1_analysis.layers deep_superficial`: depth of each unit relative to that
   channel; deep and superficial cells.
5. `cr_ca1_analysis.cell_types functional_cell_types`: joins the per-session unit tables, fits
   the autocorrelograms and classifies the cell types by trough-to-peak and autocorrelogram rise
   time; writes `functional_properties_with_python_measurements.pkl`.
6. `cr_ca1_analysis.spatial functional_place_cells`: spatial information, sparsity, fields,
   stability, coherence and the shuffling test; writes the `_with_stability` table.
7. `cr_ca1_analysis.cell_types speed_scores`: speed score of each unit and its shuffles; writes
   them back into `functional_properties_with_python_measurements.pkl`.
8. `cr_ca1_analysis.place_fields phase_precession_bandpass_extended` writes the `_pycirc` table
   from the `_with_stability` table; `cr_ca1_analysis.place_fields visualize_precession` removes
   its duplicate columns. Theta phase of spikes is not a result of the paper; the two modules are
   here because they write the table that Fig 4 reads.
9. `cr_ca1_analysis.place_fields compute_infield_outfield`: in-field and out-of-field rates; writes the
   `_pycirc_infield` table.
10. `cr_ca1_analysis.lfp lfp`: band power, gamma episodes, theta phase of gamma and theta-gamma
    coupling per session; writes `lfp_with_gamma_event_coupling.pkl`.
11. `cr_ca1_analysis.behaviour locomotion`: speed, distance and occupancy per session; writes
    `speed_analysis_results.pkl`.
12. `cr_ca1_analysis.lfp gamma_bands_session_a`: for session A and several sets of gamma bands,
    band power, gamma events and theta-gamma coupling per shank, from the LFP that step 10 stored,
    and the mixed models (animal as random intercept); writes `lit_bands_sessionA_means.csv`,
    `lit_bands_sessionA_pershank.pkl` and `lit_bands_results.json` to the output folder.
    `cr_ca1_analysis.lfp gamma_table_session_a` then writes the 30-48 and 60-120 Hz values as
    `lfp_sessionA_schomburg_30_48__60_120.pkl` below `project_dir/tables`.
13. `cr_ca1_analysis.lfp theta_cycle_grand_average`: theta-cycle spectrograms and phase-amplitude
    comodulograms of session A, averaged per genotype; writes `fig3_grand_avg_sessionA.npz` to the
    output folder. `cr_ca1_analysis.lfp sr_gamma_on_py_theta` adds to that file the
    stratum-radiatum gamma against the pyramidal-layer theta of the same shank.
14. `cr_ca1_analysis.spike_gamma spike_gamma_locking`: phase locking of the session A pyramidal
    units to slow and mid gamma (pairwise phase consistency, Rayleigh test), from the `_pycirc_infield`
    table and the LFP table; writes `deep_sup_spike_gamma_locking.csv` and `.pkl` to the output folder.
15. `cr_ca1_analysis.spike_gamma infield_spike_gamma`: the same for in-field and for out-of-field
    spikes (also reads `speed_analysis_results.pkl`); writes `infield_outfield_spike_gamma.csv`.
    `cr_ca1_analysis.spike_gamma spike_gamma_examples`: phases and traces of the example cells;
    writes `spike_gamma_examples_cache.pkl`.
16. `cr_ca1_analysis.statistics lfp_band_decomposition`: the measures of Fig 3 for other bands and
    with the recording or the animal as unit; writes `fig3_band_decomposition.json` to the output
    folder (reads `deep_sup_spike_gamma_locking.csv` of step 14).

`cr_ca1_figures.suppfig5` writes panels A-K of S5 Fig as `suppfig5_in_out_field.pdf`, and
`cr_ca1_figures.suppfig5_ls` panels L-S as `suppfig5_ls`. For each of `suppfig5_in_out_field.pdf`,
`.svg` and `.png` that is in the output folder, `suppfig5_ls` also writes the two parts joined, as
`suppfig5_full` in that format; no module here writes the `.svg` and the `.png` of panels A-K.

Some locations differ between the step that writes and the step that reads, so files have to be
moved by hand: the NWB files are written to `data_root/nwb` and read from `data_root/nwb/test4neo`
(from `data_root/nwb/test4neo/NWBs` in `speed_scores` and in a part of `functional_place_cells`,
and from `data_root/nwb` in `compute_infield_outfield`);
`data_collections` writes the unit tables to `data_root/filre_with_table` and
`ripple_detections_non_move` reads them from `data_root/file_with_table`; and
`speed_analysis_results.pkl` (see the table above).

## Not covered

- Figs 1 and 2 and the supplementary figures not listed above: they are not in vivo
  electrophysiology.
- Panels A-B of S3 Fig (histology).
- The S1 Table file itself: the modules write the rows as CSV files and do not assemble the table.

## Known limits
The steps were converted from notebooks with the order of the cells kept. Where a notebook used
a name before the cell that defines it, the line is marked `# noqa: F821` and raises `NameError`
when it is reached:

| Step | Line of the module | Name | Effect |
|---|---|---|---|
| `cr_ca1_analysis.layers ripple_detections_non_move` | 157-159 | `process_swr_analysis` (defined at line 442) | inside a `try`; the error is caught and the unit table of line 178 is not written |
| `cr_ca1_analysis.layers ripple_detections_non_move` | 309-311 | `process_swr_analysis` | the step stops |
| `cr_ca1_analysis.spatial functional_place_cells` | 2413, 2432, 2549, 2575 | `coherence` (defined at line 2591), `shuffule_spi_test` (line 2650) | the step stops at line 2413, before it writes its table |
| `cr_ca1_analysis.nwb_conversion Get_positions` | 523 | `path`, `UD` | only this step fails; the functions that the conversion uses are not affected |
| `cr_ca1_analysis.spatial` (a function, no step) | 2186 | `normalize` (never imported) | `plot_head_direction_rate` fails when called with `normalization=True` |

`cr_ca1_analysis.layers deep_superficial`, run on the unit tables of the paper, rewrites the
per-session tables and then stops at line 598 with an `IndexError`, before it writes `4depth.pkl`.

`pycircstat`, which `cr_ca1_analysis.place_fields` imports, could not be imported under
Python 3.13 (it needs the `nose` package); the unit test of the phase-precession functions is
skipped there.

## Checks

```bash
pip install -e ".[dev]"
ruff check .
pytest -q
```

`tests/test_repo_rules.py` holds the rules of the repository: the layout (two flat packages, the
kinds of file and the top-level entries that may be tracked), no notebooks, no absolute paths, no
data or image files, no code for documents of the manuscript, the licence, the steps and the
command line of the analysis modules, nothing run on import, and that the table of figures and the
list of pipeline steps above name every step and only what exists. The other tests are the unit
tests of the spatial analyses and of the data locations.

## Data availability

The in vivo electrophysiology data are openly available at DataverseNO,
https://doi.org/10.18710/RBQOAC. No data are included in this repository.

## Licence

MIT, see `LICENSE`.
