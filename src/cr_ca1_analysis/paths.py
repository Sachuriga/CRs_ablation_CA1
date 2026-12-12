"""Locations of the data and of the output.

No module of this repository holds an absolute path. Every module asks this one.
The locations are read, in this order, from

1. environment variables,
2. a ``paths.json`` file (not tracked by git; see ``paths.example.json``),
3. defaults relative to the current working directory.

- ``data_root`` (environment variable ``CR_CA1_DATA_ROOT``), default ``data``
- ``project_dir`` (``CR_CA1_PROJECT_DIR``), default ``<data_root>/CR_CA1_paper``
- ``output_dir`` (``CR_CA1_OUTPUT_DIR``), default ``output``
- ``temp_dir`` (``CR_CA1_TEMP_DIR``), default ``<output_dir>/temp``

``paths.json`` is looked for at the path given by ``CR_CA1_PATHS_FILE``, then in
the current working directory, then at the root of a source checkout.

``data_root`` is the folder with the recordings and their derivatives
(``Ephys_Recording/CR_CA1``, ``Ephys_Vedio/CR_CA1``, ``nwb``, ``file_with_table``).
``project_dir`` is the folder with the tables that the analyses write and the
figures read (``tables/``). ``output_dir`` receives figures and statistics tables.

All functions return ``str`` and never check that the location exists.
"""
import json
import os
from pathlib import Path

_ENV = {
    "data_root": "CR_CA1_DATA_ROOT",
    "project_dir": "CR_CA1_PROJECT_DIR",
    "output_dir": "CR_CA1_OUTPUT_DIR",
    "temp_dir": "CR_CA1_TEMP_DIR",
}


def _config_file():
    candidates = []
    if os.environ.get("CR_CA1_PATHS_FILE"):
        candidates.append(Path(os.environ["CR_CA1_PATHS_FILE"]))
    candidates.append(Path.cwd() / "paths.json")
    candidates.append(Path(__file__).resolve().parents[2] / "paths.json")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _config():
    config_file = _config_file()
    if config_file is None:
        return {}
    with open(config_file, encoding="utf-8") as handle:
        return json.load(handle)


def _join(root, relative):
    root = str(root)
    if not relative:
        return root
    return root.rstrip("/\\") + "/" + str(relative)


def location(key):
    """Return the configured location for ``key`` (see the module docstring)."""
    if key not in _ENV:
        raise KeyError(f"unknown location {key!r}; known: {sorted(_ENV)}")
    value = os.environ.get(_ENV[key])
    if value:
        return value
    value = _config().get(key)
    if value:
        return str(value)
    if key == "data_root":
        return "data"
    if key == "project_dir":
        return _join(location("data_root"), "CR_CA1_paper")
    if key == "output_dir":
        return "output"
    return _join(location("output_dir"), "temp")


def data(relative=""):
    """Path below the data root (recordings, videos, NWB files, unit tables)."""
    return _join(location("data_root"), relative)


def project(relative=""):
    """Path below the project folder (the tables shared by analyses and figures)."""
    return _join(location("project_dir"), relative)


def output(relative=""):
    """Path below the output folder (figures, statistics tables)."""
    return _join(location("output_dir"), relative)


def temp(relative=""):
    """Path below the folder for temporary files."""
    return _join(location("temp_dir"), relative)


def probe_file():
    """Path of the probe layout shipped with the package."""
    return str(Path(__file__).resolve().parent / "data" / "ASSY-236-F.prb")
