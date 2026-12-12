"""The data locations come from the environment, from paths.json, or from defaults."""
import json

import pytest

from cr_ca1_analysis import paths

VARIABLES = ["CR_CA1_DATA_ROOT", "CR_CA1_PROJECT_DIR", "CR_CA1_OUTPUT_DIR", "CR_CA1_TEMP_DIR",
             "CR_CA1_PATHS_FILE"]


@pytest.fixture
def clean(monkeypatch, tmp_path):
    for name in VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    # an empty configuration file keeps a developer's own paths.json out of the test
    empty = tmp_path / "empty.json"
    empty.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("CR_CA1_PATHS_FILE", str(empty))
    return tmp_path


def test_defaults(clean):
    assert paths.data("nwb") == "data/nwb"
    assert paths.project("tables/x.pkl") == "data/CR_CA1_paper/tables/x.pkl"
    assert paths.output("fig3.png") == "output/fig3.png"
    assert paths.temp() == "output/temp"


def test_environment_wins(clean, monkeypatch):
    config = clean / "paths.json"
    config.write_text(json.dumps({"data_root": "from_json", "output_dir": "out_json"}), encoding="utf-8")
    monkeypatch.setenv("CR_CA1_PATHS_FILE", str(config))
    assert paths.data("a") == "from_json/a"
    assert paths.project() == "from_json/CR_CA1_paper"
    monkeypatch.setenv("CR_CA1_DATA_ROOT", "from_env")
    assert paths.data("a") == "from_env/a"
    assert paths.output() == "out_json"


def test_trailing_separator_is_kept(clean):
    assert paths.project("tables/") == "data/CR_CA1_paper/tables/"


def test_probe_file_is_shipped():
    with open(paths.probe_file(), encoding="utf-8") as handle:
        assert "channel_groups" in handle.read()


def test_unknown_location():
    with pytest.raises(KeyError):
        paths.location("nowhere")
