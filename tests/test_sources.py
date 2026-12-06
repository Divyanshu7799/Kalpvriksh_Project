from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import machineguard.live
from machineguard.data.cwru_replay import CWRUCatalog, CWRUReplaySource
from machineguard.live.sources import ArrayStreamSource, SignalBlock


def recordings():
    return [
        {"name": "a", "signal": np.arange(10.0), "rpm": 1.0},
        {"name": "b", "signal": np.arange(7.0), "rpm": 2.0},
    ]


def test_blocks_are_whole_in_order_and_carry_their_name_and_speed():
    blocks = list(ArrayStreamSource(recordings(), block_samples=4).blocks())
    assert [b.source for b in blocks] == ["a", "a", "b"]
    assert blocks[1].samples.tolist() == [4, 5, 6, 7] and blocks[2].rpm == 2.0
    assert isinstance(blocks[0], SignalBlock)


def test_a_source_can_be_read_again_from_the_start():
    source = ArrayStreamSource(recordings(), block_samples=4)
    assert len(list(source.blocks())) == len(list(source.blocks())) == 3


def test_a_block_size_of_zero_is_refused():
    with pytest.raises(ValueError):
        ArrayStreamSource(recordings(), block_samples=0)


# --- the CWRU adapter: the only place that knows the file layout ---------------------------------
def write_cwru_files(tmp_path):
    pd.DataFrame(
        {
            "source_file": ["data\\raw\\cwru\\BF\\118.mat", "data/raw/cwru/norml/97.mat"],
            "output_file": ["BF_118_DE.npy", "norml_97_DE.npy"],
        }
    ).to_csv(tmp_path / "manifest.csv", index=False)
    pd.DataFrame(
        {
            "file": ["118.mat", "97.mat"],
            "fault_type": ["B", "Normal"],
            "size_in": [0.007, 0],
            "load_hp": [0, 0],
            "rpm": [1797, 1750],
        }
    ).to_csv(tmp_path / "labels.csv", index=False)
    np.save(tmp_path / "BF_118_DE.npy", np.arange(12.0))
    np.save(tmp_path / "norml_97_DE.npy", np.arange(8.0))
    return CWRUCatalog(tmp_path / "manifest.csv", tmp_path / "labels.csv", processed_dir=tmp_path)


def test_the_catalog_finds_a_recording_by_its_processed_name(tmp_path):
    recording = write_cwru_files(tmp_path).recording("norml_97_DE")
    assert recording["name"] == "norml_97_DE" and recording["rpm"] == 1750.0 and len(recording["signal"]) == 8


def test_an_unknown_recording_name_lists_names_that_exist(tmp_path):
    with pytest.raises(ValueError, match="BF_118_DE"):
        write_cwru_files(tmp_path).recording("nope")


def test_the_cwru_replay_source_streams_the_named_recordings_in_order(tmp_path):
    catalog = write_cwru_files(tmp_path)
    blocks = list(CWRUReplaySource(catalog, ["norml_97_DE", "BF_118_DE"], block_samples=4).blocks())
    assert [b.source for b in blocks] == ["norml_97_DE", "norml_97_DE", "BF_118_DE", "BF_118_DE", "BF_118_DE"]


# --- the boundary this refactor exists to keep ---------------------------------------------------
def test_the_live_package_knows_nothing_about_cwru_files():
    live_dir = Path(machineguard.live.__file__).parent
    offenders = [
        path.name
        for path in live_dir.glob("*.py")
        if any(
            word in path.read_text(encoding="utf-8").lower() for word in ("cwru", "processed_manifest", "labels.csv")
        )
    ]
    assert offenders == []
