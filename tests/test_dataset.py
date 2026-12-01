import json
import subprocess
import sys
import numpy as np
import pytest
from config import load_config
from schema import FAULT_LABELS
from simulation.generate_dataset import generate_dataset
from simulation.fault_models import generate_run


def test_serialization_and_overwrite(tmp_path):
    config = load_config()
    config["simulation"].update(runs_per_condition=1, cycles_per_run=3)
    output = tmp_path / "dataset"
    manifest = generate_dataset(config, output)
    assert json.loads((output / "manifest.json").read_text()) == manifest
    assert [r["fault"] for r in manifest["runs"]] == list(FAULT_LABELS)
    assert len({r["seed"] for r in manifest["runs"]}) == 4
    for entry in manifest["runs"]:
        expected = generate_run(config, entry["fault"], entry["run_id"], entry["seed"])
        with np.load(output / entry["archive"], allow_pickle=False) as saved:
            assert set(saved.files) == {"vibration", "current", "temperature", "cycle", "elapsed_seconds", "severity"}
            for key in saved.files:
                np.testing.assert_array_equal(saved[key], getattr(expected, key))
    with pytest.raises(FileExistsError):
        generate_dataset(config, output)
    assert generate_dataset(config, output, overwrite=True) == manifest
    (output / "notes.txt").write_text("keep me")
    with pytest.raises(ValueError, match="unrelated"):
        generate_dataset(config, output, overwrite=True)
    assert (output / "notes.txt").read_text() == "keep me"


def test_cli_and_stale_archive_cleanup(tmp_path):
    output = tmp_path / "cli"
    command = [sys.executable, "-m", "simulation.generate_dataset", "--output", str(output),
               "--runs-per-condition", "2", "--cycles-per-run", "2"]
    subprocess.run(command, check=True, capture_output=True)
    assert len(list(output.glob("*.npz"))) == 8
    assert subprocess.run(command, capture_output=True).returncode != 0
    config = load_config()
    config["simulation"].update(runs_per_condition=1, cycles_per_run=2)
    generate_dataset(config, output, overwrite=True)
    assert len(list(output.glob("*.npz"))) == 4
