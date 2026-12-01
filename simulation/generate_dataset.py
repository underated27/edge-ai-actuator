"""Run with python -m simulation.generate_dataset from the project root."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile
import numpy as np
from config import DEFAULT_PATH, load_config, validate_config
from schema import FAULT_LABELS
from simulation.fault_models import generate_run


def generate_dataset(config, output, overwrite=False):
    """Stage a dataset before publishing; never recursively delete user folders.

    Overwrite replaces generated files only. Unknown files in an existing output
    directory are rejected, preventing accidental replacement of unrelated data.
    """
    config = validate_config(config)
    output = Path(output)
    allowed = {"manifest.json", ".gitkeep"}
    if output.exists():
        if not overwrite:
            raise FileExistsError(f"{output} exists; pass --overwrite explicitly")
        if not output.is_dir() or output.is_symlink():
            raise ValueError("output must be a regular directory")
        manifest_path = output / "manifest.json"
        if manifest_path.exists():
            old = json.loads(manifest_path.read_text())
            for run in old["runs"]:
                name = run["archive"]
                if Path(name).name != name or not name.endswith(".npz"):
                    raise ValueError("unsafe archive path in existing manifest")
                allowed.add(name)
        if any(p.name not in allowed or not p.is_file() or p.is_symlink() for p in output.iterdir()):
            raise ValueError("output contains unrelated files; choose a new destination")
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format_version": 1, "config": config,
        "units": {"vibration": "arbitrary amplitude", "current": "A", "temperature": "degC", "elapsed_seconds": "s", "cycle": "cycle"},
        "sensor_arrays": ["vibration", "current", "temperature"],
        "annotation_arrays": ["cycle", "elapsed_seconds", "severity"],
        "runs": [],
    }
    s = config["simulation"]
    seeds = np.random.SeedSequence(s["seed"]).spawn(len(FAULT_LABELS) * s["runs_per_condition"])
    with tempfile.TemporaryDirectory(prefix=".dataset-", dir=output.parent) as staging:
        staging = Path(staging)
        for fault in FAULT_LABELS:
            for index in range(s["runs_per_condition"]):
                run_id = f"{fault}_{index:03d}"
                seed = int(seeds[len(manifest["runs"])].generate_state(1, dtype=np.uint64)[0])
                run = generate_run(config, fault, run_id, seed)
                filename = f"{run_id}.npz"
                np.savez_compressed(staging / filename, **{
                    name: getattr(run, name) for name in
                    ("vibration", "current", "temperature", "cycle", "elapsed_seconds", "severity")
                })
                manifest["runs"].append({"run_id": run_id, "fault": fault, "seed": seed,
                                         "archive": filename, "metadata": run.metadata})
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        output.mkdir(exist_ok=True)
        # Generation failures leave the old dataset untouched. Publication replaces
        # individual files; it is not transactional against power loss/concurrent writers.
        for file in staging.iterdir():
            shutil.move(str(file), str(output / file.name))
        if overwrite:
            current = {r["archive"] for r in manifest["runs"]}
            for name in allowed - current - {"manifest.json", ".gitkeep"}:
                (output / name).unlink(missing_ok=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--output", type=Path, default=Path("data/raw/default"))
    parser.add_argument("--runs-per-condition", type=int)
    parser.add_argument("--cycles-per-run", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    for name in ("runs_per_condition", "cycles_per_run", "seed"):
        if getattr(args, name) is not None:
            config["simulation"][name] = getattr(args, name)
    try:
        manifest = generate_dataset(config, args.output, args.overwrite)
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))
    print(f"Wrote {len(manifest['runs'])} runs to {args.output.resolve()}")


if __name__ == "__main__":
    main()
