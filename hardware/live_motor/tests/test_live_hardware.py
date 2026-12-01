import subprocess
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module", params=[16, 20])
def live_firmware(request, tmp_path_factory):
    output = tmp_path_factory.mktemp(f"live-{request.param}") / "firmware"
    subprocess.run([
        "c++", "-std=c++11", "-O2", "-Wall", "-Wextra", "-Werror",
        "-fno-fast-math", "-ffp-contract=off",
        f"-DACTUATOR_LCD_COLUMNS={request.param}",
        "-I", str(ROOT / "tests/hardware_stubs"), "-I", str(ROOT / "embedded"),
        str(ROOT / "tests/cpp/live_hardware_host.cpp"), "-o", str(output),
    ], check=True, capture_output=True, text=True)
    return output


@pytest.mark.parametrize("case", [
    "boot", "acquisition", "risk", "reference", "trend", "timing",
    "current_fault", "lcd_messages", "lcd_screens", "dataset", "dataset_fault",
])
def test_physical_firmware(live_firmware, case):
    result = subprocess.run([str(live_firmware), case], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    if case.startswith("dataset"):
        from motor5v.capture import parse_record, to_row
        record = parse_record(result.stdout.splitlines()[0])
        assert record["record_type"] == "motor5v_window"
        assert record["current_samples"] == record["accel_samples"] == 100
        assert record["sensors_valid"] == (case == "dataset")
        row = to_row(record, run_id="roundtrip", motor_id="real_motor", condition="normal_running",
                     elapsed_seconds=0, label_confirmed=True)
        assert row["training_eligible"] == (case == "dataset")
