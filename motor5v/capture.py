"""Record measured one-second sensor windows. Never infer labels from H/R/RUL."""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sys
import threading
import time

from motor5v.schema import CONDITIONS, ROW_COLUMNS


def parse_record(line):
    if not line.lstrip().startswith("{"): return None
    data = json.loads(line)
    if not isinstance(data, dict) or data.get("record_type") != "motor5v_window": return None
    if type(data.get("schema_version")) is not int or data["schema_version"] != 1:
        raise ValueError("unsupported physical-window schema")
    for key in ("uptime_ms", "window_duration_ms", "accel_samples", "current_samples"):
        if type(data.get(key)) is not int or data[key] < 0:
            raise ValueError(f"invalid {key}")
    for key in ("motor_running", "settling", "sensors_valid", "coverage_ok", "accel_valid",
                "current_valid", "temperature_valid"):
        if type(data.get(key)) is not bool: raise ValueError(f"invalid {key}")
    for key in ("vibration_rms_m_s2", "current_mean_a", "temperature_c", "adc_mean_v", "current_zero_v"):
        if key not in data: raise ValueError(f"missing {key}")
        value = data.get(key)
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
            raise ValueError(f"invalid {key}")
    return data


def to_row(record, *, run_id, motor_id, condition, elapsed_seconds, label_confirmed):
    vibration = record["vibration_rms_m_s2"] if record["accel_valid"] else None
    current = record["current_mean_a"] if record["current_valid"] else None
    temperature = record["temperature_c"] if record["temperature_valid"] else None
    if vibration is not None and vibration < 0: vibration = None
    if current is not None and abs(current) > 5: current = None
    if temperature is not None and not -55 <= temperature <= 125: temperature = None
    finite = all(value is not None for value in (vibration, current, temperature))
    valid = record["sensors_valid"] and all(record[key] for key in
        ("accel_valid", "current_valid", "temperature_valid")) and finite
    coverage = (record["coverage_ok"] and record["accel_samples"] >= 50 and
                record["current_samples"] >= 50 and 0 < record["window_duration_ms"] <= 1500)
    expected_running = condition != "stopped"
    eligible = (valid and coverage and record["motor_running"] == expected_running
                and not record["settling"] and label_confirmed and condition in CONDITIONS)
    return dict(zip(ROW_COLUMNS, [
        "measured", run_id, motor_id, "unassigned", condition, condition,
        "operator_assigned" if label_confirmed else "unverified", elapsed_seconds,
        5.0, "", vibration, current, abs(current) if current is not None else None,
        temperature, record["adc_mean_v"], record["current_zero_v"],
        record["accel_samples"], record["current_samples"], record["window_duration_ms"],
        valid, coverage, eligible, "", False]))


def capture(lines, output, *, run_id, motor_id, condition="unlabelled", label_confirmed=False,
            maximum_windows=None, provenance=None):
    if condition not in (*CONDITIONS, "unlabelled"): raise ValueError("unknown operating condition")
    if label_confirmed and condition == "unlabelled": raise ValueError("cannot confirm an absent label")
    if maximum_windows is not None and maximum_windows < 1: raise ValueError("maximum windows must be positive")
    for value in (run_id, motor_id):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", value): raise ValueError("use simple alphanumeric run/motor IDs")
    output = Path(output)
    if output.exists() or output.is_symlink(): raise FileExistsError(output)
    output.mkdir(parents=True)
    metadata = {
        "format_version": 1, "data_origin": "measured", "run_id": run_id, "motor_id": motor_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "condition": condition, "label_confirmed_by_operator": label_confirmed,
        "nominal_supply_v": 5.0, "supply_voltage_measured": False, "rpm_measured": False,
        "user_reported_normal_rpm": [90, 400], "user_reported_maximum_rpm": 500,
        "rul_targets_available": False, "failure_events_observed": False,
        "provenance": provenance or {}, "rows": 0, "training_eligible_rows": 0,
        "malformed_records": 0, "end_reason": "end_of_input",
        "split_policy": "Unassigned: group future splits by real motor/session; never randomly split neighboring windows.",
    }
    first = previous = None; rollovers = 0
    try:
        with (output/"serial.log").open("w") as raw, (output/"windows.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=ROW_COLUMNS); writer.writeheader()
            for line in lines:
                raw.write(line.rstrip("\r\n")+"\n"); raw.flush()
                try: record = parse_record(line)
                except (ValueError, TypeError):
                    metadata["malformed_records"] += 1; continue
                if record is None: continue
                uptime = record["uptime_ms"]
                if previous is not None and uptime <= previous:
                    if previous > 0xF0000000 and uptime < 0x0FFFFFFF: rollovers += 1
                    else:
                        metadata["end_reason"] = "board_reset_or_nonmonotonic_clock"
                        break
                absolute_ms = uptime + rollovers*(2**32)
                if first is None: first = absolute_ms
                row = to_row(record, run_id=run_id, motor_id=motor_id, condition=condition,
                             elapsed_seconds=(absolute_ms-first)/1000., label_confirmed=label_confirmed)
                writer.writerow(row); stream.flush()
                metadata["rows"] += 1; metadata["training_eligible_rows"] += int(row["training_eligible"])
                previous = uptime
                if maximum_windows and metadata["rows"] >= maximum_windows:
                    metadata["end_reason"] = "requested_window_count"; break
    except KeyboardInterrupt: metadata["end_reason"] = "user_stopped"
    finally:
        (output/"manifest.json").write_text(json.dumps(metadata, indent=2, allow_nan=False)+"\n")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--port", help="ESP32 serial port; enables JSON without starting the motor")
    source.add_argument("--input-log", type=Path, help="previously saved Serial Monitor text/JSON log")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--motor-id", required=True)
    parser.add_argument("--condition", choices=(*CONDITIONS, "unlabelled"), default="unlabelled")
    parser.add_argument("--label-confirmed", action="store_true")
    parser.add_argument("--label-note", default="")
    parser.add_argument("--maximum-windows", type=int)
    args = parser.parse_args()
    kwargs = dict(run_id=args.run_id, motor_id=args.motor_id, condition=args.condition,
                  label_confirmed=args.label_confirmed, maximum_windows=args.maximum_windows,
                  provenance={"input_log": str(args.input_log) if args.input_log else None,
                              "serial_port": args.port, "operator_note": args.label_note})
    try:
        if args.input_log:
            with args.input_log.open() as lines: result = capture(lines, args.output, **kwargs)
        else:
            try: import serial
            except ImportError: parser.error("install requirements-hardware.txt to use the serial recorder")
            connection = serial.Serial(port=None, baudrate=115200, timeout=1)
            connection.dtr=False; connection.rts=False; connection.port=args.port
            with connection:
                # Opening a port can reset the board. Never send a start command here.
                time.sleep(3); connection.write(b"j")
                print("Recording. Type s=start, p=stop, c=reference, z=zero while stopped; Ctrl-C saves and exits.", flush=True)
                def commands():
                    for line in sys.stdin:
                        key=line.strip().lower()
                        if key in {"s", "p", "c", "z", "i", "l"}: connection.write(key.encode())
                threading.Thread(target=commands, daemon=True).start()
                def lines():
                    while True:
                        line=connection.readline().decode("utf-8", errors="replace")
                        if line: yield line
                result = capture(lines(), args.output, **kwargs)
        print(json.dumps(result, indent=2))
        if result["rows"] == 0: parser.exit(1, "No dataset windows found. Upload the updated sketch and enable j.\n")
        if result["end_reason"] == "board_reset_or_nonmonotonic_clock":
            parser.exit(1, "Clock reset: saved this session; start a new run ID for the restarted board.\n")
    except (OSError, ValueError) as error: parser.error(str(error))


if __name__ == "__main__":
    main()
