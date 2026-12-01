# Live motor hardware target

This isolated target preserves the physical-sensor implementation from the newer
workspace variant. The root `embedded/` and `platformio.ini` remain the Wokwi
demonstration. Their pin maps and measurement contracts differ.

Start with [FLASHING_GUIDE.md](FLASHING_GUIDE.md) and [HARDWARE_SETUP.md](HARDWARE_SETUP.md).
Sensors are ADXL345, ACS712-5A (divided ADC input) and DS18B20; the driver is TB6612FNG.
LCD dimensions and hardware pins are in `embedded/hardware_config.h`.

From the repository root:

```sh
pio run --project-dir hardware/live_motor -e esp32dev
python -m pytest hardware/live_motor/tests -q
```

Compilation does not upload or start physical hardware. Read the operating instructions
before a deliberate upload. The physical application starts with the motor stopped;
`s` starts, `p` stops, and `c` captures an operator-verified normal-running reference.
Optional `j`/`q` controls measured JSON logging. Serial is115200 baud.

Live health/risk are illustrative condition rules. The conditional trend projection
is not validated remaining mechanical life. These rules do not inherit the synthetic
Random Forest's reported accuracy. The research replay does not drive this motor.

For measured logging, install `requirements-hardware.txt` and use `python -m motor5v.capture`.
The preserved standalone Arduino copy is under `examples/arduino/Edge_AI_Actuator_Live`;
its headers must remain with the sketch. Other Arduino variants are distinct examples,
not automatically equivalent to this target; read each example's README.
