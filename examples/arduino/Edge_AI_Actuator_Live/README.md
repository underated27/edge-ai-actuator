# Arduino IDE delivery

Open `Edge_AI_Actuator_Live.ino` and keep every header in this folder.
Select ESP32 Dev Module and the connected port; Serial Monitor is 115200 baud.
The motor stays stopped until `s`; send `c` during verified normal running to capture a reference, and `p` to stop.

The default LCD is 20x2 as requested. For 16x2, edit the adjacent `hardware_config.h`: set `ACTUATOR_LCD_COLUMNS` to `16`.

H/R use live sensor condition rules. RUL~ is a conditional health-trend projection, not a validated physical lifetime estimate. It needs at least five one-minute observations.

Install Adafruit ADXL345, Adafruit Unified Sensor, Adafruit BusIO, OneWire, DallasTemperature and hd44780.

Start here: [FLASHING_GUIDE.md](FLASHING_GUIDE.md). Full wiring and operating instructions: [HARDWARE_SETUP.md](HARDWARE_SETUP.md).

Canonical source is in that project’s `embedded/` directory. Refresh this copy with `python3 tools/prepare_arduino.py` there.
