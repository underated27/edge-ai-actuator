# Flash and check the 5 V motor monitor

Prepared for ESP32 DevKit V1 (classic ESP32), ADXL345, ACS712-5A, DS18B20,
TB6612FNG and a **20×2 I²C LCD**. The motor's supplied range is 90–400 RPM,
maximum 500 RPM. There is no RPM sensor, so firmware does not report measured RPM.

The firmware is ready to flash after compiling successfully. No ESP32 was detected
on USB during preparation, so it has not been uploaded or checked on the physical LCD.

## 1. Prepare the board

- Check the wiring in `HARDWARE_SETUP.md`, including common grounds, LCD level
  shifter and the ACS712 voltage divider. Keep the motor's mechanical load in its
  normal operating arrangement.
- Keep the motor's external 5 V supply off during upload. Connect the ESP32 to the
  computer with a USB data cable. USB power is sufficient to upload the sketch.
- The default is 20 columns and 2 rows. If the actual module is 16×2, edit
  `hardware_config.h` beside the sketch: `#define ACTUATOR_LCD_COLUMNS 16`, then
  compile/upload again. The full Health/Risk labels become H/R on that size.

## 2. Upload using Arduino IDE

1. Open `Edge_AI_Actuator_Live.ino` in the supplied `Edge_AI_Actuator_Live` folder.
   Keep all `.h` files in that same folder. Use this sketch for the physical rig.
2. In Boards Manager, select the installed **esp32 by Espressif Systems** package.
   The prepared sketch was compiled with version **3.3.12**.
3. In Library Manager, install **Adafruit ADXL345**, **Adafruit Unified Sensor**,
   **Adafruit BusIO**, **OneWire**, **DallasTemperature** and **hd44780**.
4. Select **Tools → Board → esp32 → ESP32 Dev Module** and the USB port that
   appears for your board. The tested build uses the default ESP32 Dev Module settings.
5. Click **Verify**. When compilation finishes, close other serial monitors and click
   **Upload**. Wait for the upload to finish before opening Serial Monitor.
6. Open Serial Monitor at **115200 baud**. If the startup text was missed, press
   the board's **EN/reset** button. Line ending can be Newline or No line ending.

If no board port appears, try a known USB data cable and reconnect; the board
must appear as a USB serial port before upload is possible. If upload remains at
`Connecting...`, hold **BOOT**, start Upload, and release BOOT once writing begins.
If necessary, reduce Upload Speed to 115200 and retry.

## 3. First run with the sensors

1. With the motor stopped, turn on the existing external sensor/motor supply, then
   reset the ESP32. Keep the motor stopped during automatic current-zero calibration
   (about 2 seconds after reset). Serial Monitor should report LCD initialization
   `status=0`, and current-zero calibration `plausible=1`.
2. The LCD should show:

   ```text
   Health:NA Risk:WAIT
   RUL:STOPPED
   ```

3. Send **s** in Serial Monitor. This starts the motor continuously at the driver's
   full enabled output. The code does not regulate RPM or enforce the 500 RPM limit.
   Confirm ordinary operation at the intended supply and load before proceeding.
4. Send **c** while the motor is running normally. The monitor waits for the initial
   three-second settling period and collects **8 consecutive valid one-second windows**.
   The LCD shows `RUL:REF n/8` during capture. Serial Monitor reports
   `Reference accepted` when it is complete. Each reset needs a new reference.
5. Health and Risk update about once a second from the **real three sensors**.
   An example layout after reference capture is:

   ```text
   Health:100% Risk:LOW
   RUL:NEED HISTORY
   ```

   Actual health may differ, particularly if the measured temperature is elevated.
6. Leave normal monitoring running for **at least 4 minutes after the first valid
   health reading** to obtain five one-minute observations. If health declines
   consistently enough, the second row can show a numerical projection, for example:

   ```text
   Health:65% Risk:MED
   RUL~12.3 min
   ```

   This is an example, not an expected measurement. A stable motor normally shows
   **RUL:FLAT TREND**. Improving or inconsistent histories show `RUL:IMPROVING`
   or `RUL:LOW CONF`. A number is displayed only when the trend supports one.
7. Send **p** to stop the motor. It stays stopped after reset until you send s again.

Risk LEDs: **green LOW**, **yellow MED/WAIT**, **red HIGH**, blinking yellow for
sensor faults. LOW means Health ≥70; MED means ≥40 and <70; HIGH means <40.
The 20-column health number is rounded; risk uses the unrounded score.
The monitor does **not** automatically stop the motor for HIGH risk or sensor faults.

## 4. Check the LCD and inputs

| Check | Expected result / action |
|---|---|
| Backlight on but no text | Adjust the LCD backpack contrast; check initialization status and wiring. |
| LCD initialization status nonzero | Check 5 V LCD supply, level shifter LV/HV sides and SDA21/SCL22. The library discovers the backpack address automatically. |
| `RUL:NEED REF` | Start normally with s, then capture the running reference with c. |
| `RUL:REF n/8` restarts or `RUL:SETTLING` persists | Read serial diagnostics for sample coverage and invalid inputs; restore stable sensor acquisition. |
| `Health:NA Risk:FAULT` / `RUL:SENSOR FAULT` | Check serial `CHECK` flags for ADXL, temperature and current. Send p before inspecting wiring. |
| Temperature reads NA | Check DS18B20 DATA4 and its 4.7k pull-up to 3.3 V. |
| ADXL=0 | Check 3.3 V ADXL supply, common ground, SDA21/SCL22 and address 0x53. |
| Current zero not plausible | Keep motor stopped and check ACS712 5 V supply/divider. Send z after correcting it. |
| Current polarity is negative | Wiring direction changes the sign. Condition assessment uses the magnitude. Verify near-zero stopped current and a plausible running change. |
| `RUL:NEED HISTORY` | Wait for five valid minute observations. Stop, reset, sensor faults and recapturing a reference clear history. |

After a wiring correction, keep the motor stopped and send **i** to reinitialize
sensors; use **z** if current zero needs recalibration. Then s and c again.
Use **l** while stopped to test the three LEDs. Do not disconnect sensors or
deliberately stall, heat or mechanically disturb the running motor to test a warning.

## What the displayed numbers mean

Health and Risk are an illustrative condition assessment from current, temperature
and vibration compared with the captured running reference. The default physical
firmware uses sensor rules; the KUKA replay and synthetic Random Forest remain
separate. The new synthetic 5 V dataset is for development and does not establish
measured motor lifetime.

**RUL~ is a conditional projection of time until the condition index reaches 20**,
based on the recent health trend. It is not validated remaining mechanical life.
A stable trend cannot identify a finite failure time. The firmware therefore
reports an honest status instead of inserting an arbitrary RUL value.

## Optional measured dataset recording

Send **j** to enable one JSON measurement window per second; **q** disables it.
The main project's `motor5v/README.md` explains the recording tool and labels.
Close Serial Monitor before opening the recorder; one program can own the port.
