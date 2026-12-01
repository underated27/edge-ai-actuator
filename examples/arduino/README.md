# Standalone Arduino examples

These sketches preserve the project's hardware iterations. Open the named `.ino`
inside its own folder and keep adjacent headers. Do not combine files across examples.
Compiled binaries/build directories are excluded; compile locally with the required libraries.

| Folder | Role |
|---|---|
| `ADXL345_LCD_Test` | Basic accelerometer/LCD component test |
| `Edge_AI_Actuator_Live` | Exported physical monitor with local headers and flashing guide |
| `Live_Sensor_Monitor` | Measured sensors and current-condition display; RUL unavailable |
| `Live_Condition_SimRUL` | Live acquisition plus explicitly assumed exposure/lifetime demo |
| `Live_Condition_SimRUL_Live` | Preserved alternate live condition demonstration |
| `FinalESD` | Preserved final standalone sketch |

Read each source and local README before uploading: startup behavior and motor controls
vary by example. Some variants start automatically; the isolated canonical
`hardware/live_motor` target starts stopped. Simulated RUL and measured signals must
remain explicitly distinguished. None establishes safe autonomous motor protection.
