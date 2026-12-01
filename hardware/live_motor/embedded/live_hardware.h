// Physical rig: acquisition and condition monitoring. No scenario or potentiometer inputs.
#pragma once
#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_Sensor.h>
#include <Adafruit_ADXL345_U.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include <hd44780.h>
#include <hd44780ioClass/hd44780_I2Cexp.h>
#include <math.h>
#include <string.h>

#include "hardware_config.h"
#include "lcd_status.h"

const int CURRENT_PIN=actuator_hardware::kCurrentPin, TEMP_PIN=actuator_hardware::kTemperaturePin;
const int GREEN_LED=actuator_hardware::kGreenLed, YELLOW_LED=actuator_hardware::kYellowLed, RED_LED=actuator_hardware::kRedLed;
const int PWMA=14, AIN1=16, AIN2=17, STBY=13;
const float ADC_VOLTS_PER_AMP=actuator_hardware::kAdcVoltsPerAmp;
const uint32_t SETTLE_MS=3000, REFERENCE_WINDOWS=8;
// Illustrative monitoring settings, not manufacturer motor limits.
const float TEMP_NORMAL_C=35.0f, TEMP_WARN_C=45.0f, TEMP_HIGH_C=60.0f;

hd44780_I2Cexp lcd;
Adafruit_ADXL345_Unified accel(12345);
OneWire oneWire(TEMP_PIN);
DallasTemperature thermometer(&oneWire);

actuator_firmware::Monitor trendMonitor;
actuator_firmware::Assessment trendResult;
bool trendStarted=false;
bool datasetOutputEnabled=false;
uint32_t trendAt=0;
double trendMinutes=0.0;

void resetTrend() {
  trendMonitor.reset(); trendStarted=false; trendMinutes=0.0;
}

bool lcdOK=false, accelOK=false, tempOK=false, currentOK=false;
bool calibrated=false, motorOn=false, gravityReady=false;
bool adcBad=false, accelBad=false, accelClipped=false;
bool referenceOK=false, capturingReference=false, scoreReady=false;
float zeroVolts=NAN, adcVolts=NAN, currentA=NAN, temperatureC=NAN;
float vibrationRMS=NAN, referenceVibration=NAN, referenceCurrent=NAN;
float gx=0, gy=0, gz=0, filteredScore=0;
float accelerationX=NAN, accelerationY=NAN, accelerationZ=NAN;
double voltsSum=0, vibrationSquares=0, referenceVibrationSum=0, referenceCurrentSum=0;
uint32_t adcCount=0, vibCount=0, referenceCount=0;
uint32_t sampleAt=0, reportAt=0, temperatureAt=0, motorAt=0;
int healthIndex=-1;
enum Risk { RISK_WAIT, RISK_LOW, RISK_MEDIUM, RISK_HIGH, RISK_SENSOR_FAULT };
Risk risk=RISK_WAIT;

const char *riskName() {
  switch(risk) {
    case RISK_LOW: return "LOW";
    case RISK_MEDIUM: return "MED";
    case RISK_HIGH: return "HIGH";
    case RISK_SENSOR_FAULT: return "FAULT";
    default: return "WAIT";
  }
}
void lcdLine(uint8_t row,const char *message) {
  if(!lcdOK) return;
  char padded[actuator_hardware::kLcdColumns+1];
  snprintf(padded,sizeof(padded),"%-*.*s",actuator_hardware::kLcdColumns,
           actuator_hardware::kLcdColumns,message);
  lcd.setCursor(0,row); lcd.print(padded);
}
void resetWindow() {
  voltsSum=0; vibrationSquares=0; adcCount=vibCount=0;
  adcBad=accelBad=accelClipped=false;
}
void unavailable(Risk reason) {
  risk=reason; healthIndex=-1; scoreReady=false; filteredScore=0; resetTrend();
}
void updateLEDs() {
  digitalWrite(GREEN_LED,risk==RISK_LOW);
  digitalWrite(RED_LED,risk==RISK_HIGH);
  digitalWrite(YELLOW_LED,risk==RISK_MEDIUM || risk==RISK_WAIT ||
                (risk==RISK_SENSOR_FAULT && (millis()/500)%2==0));
}
void stopMotor() {
  digitalWrite(PWMA,LOW); digitalWrite(STBY,LOW);
  digitalWrite(AIN1,LOW); digitalWrite(AIN2,LOW);
  motorOn=false; unavailable(RISK_WAIT); updateLEDs();
  // A paused reference must not combine readings from different motor starts.
  capturingReference=false;
  resetWindow(); reportAt=millis();
}
void startMotor() {
  if(motorOn) return;
  if(!calibrated) { Serial.println("# Start blocked: check ACS712; send z while stopped."); return; }
  digitalWrite(PWMA,LOW); digitalWrite(AIN1,HIGH); digitalWrite(AIN2,LOW);
  digitalWrite(STBY,HIGH); digitalWrite(PWMA,HIGH);
  motorOn=true; motorAt=millis(); gravityReady=false;
  unavailable(RISK_WAIT); updateLEDs(); resetWindow(); reportAt=millis();
  Serial.println("# Motor running continuously. p stops it.");
  if(!referenceOK) Serial.println("# Verify normal operation, then send c to capture a reference.");
}
void clearReference() {
  referenceOK=false; capturingReference=false;
  referenceVibration=referenceCurrent=NAN; referenceCount=0;
  referenceVibrationSum=referenceCurrentSum=0;
  unavailable(RISK_WAIT); updateLEDs();
}
void captureReference() {
  if(!motorOn) { Serial.println("# Start with s before capturing a running reference."); return; }
  clearReference(); capturingReference=true;
  resetWindow(); reportAt=millis();
  Serial.println("# REFERENCE: keep the verified-normal motor steady for 8 valid seconds.");
  Serial.println("# Reference capture does not prove motor health or current accuracy.");
}
void calibrateCurrent() {
  stopMotor(); clearReference();
  lcdLine(0,"ACS712 ZERO"); lcdLine(1,"Motor stopped"); delay(500);
  double sum=0; bool plausible=true;
  for(int n=0;n<200;n++) {
    uint32_t mv=analogReadMilliVolts(CURRENT_PIN);
    if(mv<900 || mv>1600) plausible=false;
    sum+=mv/1000.0; delay(5);
  }
  zeroVolts=sum/200.0; calibrated=plausible;
  currentOK=false; currentA=NAN;
  Serial.printf("# Current zero %.4f V; plausible=%d. Check stopped current is near zero.\n",zeroVolts,plausible);
  resetWindow(); sampleAt=reportAt=millis();
}
bool accelPresent() {
  Wire.beginTransmission(0x53); Wire.write(0);
  if(Wire.endTransmission(false)!=0) return false;
  if(Wire.requestFrom((uint8_t)0x53,(uint8_t)1)!=1) return false;
  return Wire.read()==0xE5;
}
void initSensors() {
  accelOK=accel.begin(0x53);
  if(accelOK) { accel.setRange(ADXL345_RANGE_4_G); accel.setDataRate(ADXL345_DATARATE_100_HZ); }
  gravityReady=false; tempOK=false; temperatureC=NAN;
  accelerationX=accelerationY=accelerationZ=NAN;
  thermometer.begin(); thermometer.setResolution(12);
  thermometer.setWaitForConversion(false);
  thermometer.requestTemperatures(); temperatureAt=millis();
}
void updateTemperature() {
  if(millis()-temperatureAt<1000) return;
  float t=thermometer.getTempCByIndex(0);
  tempOK=isfinite(t) && t!=DEVICE_DISCONNECTED_C && t>=-55 && t<=125;
  temperatureC=tempOK?t:NAN;
  thermometer.requestTemperatures(); temperatureAt=millis();
}
void sampleSensors() {
  if(millis()-sampleAt<10) return;
  sampleAt=millis();
  uint32_t mv=analogReadMilliVolts(CURRENT_PIN);
  if(mv<100 || mv>2400) adcBad=true;
  voltsSum+=mv/1000.0; adcCount++;
  if(!accelOK) return;
  sensors_event_t e; accel.getEvent(&e);
  float x=e.acceleration.x,y=e.acceleration.y,z=e.acceleration.z;
  if(!isfinite(x)||!isfinite(y)||!isfinite(z)) { accelBad=true; return; }
  if(fabsf(x)>38||fabsf(y)>38||fabsf(z)>38) { accelClipped=true; return; }
  accelerationX=x; accelerationY=y; accelerationZ=z;
  if(!gravityReady) { gx=x; gy=y; gz=z; gravityReady=true; }
  gx+=0.02f*(x-gx); gy+=0.02f*(y-gy); gz+=0.02f*(z-gz);
  float dx=x-gx,dy=y-gy,dz=z-gz;
  vibrationSquares+=dx*dx+dy*dy+dz*dz; vibCount++;
}

// 0 at/below the reference, 0.4 at warning, 1 at high.
// The result is a condition indicator, not remaining-life probability.
float severity(float value,float normal,float warning,float high) {
  if(value<=normal) return 0;
  if(value<warning) return 0.4f*(value-normal)/(warning-normal);
  return fminf(1.0f,0.4f+0.6f*(value-warning)/(high-warning));
}
void assess(bool valid,bool coverageOK) {
  if(!valid) { unavailable(RISK_SENSOR_FAULT); return; }
  if(!motorOn || millis()-motorAt<SETTLE_MS || !coverageOK ||
     !referenceOK || capturingReference) { unavailable(RISK_WAIT); return; }
  float vWarn=fmaxf(1.8f*referenceVibration,referenceVibration+0.15f);
  float vHigh=fmaxf(3.0f*referenceVibration,referenceVibration+0.50f);
  float iWarn=fmaxf(1.5f*referenceCurrent,referenceCurrent+0.15f);
  float iHigh=fmaxf(2.0f*referenceCurrent,referenceCurrent+0.35f);
  float score=fmaxf(severity(vibrationRMS,referenceVibration,vWarn,vHigh),
                     severity(fabsf(currentA),referenceCurrent,iWarn,iHigh));
  score=fmaxf(score,severity(temperatureC,TEMP_NORMAL_C,TEMP_WARN_C,TEMP_HIGH_C));
  filteredScore=scoreReady?0.55f*filteredScore+0.45f*score:score;
  scoreReady=true;
  healthIndex=(int)lroundf(100.0f*(1.0f-filteredScore));
  const double health=100.0*(1.0-filteredScore);
  if(health>=actuator_firmware_config::kLowHealthMin) risk=RISK_LOW;
  else if(health>=actuator_firmware_config::kMediumHealthMin) risk=RISK_MEDIUM;
  else risk=RISK_HIGH;
}
void updateTrend() {
  if(healthIndex<0) return;
  const uint32_t now=millis();
  // A recovered threshold crossing starts a fresh usable history.
  if(trendStarted && strcmp(trendResult.rul_status,"ALREADY_FAILED")==0 &&
      100.0*(1.0-filteredScore)>actuator_firmware_config::kFailureHealth) resetTrend();
  if(trendStarted && now-trendAt<actuator_hardware::kTrendIntervalMs) return;
  if(trendStarted) trendMinutes+=(now-trendAt)/60000.0;
  if(!trendMonitor.process_health(filteredScore,trendMinutes,&trendResult)) {
    resetTrend(); return;
  }
  trendStarted=true; trendAt=now;
}
void formatValue(char *out,size_t length,float value,int digits) {
  if(isfinite(value)) snprintf(out,length,"%.*f",digits,value);
  else snprintf(out,length,"NA");
}
void showLCD() {
  char line[21];
  actuator_lcd::health_risk(line,sizeof(line),healthIndex>=0?100.0*(1.0-filteredScore):NAN,
                          riskName(),actuator_hardware::kLcdColumns);
  lcdLine(0,line);
  if(risk==RISK_SENSOR_FAULT) snprintf(line,sizeof(line),"RUL:SENSOR FAULT");
  else if(!motorOn) snprintf(line,sizeof(line),"RUL:STOPPED");
  else if(capturingReference) snprintf(line,sizeof(line),"RUL:REF %lu/8",(unsigned long)referenceCount);
  else if(!referenceOK) snprintf(line,sizeof(line),"RUL:NEED REF");
  else if(healthIndex<0) snprintf(line,sizeof(line),"RUL:SETTLING");
  else if(100.0*(1.0-filteredScore)<=actuator_firmware_config::kFailureHealth)
    snprintf(line,sizeof(line),"RUL~0.0 min");
  else if(!trendStarted) snprintf(line,sizeof(line),"RUL:NEED HISTORY");
  else actuator_lcd::rul(line,sizeof(line),trendResult,
      (millis()-trendAt)/60000.0,"min");
  lcdLine(1,line);
}

void printValue(float value,int digits) {
  if(isfinite(value)) Serial.print(value,digits); else Serial.print("NA");
}
void datasetNumber(float value) {
  if(isfinite(value)) Serial.print(value,6); else Serial.print("null");
}
void emitDatasetWindow(uint32_t now,uint32_t elapsed,bool valid,bool coverageOK,bool vibrationOK) {
  if(!datasetOutputEnabled) return;
  Serial.print("{\"record_type\":\"motor5v_window\",\"schema_version\":1,\"uptime_ms\":"); Serial.print(now);
  Serial.print(",\"window_duration_ms\":"); Serial.print(elapsed);
  Serial.print(",\"motor_running\":"); Serial.print(motorOn?"true":"false");
  Serial.print(",\"settling\":"); Serial.print(motorOn && now-motorAt<SETTLE_MS?"true":"false");
  Serial.print(",\"vibration_rms_m_s2\":"); datasetNumber(vibrationRMS);
  Serial.print(",\"current_mean_a\":"); datasetNumber(currentA);
  Serial.print(",\"temperature_c\":"); datasetNumber(temperatureC);
  Serial.print(",\"adc_mean_v\":"); datasetNumber(adcVolts);
  Serial.print(",\"current_zero_v\":"); datasetNumber(zeroVolts);
  Serial.print(",\"accel_samples\":"); Serial.print(vibCount);
  Serial.print(",\"current_samples\":"); Serial.print(adcCount);
  Serial.print(",\"accel_valid\":"); Serial.print(vibrationOK?"true":"false");
  Serial.print(",\"current_valid\":"); Serial.print(currentOK?"true":"false");
  Serial.print(",\"temperature_valid\":"); Serial.print(tempOK?"true":"false");
  Serial.print(",\"sensors_valid\":"); Serial.print(valid?"true":"false");
  Serial.print(",\"coverage_ok\":"); Serial.print(coverageOK?"true":"false");
  Serial.println("}");
}
void reportSensors() {
  uint32_t now=millis(),elapsed=now-reportAt; reportAt=now;
  bool wasAccelOK=accelOK; accelOK=accelPresent();
  // A reconnected ADXL345 may have lost its settings; initialize on recovery.
  if(accelOK && !wasAccelOK) {
    accelOK=accel.begin(0x53);
    if(accelOK) { accel.setRange(ADXL345_RANGE_4_G); accel.setDataRate(ADXL345_DATARATE_100_HZ); }
    gravityReady=false;
  }
  bool vibrationOK=accelOK && vibCount>0 && !accelBad && !accelClipped;
  vibrationRMS=vibrationOK?sqrt(vibrationSquares/vibCount):NAN;
  if(!vibrationOK) accelerationX=accelerationY=accelerationZ=NAN;
  adcVolts=adcCount>0?voltsSum/adcCount:NAN;
  float rawCurrent=calibrated && adcCount>0?(adcVolts-zeroVolts)/ADC_VOLTS_PER_AMP:NAN;
  currentOK=isfinite(rawCurrent) && !adcBad && fabsf(rawCurrent)<=5.0f;
  currentA=currentOK?rawCurrent:NAN;
  bool valid=vibrationOK && currentOK && tempOK;
  bool coverageOK=adcCount>=50 && vibCount>=50 && elapsed<=1500;
  if(capturingReference && motorOn && now-motorAt>=SETTLE_MS) {
    if(valid && coverageOK) {
      referenceVibrationSum+=vibrationRMS; referenceCurrentSum+=fabsf(currentA); referenceCount++;
      if(referenceCount>=REFERENCE_WINDOWS) {
        referenceVibration=referenceVibrationSum/referenceCount;
        referenceCurrent=referenceCurrentSum/referenceCount;
        referenceOK=true; capturingReference=false;
        Serial.printf("# Reference accepted: vibration=%.4f m/s2, current magnitude=%.4f A.\n",referenceVibration,referenceCurrent);
        Serial.println("# These are operator-approved normal readings, not proof of health.");
      }
    } else {
      // Require consecutive usable windows.
      referenceCount=0; referenceVibrationSum=referenceCurrentSum=0;
    }
  }
  assess(valid,coverageOK); updateTrend(); updateLEDs(); showLCD();
  Serial.print("Time="); Serial.print(now/1000); Serial.print(" s | Motor=");
  Serial.print(motorOn?"RUN":"STOP");
  Serial.print(" | Temperature="); printValue(temperatureC,2); Serial.print(" C | Current=");
  printValue(currentA,3); Serial.print(" A | Vibration="); printValue(vibrationRMS,3);
  Serial.print(" m/s2 | Accel X="); printValue(accelerationX,2);
  Serial.print(" Y="); printValue(accelerationY,2);
  Serial.print(" Z="); printValue(accelerationZ,2);
  Serial.print(" m/s2 | Health=");
  if(healthIndex>=0) Serial.print(healthIndex); else Serial.print("NA");
  if(healthIndex>=0) Serial.print("/100");
  Serial.print(" | Risk="); Serial.print(riskName());
  Serial.print(" | RUL_trend_min=");
  const bool thresholdReached=healthIndex>=0 &&
      100.0*(1.0-filteredScore)<=actuator_firmware_config::kFailureHealth;
  if(thresholdReached) Serial.print(0.0,2);
  else if(trendStarted && isfinite(trendResult.rul_cycles))
    Serial.print(fmax(0.0,trendResult.rul_cycles-(now-trendAt)/60000.0),2);
  else Serial.print("NA");
  Serial.print(" | RUL_status=");
  Serial.print(healthIndex<0?"UNAVAILABLE":thresholdReached?"ALREADY_FAILED":
               trendStarted?trendResult.rul_status:"INSUFFICIENT_DATA");
  Serial.print(" | Trend_samples="); Serial.print(trendStarted?trendResult.samples_used:0);
  Serial.print(" | Reference=");
  if(referenceOK) Serial.print("READY");
  else if(capturingReference) Serial.printf("%lu/8",(unsigned long)referenceCount);
  else Serial.print("NEEDED");
  Serial.print(" | ADC="); printValue(adcVolts,4);
  Serial.print(" V | Zero="); printValue(zeroVolts,4); Serial.println(" V");
  if(!valid || !coverageOK)
    Serial.printf("# CHECK ADXL=%d vib_samples=%lu clipped=%d temp=%d current=%d adc_samples=%lu coverage=%d\n",
      accelOK,(unsigned long)vibCount,accelClipped,tempOK,currentOK,(unsigned long)adcCount,coverageOK);
  emitDatasetWindow(now,elapsed,valid,coverageOK,vibrationOK);
  resetWindow();
}
void testLEDs() {
  digitalWrite(GREEN_LED,LOW); digitalWrite(YELLOW_LED,LOW); digitalWrite(RED_LED,LOW);
  for(int pin:{GREEN_LED,YELLOW_LED,RED_LED}) { digitalWrite(pin,HIGH); delay(400); digitalWrite(pin,LOW); }
  updateLEDs(); resetWindow(); reportAt=millis();
}
void commands() {
  while(Serial.available()) {
    char key=Serial.read();
    if(key=='p'||key=='P') { stopMotor(); Serial.println("# Motor stopped. s restarts."); }
    else if(key=='s'||key=='S') startMotor();
    else if(key=='c'||key=='C') captureReference();
    else if(key=='j'||key=='J') { datasetOutputEnabled=true; Serial.println("# Dataset JSON ON"); }
    else if(key=='q'||key=='Q') { datasetOutputEnabled=false; Serial.println("# Dataset JSON OFF"); }
    else if(key=='z'||key=='Z') {
      if(!motorOn) calibrateCurrent(); else Serial.println("# Send p before z.");
    } else if(key=='l'||key=='L') {
      if(!motorOn) testLEDs(); else Serial.println("# Send p before l.");
    } else if(key=='i'||key=='I') {
      if(!motorOn) { initSensors(); clearReference(); resetWindow(); reportAt=millis(); }
      else Serial.println("# Send p before i.");
    }
  }
}
void setup() {
  for(int pin:{PWMA,AIN1,AIN2,STBY,GREEN_LED,YELLOW_LED,RED_LED}) {
    pinMode(pin,OUTPUT); digitalWrite(pin,LOW);
  }
  stopMotor(); Serial.begin(115200);
  pinMode(CURRENT_PIN,INPUT); analogReadResolution(12);
  analogSetPinAttenuation(CURRENT_PIN,ADC_11db);
  Wire.begin(actuator_hardware::kSdaPin,actuator_hardware::kSclPin); Wire.setClock(100000); Wire.setTimeOut(50); delay(500);
  int status=lcd.begin(actuator_hardware::kLcdColumns,2); lcdOK=(status==0);
  Serial.printf("# LCD initialization status=%d\n",status);
  if(lcdOK) { lcd.backlight(); lcdLine(0,"LIVE SENSORS"); lcdLine(1,"H / R / RUL"); }
  initSensors(); calibrateCurrent();
  Serial.println("# Edge-AI actuator: physical ADXL345 / ACS712 / DS18B20, two-row LCD.");
  Serial.println("# Serial: live temperature C, mean current A, vibration RMS m/s2, latest acceleration XYZ m/s2.");
  Serial.println("# LCD: H=condition health, R=risk, RUL~=health-trend projection in minutes.");
  Serial.println("# RUL uses >=5 one-minute observations, up to 15; this is not measured motor lifetime.");
  Serial.println("# Physical condition is based on live sensor/reference deviations; the synthetic forest is not used.");
  Serial.println("# Health is an illustrative condition index; reference does not prove health.");
  Serial.println("# Risk reports deviations/temperature; it is not motor protection and does not stop the motor.");
  Serial.println("# Keys: p stop; s start; c normal reference; z zero current stopped; l LED test stopped; i sensor reinit stopped.");
  Serial.println("# Dataset logging: j enables JSON windows; q disables. Labels are assigned separately by the operator.");
  Serial.println("# Motor remains stopped at boot. Send s to start, then c at verified normal operation.");
  // Restart asynchronous conversion after setup delays.
  thermometer.requestTemperatures(); temperatureAt=millis();
  sampleAt=reportAt=millis(); showLCD();
}
void loop() {
  commands(); updateTemperature(); sampleSensors();
  if(millis()-reportAt>=1000) reportSensors();
}
