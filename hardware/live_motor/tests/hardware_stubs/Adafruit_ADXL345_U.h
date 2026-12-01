#pragma once
#include "Adafruit_Sensor.h"
#include "Wire.h"
static constexpr int ADXL345_RANGE_4_G=1,ADXL345_DATARATE_100_HZ=10;
static float fakeAccelX=0,fakeAccelY=0,fakeAccelZ=9.80665f;
class Adafruit_ADXL345_Unified {public:
 explicit Adafruit_ADXL345_Unified(int){} bool begin(int){return fakeAccelConnected;}
 void setRange(int){} void setDataRate(int){}
 void getEvent(sensors_event_t* e){e->acceleration={fakeAccelX,fakeAccelY,fakeAccelZ};}
};
