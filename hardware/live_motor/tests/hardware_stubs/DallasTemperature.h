#pragma once
#include "OneWire.h"
static constexpr float DEVICE_DISCONNECTED_C=-127.0f;
static float fakeTemperature=30.0f;
class DallasTemperature {public:
 explicit DallasTemperature(OneWire*){} void begin(){} void setResolution(int){}
 void setWaitForConversion(bool){} void requestTemperatures(){}
 float getTempCByIndex(int){return fakeTemperature;}
};
