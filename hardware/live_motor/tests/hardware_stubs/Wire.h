#pragma once
#include <cstdint>
static bool fakeAccelConnected=true;
class TwoWire {public:
 void begin(int,int){} void setClock(unsigned long){} void setTimeOut(int){}
 void beginTransmission(int){} void write(int){}
 int endTransmission(bool=false){return fakeAccelConnected?0:1;}
 int requestFrom(uint8_t,uint8_t){return fakeAccelConnected?1:0;}
 int read(){return 0xE5;}
};
static TwoWire Wire;
