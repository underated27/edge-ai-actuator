#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <string>
#include <initializer_list>
static constexpr int OUTPUT=1,INPUT=0,LOW=0,HIGH=1,ADC_11db=3;
static uint32_t fakeNow=0;
static int fakePins[40]={};
static uint32_t fakeAdcMv=1250;
class SerialMock {public:
 std::string input; std::ostringstream output;
 void begin(unsigned long){} int available(){return static_cast<int>(input.size());}
 int read(){char c=input.front();input.erase(0,1);return c;}
 template<class T> void print(const T& v){output<<v;}
 void print(double v,int digits){output<<std::fixed<<std::setprecision(digits)<<v;}
 template<class T> void println(const T& v){output<<v<<'\n';}
 void println(){output<<'\n';}
 template<class... T> void printf(const char* format,T... values){
  char line[1024]; std::snprintf(line,sizeof(line),format,values...); output<<line;
 }
};
static SerialMock Serial;
inline void pinMode(int,int){} inline void digitalWrite(int pin,int v){fakePins[pin]=v;}
inline uint32_t analogReadMilliVolts(int){return fakeAdcMv;}
inline void analogReadResolution(int){} inline void analogSetPinAttenuation(int,int){}
inline void delay(unsigned long ms){fakeNow+=ms;} inline uint32_t millis(){return fakeNow;}
using std::isfinite;
