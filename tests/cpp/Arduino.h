#ifndef TEST_ARDUINO_H
#define TEST_ARDUINO_H

#include <cmath>
#include <cstring>

static constexpr int OUTPUT = 1;
static constexpr int INPUT = 0;
static constexpr int LOW = 0;
static constexpr int HIGH = 1;

class SerialMock {
public:
    void begin(unsigned long) {}
    int available() const { return 0; }
    int read() { return -1; }
    template <typename T> void print(const T&) {}
    void print(double, int) {}
    template <typename T> void println(const T&) {}
    void println() {}
};

static SerialMock Serial;
inline void pinMode(int, int) {}
inline void digitalWrite(int, int) {}
inline int analogRead(int) { return 0; }
inline void analogReadResolution(int) {}
inline void delay(unsigned long) {}
inline unsigned long millis() { return 0; }
using std::isfinite;

#endif
