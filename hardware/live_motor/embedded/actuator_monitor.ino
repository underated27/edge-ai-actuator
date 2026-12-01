// PlatformIO defaults to the physical sensor rig. The Wokwi demo is a separate target.
#if defined(ACTUATOR_LIVE_HARDWARE)
#include "live_hardware.h"
#else
#include "demo_monitor.h"
#endif
