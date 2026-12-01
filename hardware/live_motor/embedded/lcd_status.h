#pragma once

#include <cmath>
#include <cstdio>
#include <cstring>
#include "firmware_logic.h"

namespace actuator_lcd {
inline void health_risk(char* line, std::size_t size, double health, const char* risk,
                        int columns = 16) {
    const char* compact = std::strcmp(risk, "MEDIUM") == 0 ? "MED" : risk;
    if (columns >= 20) {
        if (std::isfinite(health)) {
            const int length = std::snprintf(line, size, "Health:%.0f%% Risk:%s", health, compact);
            if (length > columns) std::snprintf(line, size, "Health:%.0f%% R:%s", health, compact);
        }
        else std::snprintf(line, size, "Health:NA Risk:%s", compact);
        return;
    }
    if (std::isfinite(health)) std::snprintf(line, size, "H:%5.1f%% R:%s", health, compact);
    else std::snprintf(line, size, "H:NA R:%s", compact);
}

// Every message fits the smaller supported 16-column LCD. ~ means projection.
inline void rul(char* line, std::size_t size, const actuator_firmware::Assessment& result,
                double elapsed_since_sample = 0.0, const char* unit = "cyc") {
    const char* status = result.rul_status;
    if (std::strcmp(status, "AVAILABLE") == 0 && std::isfinite(result.rul_cycles)) {
        const double remaining = std::fmax(0.0, result.rul_cycles - elapsed_since_sample);
        if (remaining > 99999.0) std::snprintf(line, size, "RUL~>99999 %s", unit);
        else if (remaining >= 10000.0) std::snprintf(line, size, "RUL~%.0f %s", remaining, unit);
        else std::snprintf(line, size, "RUL~%.1f %s", remaining, unit);
    } else if (std::strcmp(status, "INSUFFICIENT_DATA") == 0) {
        std::snprintf(line, size, "RUL:NEED HISTORY");
    } else if (std::strcmp(status, "FLAT_TREND") == 0) {
        std::snprintf(line, size, "RUL:FLAT TREND");
    } else if (std::strcmp(status, "IMPROVING_TREND") == 0) {
        std::snprintf(line, size, "RUL:IMPROVING");
    } else if (std::strcmp(status, "LOW_CONFIDENCE") == 0) {
        std::snprintf(line, size, "RUL:LOW CONF");
    } else if (std::strcmp(status, "ALREADY_FAILED") == 0) {
        std::snprintf(line, size, "RUL~0.0 %s", unit);
    } else std::snprintf(line, size, "RUL:UNAVAILABLE");
}
}  // namespace actuator_lcd
