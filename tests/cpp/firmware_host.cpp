#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>

#include "firmware_logic.h"

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--schema") {
        for (std::size_t i = 0; i < actuator_model::kFeatureCount; ++i) {
            if (i) std::cout << '\t';
            std::cout << actuator_model::kFeatureNames[i];
        }
        std::cout << '\n';
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--invalid") {
        actuator_firmware::Monitor monitor;
        actuator_firmware::Assessment result;
        float features[actuator_model::kFeatureCount];
        actuator_firmware::scenario_features(0, 0, features);
        const bool null_input = !monitor.process(NULL, actuator_model::kFeatureCount, 0, &result);
        const bool wrong_count = !monitor.process(features, actuator_model::kFeatureCount - 1, 0, &result);
        features[0] = std::numeric_limits<float>::quiet_NaN();
        const bool nan_input = !monitor.process(features, actuator_model::kFeatureCount, 0, &result);
        actuator_firmware::scenario_features(0, 0, features);
        const bool first = monitor.process(features, actuator_model::kFeatureCount, 0, &result);
        const bool repeated = !monitor.process(features, actuator_model::kFeatureCount, 0, &result);
        std::cout << null_input << wrong_count << nan_input << first << repeated << '\n';
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--manual") {
        std::cout << std::setprecision(17);
        for (int scenario = 0; scenario < static_cast<int>(actuator_model::kClassCount); ++scenario) {
            float features[actuator_model::kFeatureCount];
            actuator_firmware::manual_sensor_features(
                scenario, 50, 0.5f, 1.5f, 42.0f, 36.0f, true, features);
            std::cout << scenario;
            for (std::size_t i = 0; i < actuator_model::kFeatureCount; ++i)
                std::cout << '\t' << features[i];
            std::cout << '\n';
        }
        return 0;
    }
    std::cout << std::setprecision(17);
    for (int scenario = 0; scenario < static_cast<int>(actuator_model::kClassCount); ++scenario) {
        actuator_firmware::Monitor monitor;
        for (int cycle = 0; cycle < actuator_firmware::kScenarioCycles; ++cycle) {
            float features[actuator_model::kFeatureCount];
            actuator_firmware::scenario_features(scenario, cycle, features);
            actuator_firmware::Assessment result;
            if (!monitor.process(features, actuator_model::kFeatureCount, cycle, &result)) return 2;
            std::cout << scenario << '\t' << cycle;
            for (std::size_t i = 0; i < actuator_model::kFeatureCount; ++i) std::cout << '\t' << features[i];
            std::cout << '\t' << result.fault;
            for (std::size_t i = 0; i < actuator_model::kClassCount; ++i) std::cout << '\t' << result.probabilities[i];
            std::cout << '\t' << result.health << '\t' << result.risk << '\t' << result.trend
                      << '\t' << result.rul_status << '\t' << result.slope << '\t' << result.r_squared
                      << '\t' << result.predicted_failure_cycle << '\t' << result.rul_cycles
                      << '\t' << result.samples_used << '\n';
        }
    }
}
