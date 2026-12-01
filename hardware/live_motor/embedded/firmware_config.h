// Generated from the trained model configuration. Do not edit by hand.
#ifndef EDGE_AI_ACTUATOR_FIRMWARE_CONFIG_H
#define EDGE_AI_ACTUATOR_FIRMWARE_CONFIG_H
namespace actuator_firmware_config {
static constexpr int kCyclesPerRun = 100;
static constexpr double kCycleIntervalSeconds = 60.0;
static constexpr double kLowHealthMin = 70.0;
static constexpr double kMediumHealthMin = 40.0;
static constexpr int kHistorySamples = 15;
static constexpr int kMinimumSamples = 5;
static constexpr double kFailureHealth = 20.0;
static constexpr double kMinimumDegradation = 0.050000000000000003;
static constexpr double kMinimumRSquared = 0.25;
}  // namespace actuator_firmware_config
#endif
