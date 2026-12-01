// ESP32-safe monitoring logic shared by the Arduino sketch and host parity tests.
#ifndef EDGE_AI_ACTUATOR_FIRMWARE_LOGIC_H
#define EDGE_AI_ACTUATOR_FIRMWARE_LOGIC_H

#include <cmath>
#include <cstddef>
#include <limits>

#include "firmware_config.h"
#include "model.h"

namespace actuator_firmware {

static_assert(actuator_model::kRawFeatureCount == 11, "regenerate playback profiles for a changed raw feature schema");
static_assert(actuator_model::kClassCount == 4, "regenerate playback profiles for changed fault labels");
static constexpr int kScenarioCycles = actuator_firmware_config::kCyclesPerRun;

struct Assessment {
    int fault;
    double probabilities[actuator_model::kClassCount];
    double health;
    const char* risk;
    const char* trend;
    const char* rul_status;
    double slope;
    double r_squared;
    double predicted_failure_cycle;
    double rul_cycles;
    int samples_used;
};

struct Endpoint {
    float vib_rms, vib_peak, crest_factor, dominant_frequency;
    float low_band_energy, high_band_energy, current_rms, current_mean;
    float temperature, temperature_slope, fusion_score;
};

struct Scenario {
    const char* name;
    Endpoint start;
    Endpoint end;
};

// Illustrative endpoints are cycles 0 and 99 from seeded synthetic run 000.
// Interpolation is a compact Wokwi demonstration, not a mechanical sensor model.
static const Scenario kScenarios[actuator_model::kClassCount] = {
    {"healthy",
     {0.101631461f, 0.248878548f, 2.44883371f, 32.0f, 0.00949931238f, 0.000813201576f,
      1.28414432f, 1.28202718f, 35.9131341f, 0.0f, 0.0335183962f},
     {0.100206129f, 0.242239467f, 2.41741169f, 32.0f, 0.00929585559f, 0.000733840248f,
      1.28372290f, 1.28145400f, 35.9833416f, -0.00110333480f, 0.0318490757f}},
    {"bearing_wear",
     {0.0905741326f, 0.239161953f, 2.64051056f, 31.0f, 0.00773390291f, 0.000770352661f,
      1.09497383f, 1.09284334f, 36.3683619f, 0.0f, 0.0182448248f},
     {0.216101316f, 0.969485652f, 4.48625519f, 32.0f, 0.0129406996f, 0.0283390913f,
      1.45698199f, 1.45543372f, 47.7184655f, 0.00985119628f, 0.632979977f}},
    {"imbalance",
     {0.106585090f, 0.249893429f, 2.34454396f, 28.0f, 0.0107793396f, 0.000381402372f,
      1.28774128f, 1.28599422f, 32.6340986f, 0.0f, 0.0315613017f},
     {0.483128022f, 0.776288367f, 1.60679640f, 28.0f, 0.232742968f, 0.000495128942f,
      1.55453026f, 1.55298072f, 39.9072723f, 0.00363187347f, 0.731537713f}},
    {"misalignment",
     {0.0852765091f, 0.230436203f, 2.70222370f, 31.0f, 0.00626586625f, 0.000925772979f,
      1.14131374f, 1.13908585f, 30.5792360f, 0.0f, 0.0f},
     {0.296070397f, 0.624867797f, 2.11053801f, 63.0f, 0.0885729939f, 0.00111357664f,
      1.51223087f, 1.51043355f, 39.3275223f, -0.00217410387f, 0.527519286f}}
};

inline float interpolate(float start, float end, float fraction) {
    return start + (end - start) * fraction;
}

inline void scenario_features(int scenario, int cycle, float* out) {
    if (!out || scenario < 0 || scenario >= static_cast<int>(actuator_model::kClassCount)) return;
    if (cycle < 0) cycle = 0;
    if (cycle >= kScenarioCycles) cycle = kScenarioCycles - 1;
    const float t = static_cast<float>(cycle) / static_cast<float>(kScenarioCycles - 1);
    const Endpoint& a = kScenarios[scenario].start;
    const Endpoint& b = kScenarios[scenario].end;
#define SET_FEATURE(name, member) out[actuator_model::name] = interpolate(a.member, b.member, t)
    SET_FEATURE(VIB_RMS, vib_rms);
    SET_FEATURE(VIB_PEAK, vib_peak);
    SET_FEATURE(CREST_FACTOR, crest_factor);
    SET_FEATURE(DOMINANT_FREQUENCY, dominant_frequency);
    SET_FEATURE(LOW_BAND_ENERGY, low_band_energy);
    SET_FEATURE(HIGH_BAND_ENERGY, high_band_energy);
    SET_FEATURE(CURRENT_RMS, current_rms);
    SET_FEATURE(CURRENT_MEAN, current_mean);
    SET_FEATURE(TEMPERATURE, temperature);
    SET_FEATURE(TEMPERATURE_SLOPE, temperature_slope);
    SET_FEATURE(FUSION_SCORE, fusion_score);
#undef SET_FEATURE
    if (actuator_model::kUsesHealthyBaseline) {
        float baseline[actuator_model::kRawFeatureCount] = {
            a.vib_rms, a.vib_peak, a.crest_factor, a.dominant_frequency,
            a.low_band_energy, a.high_band_energy, a.current_rms, a.current_mean,
            a.temperature, a.temperature_slope, a.fusion_score};
        actuator_model::append_baseline_features(out, baseline);
    }
}

inline float clamp01(float value) {
    return std::fmax(0.0f, std::fmin(1.0f, value));
}

inline float normalized_anomaly(float value, float normal, float severe) {
    return clamp01((value - normal) / (severe - normal));
}

// Wokwi demonstration adapter: three slowly adjusted virtual controls cannot
// reproduce a 1 kHz waveform or FFT. The selected scenario therefore supplies
// deterministic crest-factor/frequency/band-shape context, while the controls
// set vibration severity, current, and temperature. This function preserves the
// exported model's canonical 11-feature order and uses the configured project's
// documented fusion anchors; it is not a physical sensor or spectral model.
inline void manual_sensor_features(int scenario, int cycle, float vibration_level,
                                   float current_a, float temperature_c,
                                   float previous_temperature_c,
                                   bool previous_temperature_available, float* out,
                                   const float* healthy_baseline = NULL) {
    if (!out || scenario < 0 || scenario >= static_cast<int>(actuator_model::kClassCount)) return;
    scenario_features(scenario, cycle, out);

    const float vibration = clamp01(vibration_level);
    const float old_rms = std::fmax(out[actuator_model::VIB_RMS], 1e-6f);
    const float vibration_rms = 0.08f + 0.45f * vibration;
    const float energy_scale = std::fmin(25.0f, (vibration_rms / old_rms) * (vibration_rms / old_rms));
    out[actuator_model::VIB_RMS] = vibration_rms;
    out[actuator_model::VIB_PEAK] = vibration_rms * out[actuator_model::CREST_FACTOR];
    out[actuator_model::LOW_BAND_ENERGY] *= energy_scale;
    out[actuator_model::HIGH_BAND_ENERGY] *= energy_scale;

    const float bounded_current = std::fmax(0.8f, std::fmin(2.2f, current_a));
    const float ripple_rms = std::fmax(0.0f, out[actuator_model::CURRENT_RMS] -
                                            out[actuator_model::CURRENT_MEAN]);
    out[actuator_model::CURRENT_MEAN] = bounded_current;
    out[actuator_model::CURRENT_RMS] = bounded_current + ripple_rms;

    const float bounded_temperature = std::fmax(20.0f, std::fmin(80.0f, temperature_c));
    out[actuator_model::TEMPERATURE] = bounded_temperature;
    out[actuator_model::TEMPERATURE_SLOPE] = previous_temperature_available
        ? (bounded_temperature - previous_temperature_c) /
              static_cast<float>(actuator_firmware_config::kCycleIntervalSeconds)
        : 0.0f;

    const float vibration_anomaly = std::fmax(
        normalized_anomaly(out[actuator_model::VIB_RMS], 0.1f, 0.4f),
        normalized_anomaly(out[actuator_model::HIGH_BAND_ENERGY], 0.001f, 0.04f));
    const float current_anomaly = normalized_anomaly(
        out[actuator_model::CURRENT_RMS], 1.25f, 1.8f);
    const float temperature_anomaly = std::fmax(
        normalized_anomaly(out[actuator_model::TEMPERATURE], 35.0f, 50.0f),
        normalized_anomaly(out[actuator_model::TEMPERATURE_SLOPE], 0.002f, 0.025f));
    out[actuator_model::FUSION_SCORE] =
        0.5f * vibration_anomaly + 0.3f * current_anomaly + 0.2f * temperature_anomaly;
    if (actuator_model::kUsesHealthyBaseline) {
        float synthetic_baseline[actuator_model::kFeatureCount];
        scenario_features(scenario, 0, synthetic_baseline);
        if (!actuator_model::append_baseline_features(out,
                healthy_baseline ? healthy_baseline : synthetic_baseline)) {
            for (std::size_t i = 0; i < actuator_model::kFeatureCount; ++i)
                out[i] = std::numeric_limits<float>::quiet_NaN();
        }
    }
}

inline const char* risk_for_health(double health) {
    if (!std::isfinite(health)) return "UNAVAILABLE";
    if (health >= actuator_firmware_config::kLowHealthMin) return "LOW";
    if (health >= actuator_firmware_config::kMediumHealthMin) return "MEDIUM";
    return "HIGH";
}

class Monitor {
public:
    Monitor() { reset(); }

    void reset() {
        count_ = 0;
        last_cycle_ = -1.0;
            for (int i = 0; i < actuator_firmware_config::kHistorySamples; ++i) {
            cycles_[i] = health_[i] = std::numeric_limits<double>::quiet_NaN();
        }
    }

    bool process(const float* features, std::size_t count, double cycle, Assessment* out) {
        if (!out || !features || count != actuator_model::kFeatureCount ||
            !std::isfinite(cycle) || cycle < 0.0 || (count_ && cycle <= last_cycle_)) return false;
        double probabilities[actuator_model::kClassCount];
        const int fault = actuator_model::predict(features, count);
        if (fault == actuator_model::kUnavailable ||
            !actuator_model::predict_proba(features, count, probabilities)) return false;
        const double fusion = static_cast<double>(features[actuator_model::FUSION_SCORE]);
        if (!process_health(std::fmax(0.0, std::fmin(1.0, fusion)), cycle, out)) return false;
        out->fault = fault;
        for (std::size_t i = 0; i < actuator_model::kClassCount; ++i) out->probabilities[i] = probabilities[i];
        return true;
    }

    // Independent health/trend path for measured physical condition scores.
    // No synthetic classifier inputs or invented fault labels are needed.
    bool process_health(double fusion, double cycle, Assessment* out) {
        if (!out || !std::isfinite(fusion) || fusion < 0.0 || fusion > 1.0 ||
            !std::isfinite(cycle) || cycle < 0.0 || (count_ && cycle <= last_cycle_)) return false;
        const double health = 100.0 * (1.0 - fusion);
        append(cycle, health);
        out->fault = actuator_model::kUnavailable;
        for (std::size_t i = 0; i < actuator_model::kClassCount; ++i)
            out->probabilities[i] = std::numeric_limits<double>::quiet_NaN();
        out->health = health;
        out->risk = risk_for_health(health);
        estimate_rul(out);
        return true;
    }

private:
    double cycles_[actuator_firmware_config::kHistorySamples];
    double health_[actuator_firmware_config::kHistorySamples];
    int count_;
    double last_cycle_;

    void append(double cycle, double health) {
        if (count_ == actuator_firmware_config::kHistorySamples) {
            for (int i = 1; i < actuator_firmware_config::kHistorySamples; ++i) {
                cycles_[i - 1] = cycles_[i];
                health_[i - 1] = health_[i];
            }
            --count_;
        }
        cycles_[count_] = cycle;
        health_[count_] = health;
        ++count_;
        last_cycle_ = cycle;
    }

    void unavailable(Assessment* out, const char* trend, const char* status,
                     double slope = std::numeric_limits<double>::quiet_NaN(),
                     double r_squared = std::numeric_limits<double>::quiet_NaN()) const {
        out->trend = trend;
        out->rul_status = status;
        out->slope = slope;
        out->r_squared = r_squared;
        out->predicted_failure_cycle = std::numeric_limits<double>::quiet_NaN();
        out->rul_cycles = std::numeric_limits<double>::quiet_NaN();
        out->samples_used = count_;
    }

    void estimate_rul(Assessment* out) const {
        if (out->health <= actuator_firmware_config::kFailureHealth) {
            unavailable(out, "FAILED", "ALREADY_FAILED");
            out->predicted_failure_cycle = last_cycle_;
            out->rul_cycles = 0.0;
            return;
        }
        if (count_ < actuator_firmware_config::kMinimumSamples) {
            unavailable(out, "UNAVAILABLE", "INSUFFICIENT_DATA");
            return;
        }
        double mean_x = 0.0, mean_y = 0.0;
        for (int i = 0; i < count_; ++i) { mean_x += cycles_[i]; mean_y += health_[i]; }
        mean_x /= count_;
        mean_y /= count_;
        double xx = 0.0, xy = 0.0, yy = 0.0;
        for (int i = 0; i < count_; ++i) {
            const double dx = cycles_[i] - mean_x;
            const double dy = health_[i] - mean_y;
            xx += dx * dx; xy += dx * dy; yy += dy * dy;
        }
        if (!(xx > 0.0) || !std::isfinite(xx)) {
            unavailable(out, "UNAVAILABLE", "INSUFFICIENT_DATA");
            return;
        }
        const double slope = xy / xx;
        double residual = 0.0;
        for (int i = 0; i < count_; ++i) {
            const double error = health_[i] - (mean_y + slope * (cycles_[i] - mean_x));
            residual += error * error;
        }
        const double r2 = yy == 0.0 ? 1.0 : std::fmax(0.0, std::fmin(1.0, 1.0 - residual / yy));
        const double tolerance = std::fmax(1e-12, actuator_firmware_config::kMinimumDegradation * 1e-12);
        if (slope > actuator_firmware_config::kMinimumDegradation + tolerance) {
            unavailable(out, "IMPROVING", "IMPROVING_TREND", slope, r2); return;
        }
        if (slope >= -actuator_firmware_config::kMinimumDegradation - tolerance) {
            unavailable(out, "FLAT", "FLAT_TREND", slope, r2); return;
        }
        if (r2 < actuator_firmware_config::kMinimumRSquared) {
            unavailable(out, "DEGRADING", "LOW_CONFIDENCE", slope, r2); return;
        }
        const double predicted = mean_x + (actuator_firmware_config::kFailureHealth - mean_y) / slope;
        const double rul = predicted - last_cycle_;
        if (!std::isfinite(predicted) || rul <= 0.0) {
            unavailable(out, "DEGRADING", "FAILURE_PREDICTED_IN_PAST", slope, r2); return;
        }
        out->trend = "DEGRADING";
        out->rul_status = "AVAILABLE";
        out->slope = slope;
        out->r_squared = r2;
        out->predicted_failure_cycle = predicted;
        out->rul_cycles = rul;
        out->samples_used = count_;
    }
};

}  // namespace actuator_firmware
#endif
