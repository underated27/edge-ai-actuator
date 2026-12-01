"""Canonical deployment ordering. Exporters must generate C definitions from here."""

FAULT_LABELS = ("healthy", "bearing_wear", "imbalance", "misalignment")
UNAVAILABLE_FAULT = "UNAVAILABLE"
FEATURE_COLUMNS = (
    "vib_rms", "vib_peak", "crest_factor", "dominant_frequency",
    "low_band_energy", "high_band_energy", "current_rms", "current_mean",
    "temperature", "temperature_slope", "fusion_score",
)
# Fusion is appended after sensor feature extraction. Derive the sensor
# schema here so extraction, future training, and export share a single ordering.
SENSOR_FEATURE_COLUMNS = FEATURE_COLUMNS[:-1]
SENSOR_NAMES = ("vibration", "current", "temperature")
SENSOR_FEATURE_GROUPS = {
    "vibration": SENSOR_FEATURE_COLUMNS[:6],
    "current": SENSOR_FEATURE_COLUMNS[6:8],
    "temperature": SENSOR_FEATURE_COLUMNS[8:],
}
RISK_LEVELS = ("LOW", "MEDIUM", "HIGH")
UNAVAILABLE_RISK = "UNAVAILABLE"
DEGRADATION_TRENDS = ("DEGRADING", "FLAT", "IMPROVING", "FAILED", "UNAVAILABLE")
RUL_STATUSES = (
    "AVAILABLE", "ALREADY_FAILED", "INSUFFICIENT_DATA",
    "CURRENT_HEALTH_UNAVAILABLE", "FLAT_TREND", "IMPROVING_TREND",
    "LOW_CONFIDENCE", "FAILURE_PREDICTED_IN_PAST",
)
