"""Only directly reproducible physical measurements enter the training matrix."""
CONDITIONS = ("stopped", "normal_running", "increased_load",
              "increased_vibration", "warmer_operation")
FEATURES = ("vibration_rms_m_s2", "current_magnitude_a", "temperature_c")
RAW_FEATURES = ("vibration_rms_m_s2", "current_mean_a", "temperature_c")
ROW_COLUMNS = (
    "data_origin", "run_id", "motor_id", "partition", "scenario",
    "condition_label", "label_basis", "elapsed_seconds", "nominal_supply_v", "simulated_rpm",
    "vibration_rms_m_s2", "current_mean_a", "current_magnitude_a", "temperature_c",
    "adc_mean_v", "current_zero_v", "accel_samples", "current_samples",
    "window_duration_ms", "sensors_valid", "coverage_ok", "training_eligible",
    "rul_target_minutes", "failure_observed",
)
