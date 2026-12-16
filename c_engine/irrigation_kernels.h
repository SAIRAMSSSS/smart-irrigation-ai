#ifndef IRRIGATION_KERNELS_H
#define IRRIGATION_KERNELS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Stabilize raw ESP32 capacitive ADC readings via trimmed mean.
 * Mirrors readSoilStable() in sketch_oct11a.ino (sorts ascending and averages
 * the middle 60% of readings to reject capacitive spikes).
 *
 * Returns -1 on invalid input (null pointer or n_samples <= 0).
 */
int32_t esp32_read_soil_stable(const int32_t *samples, int32_t n_samples);

/**
 * Convert raw 12-bit ESP32 ADC value to calibrated soil moisture percentage [0, 100].
 * Supports both inverted capacitive sensors (wet_adc < dry_adc, as in sketch_oct11a.ino)
 * and direct sensors (wet_adc > dry_adc).
 */
double adc_to_moisture_pct(int32_t raw_adc, int32_t wet_adc, int32_t dry_adc);

/**
 * Convert soil moisture percentage [0, 100] back to estimated ESP32 raw ADC value.
 */
int32_t moisture_pct_to_adc(double moisture_pct, int32_t wet_adc, int32_t dry_adc);

/**
 * Physics-informed 1-hour soil water balance step for synthetic time-series
 * generation and counterfactual trajectory simulation.
 */
double compute_evapotranspiration_step(
    double soil_moisture,
    double temp_c,
    double humidity_pct,
    double solar_norm,
    double rain_mm,
    double irrigation_mm,
    double drainage_rate
);

/**
 * Deterministic hysteresis pump controller with safety cooldown.
 * Returns 1 for PUMP ON, 0 for PUMP OFF.
 */
int32_t evaluate_pump_hysteresis(
    double current_moisture,
    double predicted_min_moisture,
    double dry_threshold,
    double wet_threshold,
    int32_t current_pump_on,
    double elapsed_since_switch_sec,
    double cooldown_sec
);

/**
 * Fast C computation of RMSE, MAE, MAPE (%), and R^2 on regression arrays.
 * Returns 0 on success, -1 on invalid input.
 */
int32_t compute_regression_metrics(
    const double *y_true,
    const double *y_pred,
    int32_t n,
    double *out_rmse,
    double *out_mae,
    double *out_mape,
    double *out_r2
);

#ifdef __cplusplus
}
#endif

#endif /* IRRIGATION_KERNELS_H */
