#include "irrigation_kernels.h"

#include <math.h>
#include <stddef.h>
#include <stdlib.h>

static int compare_int32(const void *a, const void *b) {
    int32_t va = *(const int32_t *)a;
    int32_t vb = *(const int32_t *)b;
    if (va < vb) return -1;
    if (va > vb) return 1;
    return 0;
}

static double clamp_double(double val, double lo, double hi) {
    if (val < lo) return lo;
    if (val > hi) return hi;
    return val;
}

int32_t esp32_read_soil_stable(const int32_t *samples, int32_t n_samples) {
    if (samples == NULL || n_samples <= 0) {
        return -1;
    }

    int32_t stack_buf[64];
    int32_t *buf = stack_buf;
    int allocated = 0;

    if (n_samples > 64) {
        buf = (int32_t *)malloc((size_t)n_samples * sizeof(int32_t));
        if (buf == NULL) {
            return -1;
        }
        allocated = 1;
    }

    for (int32_t i = 0; i < n_samples; i++) {
        buf[i] = samples[i];
    }

    qsort(buf, (size_t)n_samples, sizeof(int32_t), compare_int32);

    int32_t trim = n_samples / 5;
    int32_t start = trim;
    int32_t end = n_samples - trim;
    if (end <= start) {
        start = 0;
        end = n_samples;
    }

    int64_t sum = 0;
    for (int32_t i = start; i < end; i++) {
        sum += buf[i];
    }

    int32_t result = (int32_t)(sum / (end - start));
    if (allocated) {
        free(buf);
    }
    return result;
}

double adc_to_moisture_pct(int32_t raw_adc, int32_t wet_adc, int32_t dry_adc) {
    if (wet_adc == dry_adc) {
        return 50.0;
    }
    double pct = ((double)(dry_adc - raw_adc) / (double)(dry_adc - wet_adc)) * 100.0;
    return clamp_double(pct, 0.0, 100.0);
}

int32_t moisture_pct_to_adc(double moisture_pct, int32_t wet_adc, int32_t dry_adc) {
    double clamped = clamp_double(moisture_pct, 0.0, 100.0) / 100.0;
    double adc = (double)dry_adc - clamped * (double)(dry_adc - wet_adc);
    return (int32_t)llround(clamp_double(adc, 0.0, 4095.0));
}

double compute_evapotranspiration_step(
    double soil_moisture,
    double temp_c,
    double humidity_pct,
    double solar_norm,
    double rain_mm,
    double irrigation_mm,
    double drainage_rate
) {
    double hum_clamped = clamp_double(humidity_pct, 5.0, 100.0);
    double solar_clamped = clamp_double(solar_norm, 0.0, 1.0);

    /* Saturation vapor pressure (Tetens equation, kPa) */
    double es = 0.6108 * exp((17.27 * temp_c) / (temp_c + 237.3));
    double ea = es * (hum_clamped / 100.0);
    double vpd = es - ea;
    if (vpd < 0.0) {
        vpd = 0.0;
    }

    /* Evapotranspiration moisture loss (% per hour) */
    double et_loss = 0.12 + 0.36 * vpd + 0.45 * solar_clamped;

    /* Scale ET down when soil approaches wilting point */
    double stress_factor = clamp_double(soil_moisture / 35.0, 0.25, 1.25);
    et_loss *= stress_factor;

    /* Deep percolation drainage above field capacity (~65%) */
    double excess = (soil_moisture > 65.0) ? (soil_moisture - 65.0) : 0.0;
    double drainage = drainage_rate * excess;

    /* Moisture gain from rainfall and irrigation (infiltration efficiency) */
    double gain = (rain_mm * 0.85) + (irrigation_mm * 0.92);

    double next_moisture = soil_moisture - et_loss - drainage + gain;
    return clamp_double(next_moisture, 5.0, 95.0);
}

int32_t evaluate_pump_hysteresis(
    double current_moisture,
    double predicted_min_moisture,
    double dry_threshold,
    double wet_threshold,
    int32_t current_pump_on,
    double elapsed_since_switch_sec,
    double cooldown_sec
) {
    double effective_moisture =
        (predicted_min_moisture < current_moisture) ? predicted_min_moisture : current_moisture;

    if (current_pump_on) {
        if (current_moisture >= wet_threshold) {
            return 0;
        }
        return 1;
    } else {
        if (elapsed_since_switch_sec >= cooldown_sec && effective_moisture <= dry_threshold) {
            return 1;
        }
        return 0;
    }
}

int32_t compute_regression_metrics(
    const double *y_true,
    const double *y_pred,
    int32_t n,
    double *out_rmse,
    double *out_mae,
    double *out_mape,
    double *out_r2
) {
    if (y_true == NULL || y_pred == NULL || n <= 0 ||
        out_rmse == NULL || out_mae == NULL || out_mape == NULL || out_r2 == NULL) {
        return -1;
    }

    double sum_sq = 0.0;
    double sum_abs = 0.0;
    double sum_ape = 0.0;
    double sum_y = 0.0;
    int32_t mape_count = 0;

    for (int32_t i = 0; i < n; i++) {
        double yt = y_true[i];
        double yp = y_pred[i];
        double err = yp - yt;
        sum_sq += err * err;
        sum_abs += fabs(err);
        sum_y += yt;
        if (fabs(yt) > 1e-6) {
            sum_ape += fabs(err / yt) * 100.0;
            mape_count++;
        }
    }

    double mean_y = sum_y / (double)n;
    double ss_tot = 0.0;
    for (int32_t i = 0; i < n; i++) {
        double diff = y_true[i] - mean_y;
        ss_tot += diff * diff;
    }

    *out_rmse = sqrt(sum_sq / (double)n);
    *out_mae = sum_abs / (double)n;
    *out_mape = (mape_count > 0) ? (sum_ape / (double)mape_count) : 0.0;
    *out_r2 = (ss_tot > 1e-12) ? (1.0 - (sum_sq / ss_tot)) : 0.0;
    return 0;
}
