#include "irrigation_kernels.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>

int main(void) {
    /* 1. Test ESP32 trimmed-mean ADC stabilization */
    int32_t adc_samples[20] = {
        999, 150, 152, 149, 151,
        150, 148, 153, 150, 151,
        149, 152, 150, 151, 150,
        149, 152, 151, 150, 5
    };
    int32_t stable = esp32_read_soil_stable(adc_samples, 20);
    assert(stable >= 149 && stable <= 152);

    /* 2. Test inverted capacitive ADC -> % mapping (sketch_oct11a.ino range) */
    double wet_pct = adc_to_moisture_pct(50, 50, 900);
    double dry_pct = adc_to_moisture_pct(900, 50, 900);
    double mid_pct = adc_to_moisture_pct(475, 50, 900);
    assert(fabs(wet_pct - 100.0) < 1e-6);
    assert(fabs(dry_pct - 0.0) < 1e-6);
    assert(fabs(mid_pct - 50.0) < 1e-6);
    assert(moisture_pct_to_adc(50.0, 50, 900) == 475);

    /* 3. Test evapotranspiration physics step */
    double hot_dry_next = compute_evapotranspiration_step(45.0, 35.0, 30.0, 0.9, 0.0, 0.0, 0.05);
    assert(hot_dry_next < 45.0);
    double irrigated_next = compute_evapotranspiration_step(30.0, 24.0, 65.0, 0.1, 0.0, 12.0, 0.05);
    assert(irrigated_next > 35.0);

    /* 4. Test pump hysteresis */
    int32_t on_when_dry = evaluate_pump_hysteresis(32.0, 26.0, 30.0, 58.0, 0, 10.0, 4.0);
    assert(on_when_dry == 1);
    int32_t stay_on_until_wet = evaluate_pump_hysteresis(45.0, 46.0, 30.0, 58.0, 1, 10.0, 4.0);
    assert(stay_on_until_wet == 1);
    int32_t off_when_wet = evaluate_pump_hysteresis(60.0, 61.0, 30.0, 58.0, 1, 10.0, 4.0);
    assert(off_when_wet == 0);

    /* 5. Test regression metrics */
    double y_true[4] = {40.0, 50.0, 60.0, 70.0};
    double y_pred[4] = {42.0, 48.0, 62.0, 68.0};
    double rmse = 0.0, mae = 0.0, mape = 0.0, r2 = 0.0;
    int32_t rc = compute_regression_metrics(y_true, y_pred, 4, &rmse, &mae, &mape, &r2);
    assert(rc == 0);
    assert(fabs(rmse - 2.0) < 1e-6);
    assert(fabs(mae - 2.0) < 1e-6);
    assert(r2 > 0.95);

    printf("ALL C ENGINE TESTS PASSED (stable=%d, rmse=%.4f, r2=%.4f)\n", stable, rmse, r2);
    return 0;
}
