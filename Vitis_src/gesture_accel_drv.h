/*
 * gesture_accel_drv.h — AXI-Lite driver for the shared CNN / SNN HLS IP (gesture_accel).
 */
#ifndef GESTURE_ACCEL_DRV_H
#define GESTURE_ACCEL_DRV_H

#include <stdint.h>
#include "xil_types.h"

#define ACCEL_T          150U   /* 3.0 s at 50 Hz */
#define ACCEL_CIN        6U     /* ax, ay, az, gx, gy, gz */
#define ACCEL_WIN_LEN    (ACCEL_T * ACCEL_CIN)  /* 900 int16 samples */
#define ACCEL_NCLS       5U     /* circle, square, triangle, line, idle */

typedef struct {
    int32_t pred_class;
    int32_t logits[ACCEL_NCLS];
    int32_t spikes[3];          /* SNN: [input, layer1, layer2]; CNN: [0, 0, 0] */
    u32     write_ticks;        /* PS -> PL AXI-Lite write time */
    u32     infer_ticks;        /* ap_start -> ap_done PL execution time */
    u32     read_ticks;         /* PL -> PS AXI-Lite readback time */
} accel_result_t;

int accel_run(const int16_t x_in[ACCEL_WIN_LEN], accel_result_t *res);
int accel_is_idle(void);

#endif
