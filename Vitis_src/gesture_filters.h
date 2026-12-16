/*
 * gesture_filters.h - causal fixed-point FIR and IIR low-pass filters for the 6 IMU channels.
 *
 * Bit-exact with ml/common.py (fir_fixed / iir_fixed). Coefficients come from the generated
 * filter_coeffs.h (ml/filter_design.py). Runs on the ZYNQ PS, one sample at a time:
 *
 *     fir_state_t fir;  fir_init(&fir);
 *     iir_state_t iir;  iir_init(&iir);
 *     ...every 10 ms:
 *     fir_step(&fir, raw, out_fir);     // raw: int16[6] counts -> out_fir: int16[6]
 *     iir_step(&iir, raw, out_iir);
 *
 * Both start from zero state, so the first ~0.5 s after init are a start-up transient
 * (gravity ~8200 counts appears as a step). Discard them, as the training data does.
 */
#ifndef GESTURE_FILTERS_H
#define GESTURE_FILTERS_H

#include <stdint.h>
#include "filter_coeffs.h"

typedef struct {
    int16_t hist[FIR_NTAPS][FILT_NCH];  /* circular buffer of past inputs */
    int     pos;                        /* index of the newest sample */
} fir_state_t;

typedef struct {
    int32_t x1[IIR_NSEC][FILT_NCH], x2[IIR_NSEC][FILT_NCH];   /* section inputs  (Q.8 counts) */
    int32_t y1[IIR_NSEC][FILT_NCH], y2[IIR_NSEC][FILT_NCH];   /* section outputs (Q.8 counts) */
} iir_state_t;

void fir_init(fir_state_t *s);
void fir_step(fir_state_t *s, const int16_t in[FILT_NCH], int16_t out[FILT_NCH]);

void iir_init(iir_state_t *s);
void iir_step(iir_state_t *s, const int16_t in[FILT_NCH], int16_t out[FILT_NCH]);

#endif
