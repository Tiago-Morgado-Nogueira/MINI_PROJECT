/*
 * gesture_filters.c - see gesture_filters.h. Every operation mirrors ml/common.py exactly:
 *   rounding  = (acc + 2^(n-1)) >> n   (arithmetic shift of a signed 64-bit value)
 *   saturation = clamp to int16 at the output, clamp to int32 between IIR sections.
 */
#include <string.h>
#include "gesture_filters.h"

static inline int16_t sat16(int64_t v)
{
    if (v > 32767) return 32767;
    if (v < -32768) return -32768;
    return (int16_t)v;
}

static inline int32_t sat32(int64_t v)
{
    if (v > 2147483647LL) return 2147483647;
    if (v < -2147483648LL) return (int32_t)(-2147483647 - 1);
    return (int32_t)v;
}

static inline int64_t rshift_round(int64_t v, int n)
{
    return (v + ((int64_t)1 << (n - 1))) >> n;
}

/* ------------------------------------------------------------------ FIR */
void fir_init(fir_state_t *s)
{
    memset(s, 0, sizeof(*s));
    s->pos = 0;
}

void fir_step(fir_state_t *s, const int16_t in[FILT_NCH], int16_t out[FILT_NCH])
{
    s->pos = (s->pos + 1) % FIR_NTAPS;
    for (int c = 0; c < FILT_NCH; c++) s->hist[s->pos][c] = in[c];

    for (int c = 0; c < FILT_NCH; c++) {
        int64_t acc = 0;
        int idx = s->pos;                       /* k = 0 -> newest sample */
        for (int k = 0; k < FIR_NTAPS; k++) {
            acc += (int64_t)fir_coef[k] * s->hist[idx][c];
            idx = (idx == 0) ? FIR_NTAPS - 1 : idx - 1;
        }
        out[c] = sat16(rshift_round(acc, FIR_COEF_FRAC));
    }
}

/* ------------------------------------------------------------------ IIR (Direct Form I biquads) */
void iir_init(iir_state_t *s)
{
    memset(s, 0, sizeof(*s));
}

void iir_step(iir_state_t *s, const int16_t in[FILT_NCH], int16_t out[FILT_NCH])
{
    for (int c = 0; c < FILT_NCH; c++) {
        int32_t x = (int32_t)in[c] * (1 << IIR_STATE_FRAC);   /* counts -> Q.8 */
        for (int k = 0; k < IIR_NSEC; k++) {
            const int32_t *q = iir_coef[k];                  /* b0 b1 b2 a1 a2 */
            int64_t acc = (int64_t)q[0] * x
                        + (int64_t)q[1] * s->x1[k][c]
                        + (int64_t)q[2] * s->x2[k][c]
                        - (int64_t)q[3] * s->y1[k][c]
                        - (int64_t)q[4] * s->y2[k][c];
            int32_t y = sat32(rshift_round(acc, IIR_COEF_FRAC));
            s->x2[k][c] = s->x1[k][c];
            s->x1[k][c] = x;
            s->y2[k][c] = s->y1[k][c];
            s->y1[k][c] = y;
            x = y;                                           /* input of the next section */
        }
        out[c] = sat16(rshift_round(x, IIR_STATE_FRAC));
    }
}
