// ds_cnn.cpp - 1D CNN gesture classifier accelerator (Vitis HLS, xc7z020clg400-1)
//
// Data flow (one 3-s window, 150 samples x 6 channels, all integer, see ml/export_hls.py):
//   x_in (AXI-Lite RAM) -> load_norm  : z[t][c]  = sat16(((x - MEAN) * INV + r) >> SH)        Q.FZ
//                       -> conv1_pool : 16 x conv k3 + ReLU, sum of 3 samples (avgpool3 x 3)  -> p1[50][16]
//                       -> conv2_pool : 16 x conv k3 + ReLU, sum of 2 samples (avgpool2 x 2)  -> p2[25][16]
//                       -> fc_argmax  : 5 x 400 MACs -> logits, class
// The 1/3 and 1/2 of the average pools are folded into the weights of the next layer, so pooling is an
// adder and requantisation is a rounding shift. The result is bit-exact with the Python integer model.
//
// Optimisations (pragmas below):
//   * PIPELINE II=1 on the output-channel loops: a new output channel starts every cycle
//   * the k x c MACs of a channel fully unrolled (18 for conv1, 48 for conv2 -> ~70 DSP48 in total).
//     4 channels in parallel would need ~270 DSPs: more than the device (220) and the DFX region (120)
//   * 3-tap line buffer per input channel: every input sample is read from memory only once
//   * weights partitioned so all MACs of a cycle read their weight in parallel (ROM -> registers/LUTs)
#include "ds_cnn.h"

static inline cnn_a_t sat_a(int64_t v) {
    return (cnn_a_t)(v > CNN_AMAX ? CNN_AMAX : (v < CNN_AMIN ? CNN_AMIN : v));
}
static inline int32_t round_shift(int32_t v, int sh) {     // sh > 0, round half up
    return (v + (1 << (sh - 1))) >> sh;
}

// ------------------------------------------------------------------------------------------------ stage 1
static void load_norm(const int16_t x_in[CNN_T * CNN_CIN], cnn_a_t z[CNN_T][CNN_CIN]) {
#pragma HLS ARRAY_PARTITION variable=CNN_MEAN complete
#pragma HLS ARRAY_PARTITION variable=CNN_INV complete
#pragma HLS ARRAY_PARTITION variable=CNN_SH complete
LOAD_T:
    for (int t = 0; t < CNN_T; t++) {
    LOAD_C:
        for (int c = 0; c < CNN_CIN; c++) {
#pragma HLS PIPELINE II=1
            int32_t d = (int32_t)x_in[t * CNN_CIN + c] - CNN_MEAN[c];
            int64_t p = (int64_t)d * CNN_INV[c];
            z[t][c] = sat_a((p + ((int64_t)1 << (CNN_SH[c] - 1))) >> CNN_SH[c]);
        }
    }
}

// ------------------------------------------------------------------------------------------------ stage 2
static void conv1_pool(const cnn_a_t z[CNN_T][CNN_CIN], cnn_a_t p1[CNN_T1][CNN_C1]) {
#pragma HLS ARRAY_PARTITION variable=CNN_W1 dim=2 complete
#pragma HLS ARRAY_PARTITION variable=CNN_W1 dim=3 complete
    cnn_a_t win[CNN_CIN][CNN_K];          // line buffer: z[t-1], z[t], z[t+1] for every channel
    int32_t acc_pool[CNN_C1];             // running sum of 3 ReLU outputs per output channel
#pragma HLS ARRAY_PARTITION variable=win complete dim=0
INIT1:
    for (int c = 0; c < CNN_CIN; c++) {
        win[c][1] = 0;                    // zero padding: z[-1] = 0
        win[c][2] = z[0][c];
    }
CONV1_T:
    for (int t = 0; t < CNN_T; t++) {
    SHIFT1:
        for (int c = 0; c < CNN_CIN; c++) {
#pragma HLS UNROLL
            win[c][0] = win[c][1];
            win[c][1] = win[c][2];
            win[c][2] = (t + 1 < CNN_T) ? z[t + 1][c] : (cnn_a_t)0;
        }
    CONV1_O:
        for (int o0 = 0; o0 < CNN_C1; o0 += CNN_UF) {
#pragma HLS PIPELINE II=1
        CONV1_U:
            for (int u = 0; u < CNN_UF; u++) {
                const int o = o0 + u;
                cnn_acc_t acc = CNN_B1[o];
            CONV1_C:
                for (int c = 0; c < CNN_CIN; c++) {
                CONV1_K:
                    for (int j = 0; j < CNN_K; j++) {
                        acc += (cnn_acc_t)CNN_W1[o][c][j] * win[c][j];
                    }
                }
                const int32_t r = acc > 0 ? (int32_t)acc : 0;                    // ReLU
                const int32_t s = (t % CNN_P1 == 0) ? r : acc_pool[o] + r;       // avgpool3 (x3)
                acc_pool[o] = s;
                if (t % CNN_P1 == CNN_P1 - 1) p1[t / CNN_P1][o] = sat_a(round_shift(s, CNN_R1));
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ stage 3
static void conv2_pool(const cnn_a_t p1[CNN_T1][CNN_C1], cnn_a_t p2[CNN_T2][CNN_C2]) {
#pragma HLS ARRAY_PARTITION variable=CNN_W2 dim=2 complete
#pragma HLS ARRAY_PARTITION variable=CNN_W2 dim=3 complete
    cnn_a_t win[CNN_C1][CNN_K];
    int32_t acc_pool[CNN_C2];
#pragma HLS ARRAY_PARTITION variable=win complete dim=0
INIT2:
    for (int c = 0; c < CNN_C1; c++) {
        win[c][1] = 0;
        win[c][2] = p1[0][c];
    }
CONV2_T:
    for (int t = 0; t < CNN_T1; t++) {
    SHIFT2:
        for (int c = 0; c < CNN_C1; c++) {
#pragma HLS UNROLL
            win[c][0] = win[c][1];
            win[c][1] = win[c][2];
            win[c][2] = (t + 1 < CNN_T1) ? p1[t + 1][c] : (cnn_a_t)0;
        }
    CONV2_O:
        for (int o0 = 0; o0 < CNN_C2; o0 += CNN_UF) {
#pragma HLS PIPELINE II=1
        CONV2_U:
            for (int u = 0; u < CNN_UF; u++) {
                const int o = o0 + u;
                cnn_acc_t acc = CNN_B2[o];
            CONV2_C:
                for (int c = 0; c < CNN_C1; c++) {
                CONV2_K:
                    for (int j = 0; j < CNN_K; j++) {
                        acc += (cnn_acc_t)CNN_W2[o][c][j] * win[c][j];
                    }
                }
                const int32_t r = acc > 0 ? (int32_t)acc : 0;
                const int32_t s = (t % CNN_P2 == 0) ? r : acc_pool[o] + r;       // avgpool2 (x2)
                acc_pool[o] = s;
                if (t % CNN_P2 == CNN_P2 - 1) p2[t / CNN_P2][o] = sat_a(round_shift(s, CNN_R2));
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ stage 4
static void fc_argmax(const cnn_a_t p2[CNN_T2][CNN_C2], int32_t logits[CNN_NCLS], int32_t *cls) {
#pragma HLS ARRAY_PARTITION variable=CNN_W3 dim=1 complete
#pragma HLS ARRAY_PARTITION variable=CNN_B3 complete
    cnn_acc_t acc[CNN_NCLS];
#pragma HLS ARRAY_PARTITION variable=acc complete
FC_INIT:
    for (int k = 0; k < CNN_NCLS; k++) acc[k] = CNN_B3[k];
FC_C:
    for (int c = 0; c < CNN_C2; c++) {          // feature index f = c*T2 + t (torch flatten order)
    FC_T:
        for (int t = 0; t < CNN_T2; t++) {
#pragma HLS PIPELINE II=1
            const cnn_a_t v = p2[t][c];
        FC_K:
            for (int k = 0; k < CNN_NCLS; k++) acc[k] += (cnn_acc_t)CNN_W3[k][c * CNN_T2 + t] * v;
        }
    }
    int32_t best = 0;
FC_OUT:
    for (int k = 0; k < CNN_NCLS; k++) {
        logits[k] = (int32_t)acc[k];
        if (acc[k] > acc[best]) best = k;           // first maximum, like numpy argmax
    }
    *cls = best;
}

// ------------------------------------------------------------------------------------------------ top
// SAME top-level name and ports as snn_mlp.cpp (gesture_accel): the two IPs are interchangeable
// reconfigurable modules for DFX and the PS driver/register map is identical for both.
void gesture_accel(const int16_t x_in[CNN_T * CNN_CIN], int32_t logits[CNN_NCLS], int32_t *cls, int32_t spikes[3]) {
    // AXI-Lite only: the PS writes the 900 samples into the IP's register RAM and reads back the result.
    // No HP port, DMA or cache flushing needed (900 x 16 bit = 450 32-bit writes per window).
#pragma HLS INTERFACE s_axilite port=x_in bundle=control
#pragma HLS INTERFACE s_axilite port=logits bundle=control
#pragma HLS INTERFACE s_axilite port=cls bundle=control
#pragma HLS INTERFACE s_axilite port=spikes bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    cnn_a_t z[CNN_T][CNN_CIN];
    cnn_a_t p1[CNN_T1][CNN_C1];
    cnn_a_t p2[CNN_T2][CNN_C2];
#pragma HLS ARRAY_PARTITION variable=z dim=2 complete
#pragma HLS ARRAY_PARTITION variable=p1 dim=2 complete
    load_norm(x_in, z);
    conv1_pool(z, p1);
    conv2_pool(p1, p2);
    fc_argmax(p2, logits, cls);
    spikes[0] = 0;
    spikes[1] = 0;
    spikes[2] = 0;
}
