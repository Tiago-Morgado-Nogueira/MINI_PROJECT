// snn_mlp.cpp - spiking MLP gesture classifier accelerator (Vitis HLS, xc7z020clg400-1)
//
// Per time step t (150 steps = 3 s at 50 Hz):
//   encoder : per channel a reference follows the signal in steps of TH_c counts; UP spike if
//             x - ref >= TH_c, DOWN spike if x - ref <= -TH_c (12 binary inputs)
//   layer 1 : 64 LIF neurons, I = bias + sum of the weights of the inputs that spiked (no multiplier)
//   layer 2 : 32 LIF neurons fed by the layer-1 spikes
//   LIF     : mem = round(mem * BETA_Q >> 15) + I - spk_prev * THR ; spk = mem > THR   (THR = 1.0)
//   readout : each layer-2 spike of neuron j in time bin b adds WO[:, b*32+j] to 5 accumulators
// The only multiplication is the membrane leak (beta). Bit-exact with the Python integer model.
//
// EVENT-DRIVEN: only the inputs that spiked are processed. Each spike adds its weight column to ALL
// neurons of the next layer in one cycle (neurons fully partitioned/unrolled, adders only), so this part
// grows with the number of spikes, not with the number of synapses (12x64 + 64x32). The LIF update
// (leak multiply) is pipelined one neuron per cycle: 96 parallel multipliers would not fit the DFX region.
#include "snn_mlp.h"

static inline snn_mem_t leak(snn_mem_t m) {
    return (snn_mem_t)(((int64_t)m * SNN_BETA_Q + (1 << (SNN_BETA_SH - 1))) >> SNN_BETA_SH);
}

// SAME top-level name and ports as ds_cnn.cpp (gesture_accel): the two IPs are interchangeable
// reconfigurable modules for DFX and the PS driver/register map is identical for both.
void gesture_accel(const int16_t x_in[SNN_T * SNN_CIN], int32_t logits[SNN_NCLS], int32_t *cls, int32_t spikes[3]) {
#pragma HLS INTERFACE s_axilite port=x_in bundle=control
#pragma HLS INTERFACE s_axilite port=logits bundle=control
#pragma HLS INTERFACE s_axilite port=cls bundle=control
#pragma HLS INTERFACE s_axilite port=spikes bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

    int32_t ref[SNN_CIN];                    // encoder references (counts)
    uint8_t s_in[SNN_NIN];                   // input spikes of this step
    snn_mem_t m1[SNN_H1], m2[SNN_H2];        // membranes
    uint8_t s1[SNN_H1], s2[SNN_H2];          // spikes (of the previous step until overwritten)
    snn_acc_t acc[SNN_NCLS];
    int32_t n_in = 0, n_1 = 0, n_2 = 0;

    // all neurons of a layer are updated in parallel: one bank per neuron
#pragma HLS ARRAY_PARTITION variable=SNN_W1 dim=1 complete
#pragma HLS ARRAY_PARTITION variable=SNN_W2 dim=1 complete
#pragma HLS ARRAY_PARTITION variable=SNN_WO dim=1 complete
#pragma HLS ARRAY_PARTITION variable=SNN_B1 complete
#pragma HLS ARRAY_PARTITION variable=SNN_B2 complete
#pragma HLS ARRAY_PARTITION variable=m1 complete
#pragma HLS ARRAY_PARTITION variable=m2 complete
#pragma HLS ARRAY_PARTITION variable=s1 complete
#pragma HLS ARRAY_PARTITION variable=s2 complete
#pragma HLS ARRAY_PARTITION variable=acc complete
#pragma HLS ARRAY_PARTITION variable=ref complete
#pragma HLS ARRAY_PARTITION variable=SNN_TH complete
    snn_mem_t I1[SNN_H1], I2[SNN_H2];        // input currents accumulated from the events
    uint8_t ev[SNN_H1];                      // list of the indices that spiked (event queue)
#pragma HLS ARRAY_PARTITION variable=I1 complete
#pragma HLS ARRAY_PARTITION variable=I2 complete

INIT_C:
    for (int c = 0; c < SNN_CIN; c++) ref[c] = x_in[c];
INIT_1:
    for (int n = 0; n < SNN_H1; n++) { m1[n] = 0; s1[n] = 0; }
INIT_2:
    for (int n = 0; n < SNN_H2; n++) { m2[n] = 0; s2[n] = 0; }
INIT_K:
    for (int k = 0; k < SNN_NCLS; k++) acc[k] = 0;

STEP:
    for (int t = 0; t < SNN_T; t++) {
        const int b = (t / SNN_L < SNN_NBINS) ? t / SNN_L : SNN_NBINS - 1;      // readout time bin

        // ------------------------------------------------------------ send-on-delta encoder
    ENC:
        for (int c = 0; c < SNN_CIN; c++) {
#pragma HLS UNROLL
            const int32_t d = (int32_t)x_in[t * SNN_CIN + c] - ref[c];
            const uint8_t up = d >= SNN_TH[c];
            const uint8_t dn = d <= -SNN_TH[c];
            ref[c] += up ? SNN_TH[c] : (dn ? -SNN_TH[c] : 0);
            s_in[c] = up;
            s_in[SNN_CIN + c] = dn;
            n_in += up + dn;
        }

        // ------------------------------------------------------------ EVENT-DRIVEN
        int n_ev = 0;
    EV_IN:                                           // input events of this step
        for (int i = 0; i < SNN_NIN; i++) {
#pragma HLS PIPELINE II=1
            if (s_in[i]) ev[n_ev++] = i;
        }
    L1_INIT:
        for (int n = 0; n < SNN_H1; n++) {
#pragma HLS UNROLL
            I1[n] = SNN_B1[n];
        }
    L1_EV:                                           // one input spike per cycle, 64 neurons in parallel
        for (int e = 0; e < n_ev; e++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=0 max=12 avg=4
            const int i = ev[e];
        L1_N:
            for (int n = 0; n < SNN_H1; n++) I1[n] += SNN_W1[n][i];
        }
        n_ev = 0;
    L1_LIF:                                          // LIF updates: one neuron per cycle (the leak multiply is
        for (int n = 0; n < SNN_H1; n++) {             // shared -> 2 DSPs instead of one multiplier per neuron)
#pragma HLS PIPELINE II=1
            const snn_mem_t m = leak(m1[n]) + I1[n] - (s1[n] ? SNN_THR1 : 0);
            m1[n] = m;
            s1[n] = m > SNN_THR1;
        }
    EV_1:
        for (int n = 0; n < SNN_H1; n++) {
#pragma HLS PIPELINE II=1
            if (s1[n]) ev[n_ev++] = n;
        }
        n_1 += n_ev;
    L2_INIT:
        for (int n = 0; n < SNN_H2; n++) {
#pragma HLS UNROLL
            I2[n] = SNN_B2[n];
        }
    L2_EV:
        for (int e = 0; e < n_ev; e++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=0 max=64 avg=10
            const int i = ev[e];
        L2_N:
            for (int n = 0; n < SNN_H2; n++) I2[n] += SNN_W2[n][i];
        }
    L2_LIF:
        for (int n = 0; n < SNN_H2; n++) {
#pragma HLS PIPELINE II=1
            const snn_mem_t m = leak(m2[n]) + I2[n] - (s2[n] ? SNN_THR2 : 0);
            m2[n] = m;
            s2[n] = m > SNN_THR2;
        }
    RO:                                              // each layer-2 spike: 5 additions in parallel
        for (int j = 0; j < SNN_H2; j++) {
#pragma HLS PIPELINE II=1
            if (s2[j]) {
                n_2++;
            RO_K:
                for (int k = 0; k < SNN_NCLS; k++) acc[k] += SNN_WO[k][b * SNN_H2 + j];
            }
        }
    }

    int32_t best = 0;
    snn_acc_t best_v = 0;
OUT:
    for (int k = 0; k < SNN_NCLS; k++) {
        const snn_acc_t v = acc[k] + SNN_BO[k];       // + L * bias of the readout
        logits[k] = (int32_t)v;
        if (k == 0 || v > best_v) { best = k; best_v = v; }   // first maximum, like numpy argmax
    }
    *cls = best;
    spikes[0] = n_in;
    spikes[1] = n_1;
    spikes[2] = n_2;
}
