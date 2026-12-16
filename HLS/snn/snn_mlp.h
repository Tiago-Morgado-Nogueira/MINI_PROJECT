// snn_mlp.h - event-driven spiking MLP gesture classifier accelerator (Vitis HLS)
#pragma once
#include <stdint.h>
#include "snn_weights.h"

// x_in: window, time-major int16 counts (same input as ds_cnn): x_in[t*6 + c]
// logits: 5 readout accumulators (int32); cls: argmax; spikes: {input, layer 1, layer 2} spike counts
// SAME top-level name and ports as ds_cnn.cpp (gesture_accel): the two IPs are interchangeable
// reconfigurable modules for DFX and the PS driver/register map is identical for both.
void gesture_accel(const int16_t x_in[SNN_T * SNN_CIN], int32_t logits[SNN_NCLS], int32_t *cls, int32_t spikes[3]);
