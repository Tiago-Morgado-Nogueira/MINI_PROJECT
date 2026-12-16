// ds_cnn.h - 1D CNN gesture classifier accelerator (Vitis HLS)
#pragma once
#include <stdint.h>
#include "cnn_weights.h"

#define CNN_UF 1      // output channels per cycle. 4 needed ~270 DSPs (> 220 in the device, > 120 in the DFX region);
                      // 1 -> ~70 DSPs, ~3.6k cycles (~40 us), negligible against the 3-s window

// x_in: one window, time-major int16 counts (IIR output decimated to 50 Hz): x_in[t*6 + c]
// logits: 5 class scores (int32, scale 2^-(FA2+FW3)); cls: argmax; spikes: unused by the CNN (written 0)
// SAME top-level name and ports as snn_mlp.cpp (gesture_accel): the two IPs are interchangeable
// reconfigurable modules for DFX and the PS driver/register map is identical for both.
void gesture_accel(const int16_t x_in[CNN_T * CNN_CIN], int32_t logits[CNN_NCLS], int32_t *cls, int32_t spikes[3]);
