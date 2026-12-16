/*
 * dfx_pcap.h — Runtime Dynamic Function eXchange (DFX) for CNN <-> SNN on Zynq-7000.
 */
#ifndef DFX_PCAP_H
#define DFX_PCAP_H

#include "xil_types.h"

typedef enum {
    MODEL_CNN = 0,
    MODEL_SNN = 1
} dfx_model_t;

int dfx_init(void);
int dfx_switch_model(dfx_model_t target, u32 *reconfig_ticks, u32 *bitstream_bytes);
dfx_model_t dfx_current_model(void);

#endif
