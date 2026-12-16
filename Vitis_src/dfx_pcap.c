/*
 * dfx_pcap.c — Runtime Dynamic Function eXchange (DFX) via Zynq-7000 PCAP + DFX Decoupler.
 */
#include "dfx_pcap.h"
#include "gesture_accel_drv.h"
#include "xparameters.h"
#include "xdevcfg.h"
#include "xgpio.h"
#include "xil_cache.h"
#include "xiltimer.h"
#include "xstatus.h"

#ifdef XPAR_XDEVCFG_0_BASEADDR
#define DEVCFG_BASEADDR XPAR_XDEVCFG_0_BASEADDR
#else
#define DEVCFG_BASEADDR 0xF8007000U
#endif

#ifdef XPAR_AXI_GPIO_0_BASEADDR
#define GPIO_DECOUPLE_BASEADDR XPAR_AXI_GPIO_0_BASEADDR
#else
#define GPIO_DECOUPLE_BASEADDR 0x41200000U
#endif

#ifndef COUNTS_PER_SECOND
#define COUNTS_PER_SECOND 325000000ULL
#endif
#define DFX_TIMER_HZ ((unsigned long long)(COUNTS_PER_SECOND))

extern const u8 cnn_partial_bin_start[];
extern const u8 cnn_partial_bin_end[];
extern const u8 snn_partial_bin_start[];
extern const u8 snn_partial_bin_end[];

static XDcfg DcfgInst;
static XGpio GpioDecouple;
static int dfx_ready = 0;
static dfx_model_t active_model = MODEL_CNN;

int dfx_init(void)
{
    XGpio_Config *gcfg = XGpio_LookupConfig(GPIO_DECOUPLE_BASEADDR);
    if (!gcfg) return XST_FAILURE;
    if (XGpio_CfgInitialize(&GpioDecouple, gcfg, gcfg->BaseAddress) != XST_SUCCESS) {
        return XST_FAILURE;
    }
    XGpio_SetDataDirection(&GpioDecouple, 1U, 0x0U);
    XGpio_DiscreteWrite(&GpioDecouple, 1U, 0x0U);

    XDcfg_Config *dcfg = XDcfg_LookupConfig(DEVCFG_BASEADDR);
    if (!dcfg) return XST_FAILURE;
    if (XDcfg_CfgInitialize(&DcfgInst, dcfg, dcfg->BaseAddr) != XST_SUCCESS) {
        return XST_FAILURE;
    }

    XDcfg_SetLockRegister(&DcfgInst, XDCFG_UNLOCK_DATA);
    XDcfg_EnablePCAP(&DcfgInst);
    XDcfg_SetControlRegister(&DcfgInst, XDCFG_CTRL_PCAP_MODE_MASK | XDCFG_CTRL_PCAP_PR_MASK);

    dfx_ready = 1;
    active_model = MODEL_CNN;
    return XST_SUCCESS;
}

dfx_model_t dfx_current_model(void)
{
    return active_model;
}

int dfx_switch_model(dfx_model_t target, u32 *reconfig_ticks, u32 *bitstream_bytes)
{
    if (!dfx_ready) return XST_FAILURE;

    const u8 *buf = (target == MODEL_CNN) ? cnn_partial_bin_start : snn_partial_bin_start;
    const u8 *end = (target == MODEL_CNN) ? cnn_partial_bin_end   : snn_partial_bin_end;
    u32 len_bytes = (u32)(end - buf);
    u32 len_words = len_bytes / 4U;

    if (bitstream_bytes) *bitstream_bytes = len_bytes;

    XTime t_start, t_now;
    XTime_GetTime(&t_start);
    while (!accel_is_idle()) {
        XTime_GetTime(&t_now);
        if ((t_now - t_start) > (XTime)(DFX_TIMER_HZ / 10ULL)) {
            break;
        }
    }

    XGpio_DiscreteWrite(&GpioDecouple, 1U, 0x1U);
    Xil_DCacheFlushRange((UINTPTR)buf, len_bytes);

    XDcfg_IntrClear(&DcfgInst, XDCFG_IXR_DMA_DONE_MASK | XDCFG_IXR_D_P_DONE_MASK |
                               XDCFG_IXR_ERROR_FLAGS_MASK);

    int st = XDcfg_Transfer(&DcfgInst,
                            (u8 *)buf, len_words,
                            (u8 *)XDCFG_DMA_INVALID_ADDRESS, 0U,
                            XDCFG_NON_SECURE_PCAP_WRITE);
    if (st != XST_SUCCESS) {
        XGpio_DiscreteWrite(&GpioDecouple, 1U, 0x0U);
        return XST_FAILURE;
    }

    const u32 done_mask = XDCFG_IXR_DMA_DONE_MASK | XDCFG_IXR_D_P_DONE_MASK;
    const u32 err_mask  = XDCFG_IXR_ERROR_FLAGS_MASK;
    const XTime timeout = (XTime)(DFX_TIMER_HZ * 2ULL);
    while (1) {
        u32 isr = XDcfg_IntrGetStatus(&DcfgInst);
        if ((isr & err_mask) != 0U) {
            XGpio_DiscreteWrite(&GpioDecouple, 1U, 0x0U);
            return XST_FAILURE;
        }
        if ((isr & done_mask) == done_mask) {
            break;
        }
        XTime_GetTime(&t_now);
        if ((t_now - t_start) > timeout) {
            XGpio_DiscreteWrite(&GpioDecouple, 1U, 0x0U);
            return XST_FAILURE;
        }
    }

    XGpio_DiscreteWrite(&GpioDecouple, 1U, 0x0U);

    XTime t_end;
    XTime_GetTime(&t_end);
    if (reconfig_ticks) *reconfig_ticks = (u32)(t_end - t_start);

    active_model = target;
    return XST_SUCCESS;
}
