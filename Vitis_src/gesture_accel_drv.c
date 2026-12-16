/*
 * gesture_accel_drv.c — AXI-Lite driver for gesture_accel (CNN and SNN).
 */
#include "gesture_accel_drv.h"
#include "xparameters.h"
#include "xil_io.h"
#include "xiltimer.h"
#include "xstatus.h"

#ifdef XPAR_RP_ACCEL_CNN_ACCEL_0_BASEADDR
#define ACCEL_BASEADDR XPAR_RP_ACCEL_CNN_ACCEL_0_BASEADDR
#else
#define ACCEL_BASEADDR 0x40000000U
#endif

#define REG_AP_CTRL     0x000U
#define REG_CLS_DATA    0x010U
#define REG_LOGITS_BASE 0x020U
#define REG_SPIKES_BASE 0x040U
#define REG_X_IN_BASE   0x800U

#define AP_START_MASK   0x01U
#define AP_DONE_MASK    0x02U
#define AP_IDLE_MASK    0x04U

#ifndef COUNTS_PER_SECOND
#define COUNTS_PER_SECOND 325000000ULL
#endif
#define ACCEL_TIMER_HZ  ((unsigned long long)(COUNTS_PER_SECOND))

int accel_is_idle(void)
{
    u32 ctrl = Xil_In32(ACCEL_BASEADDR + REG_AP_CTRL);
    return ((ctrl & AP_IDLE_MASK) != 0U) ? 1 : 0;
}

int accel_run(const int16_t x_in[ACCEL_WIN_LEN], accel_result_t *res)
{
    XTime t0, t1, t2, t3;

    XTime_GetTime(&t0);
    for (u32 i = 0; i < (ACCEL_WIN_LEN / 2U); i++) {
        u32 lo = (u32)(uint16_t)x_in[2U * i];
        u32 hi = (u32)(uint16_t)x_in[2U * i + 1U];
        Xil_Out32(ACCEL_BASEADDR + REG_X_IN_BASE + 4U * i, lo | (hi << 16));
    }
    XTime_GetTime(&t1);

    Xil_Out32(ACCEL_BASEADDR + REG_AP_CTRL, AP_START_MASK);
    const XTime timeout = (XTime)(ACCEL_TIMER_HZ / 10ULL);
    while ((Xil_In32(ACCEL_BASEADDR + REG_AP_CTRL) & AP_DONE_MASK) == 0U) {
        XTime now;
        XTime_GetTime(&now);
        if ((now - t1) > timeout) {
            return XST_FAILURE;
        }
    }
    XTime_GetTime(&t2);

    res->pred_class = (int32_t)Xil_In32(ACCEL_BASEADDR + REG_CLS_DATA);
    for (u32 k = 0; k < ACCEL_NCLS; k++) {
        res->logits[k] = (int32_t)Xil_In32(ACCEL_BASEADDR + REG_LOGITS_BASE + 4U * k);
    }
    for (u32 s = 0; s < 3U; s++) {
        res->spikes[s] = (int32_t)Xil_In32(ACCEL_BASEADDR + REG_SPIKES_BASE + 4U * s);
    }
    XTime_GetTime(&t3);

    res->write_ticks = (u32)(t1 - t0);
    res->infer_ticks = (u32)(t2 - t1);
    res->read_ticks  = (u32)(t3 - t2);
    return XST_SUCCESS;
}
