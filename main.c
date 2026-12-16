/*
 * main.c - Mini Project: complete gesture-recognition system on the PYNQ-Z2 (ZYNQ XC7Z020).
 *
 *   IMU (LSM6DSO32, I2C, PS) -> FIR or IIR filter (PS, fixed point, bit-exact with Python)
 *   -> 100 Hz ring buffer -> window (3 s, decimated to 50 Hz = 150 x 6 int16)
 *   -> accelerator in the DFX partition (CNN or SNN, AXI-Lite, PL)
 *   -> RESULT frame on the UART: model, filter, gesture, sequence number, timestamp, timings.
 *
 * Normalisation (CNN) and spike encoding (SNN) are inside the accelerators, so both receive the
 * same int16 window. The CNN <-> SNN exchange uses DFX partial bitstreams loaded through the PCAP,
 * with the DFX Decoupler isolating the partition during reconfiguration (same method as Assignment 2).
 *
 * ------------------------------------------------------------------------------------------------
 * PC -> board commands: one ASCII byte, optionally followed by a binary payload (little-endian).
 *   'P'                 INFO frame + STATUS frame
 *   'I'                 STATUS frame
 *   'D'                 I2C diagnostics in plain text (only while acquisition is stopped)
 *   'S'                 start acquisition (resets sequence, timestamps, filter states, counters)
 *   'X'                 stop acquisition
 *   'T' u8              TRACE frames on/off (raw + filtered sample every 10 ms)
 *   'F' u8              filter: 0 raw, 1 FIR, 2 IIR (state reset + 1 s warm-up)
 *   'G'                 trigger: countdown 3-2-1 (1 s each, EVENT frames), GO, then 3-s window
 *   'C' u16             continuous mode: classify the last 3 s every <hop> samples (0 = off)
 *   'W' u8              also run the software reference on the ARM and compare (1) or not (0)
 *   'M' u8              switch the partition to model 0 = CNN / 1 = SNN (DFX)  -> SWAP frame
 *   'B' u8 u32 data     upload partial bitstream (.bin) of model u8, u32 bytes, into DDR
 *   'R' 1800B u8        replay: one window (900 int16, time-major) + checksum -> RESULT frame
 *   'K' u16             stall the main loop for u16 ms (test: dropped samples must be counted)
 * Every command except P, I, D, R, M answers with an ACK frame (code 0 = ok).
 *
 * Board -> PC frames: A5 5A <type> ... <checksum = sum(bytes[2..n-2]) & 0xFF>
 *   0x02 INFO   (12 B)  same as the dataset logger
 *   0x04 TRACE  (46 B)  seq, t_us, raw[6], filtered[6], filter, flags, i2c_ticks, filter_ticks
 *   0x05 EVENT  (13 B)  countdown 3 / 2 / 1 / 0 = GO, with sample seq and t_us
 *   0x06 RESULT (83 B)  see send_result()
 *   0x07 SWAP   (18 B)  target model, status, PCAP+decouple time, bitstream size, samples lost
 *   0x08 ACK    (6 B)   command, code
 *   0x09 STATUS (35 B)  state and counters
 * Timing fields are global-timer counts (325 MHz).
 * ------------------------------------------------------------------------------------------------
 */
#include <stdio.h>
#include <string.h>
#include "xparameters.h"
#include "xil_types.h"
#include "xstatus.h"
#include "xil_io.h"
#include "xil_cache.h"
#include "xuartps.h"
#include "xiicps.h"
#include "xgpio.h"
#include "xdevcfg.h"
#include "xiltimer.h"
#include "gesture_filters.h"
#include "sw_ref.h"

/* ---------------- addresses (Vivado Address Editor / Zynq TRM) ---------------- */
#define ACCEL_BASE          0x40000000U   /* rp_accel: cnn_accel or snn_accel (same register map) */
#define GPIO_DECOUPLE_BASE  0x41200000U   /* AXI GPIO bit 0 -> DFX Decoupler 'decouple' */
#define DEVCFG_BASE         0xF8007000U   /* PCAP */
#define UART_BASE           XPAR_XUARTPS_0_BASEADDR /* PS UART0 = PYNQ-Z2 USB-UART */
#if defined(XPAR_XUARTPS_0_DEVICE_ID)
#define UART_CONFIG_ID      XPAR_XUARTPS_0_DEVICE_ID
#else
#define UART_CONFIG_ID      UART_BASE
#endif
#define IIC_BASE            0xE0004000U   /* PS I2C0 (EMIO -> PMOD B) */
#define UART_BAUD           921600U       /* partial bitstreams are ~MBs: 115200 would take minutes */
#define IIC_SCLK_HZ         100000U

/* Set to 1 while debugging boot/UART on COM10; set to 0 for clean protocol runs */
#define BOOT_DIAG_PRINTS    1U

/* ---------------- accelerator register map (xgesture_accel_hw.h, identical for CNN and SNN) ----- */
#define ACC_AP_CTRL         0x000U        /* bit0 ap_start, bit1 ap_done (COR), bit2 ap_idle */
#define ACC_CLS             0x010U
#define ACC_CLS_CTRL        0x014U        /* bit0 cls_ap_vld (COR) */
#define ACC_LOGITS          0x020U        /* 5 x int32 */
#define ACC_SPIKES          0x040U        /* 3 x int32 (CNN writes 0) */
#define ACC_X_IN            0x800U        /* 900 x int16, two per 32-bit word */
#define ACC_TIMEOUT_TICKS   (TIMER_HZ / 100ULL)   /* 10 ms: >> worst-case latency (~0.5 ms) */

/* ---------------- timer ---------------- */
#ifndef COUNTS_PER_SECOND
#define COUNTS_PER_SECOND   325000000ULL
#endif
#define TIMER_HZ            ((unsigned long long)(COUNTS_PER_SECOND))

/* ---------------- signal chain ---------------- */
#define FS_HZ               100U
#define WIN_100HZ           300U          /* 3 s window at 100 Hz */
#define DECIM               2U            /* -> 150 samples at 50 Hz (same as training) */
#define WIN_T               (WIN_100HZ / DECIM)
#define NCH                 6U
#define RING                512U          /* power of two > WIN_100HZ */
#define WARMUP              100U          /* 1 s after a filter reset is not used in windows */
#define COUNTDOWN_STEP      100U          /* 1 s per countdown number (same protocol as the dataset) */

#define FILTER_RAW          0U
#define FILTER_FIR          1U
#define FILTER_IIR          2U
#define MODEL_CNN           0U
#define MODEL_SNN           1U
#define MODE_TRIGGER        0U
#define MODE_CONTINUOUS     1U
#define MODE_REPLAY         2U

/* partial bitstreams in DDR (512 MB on the PYNQ-Z2), as in Assignment 2 */
#define CNN_BIT_ADDR        0x10000000U
#define SNN_BIT_ADDR        0x10800000U
#define MAX_BIT_SIZE        0x00800000U

/* ---------------- LSM6DSO32 ---------------- */
#define IMU_ADDR_A          0x6AU
#define IMU_ADDR_B          0x6BU
#define IMU_WHO_AM_I_VALUE  0x6CU
#define REG_WHO_AM_I        0x0FU
#define REG_CTRL1_XL        0x10U
#define REG_CTRL2_G         0x11U
#define REG_CTRL3_C         0x12U
#define REG_OUTX_L_G        0x22U
#define ODR_CODE            0x5U
#define ACCEL_RANGE_G       4U
#define GYRO_RANGE_DPS      500U
#define CTRL1_XL_VALUE      ((ODR_CODE << 4) | (0x0U << 2))
#define CTRL2_G_VALUE       ((ODR_CODE << 4) | (0x1U << 2))

/* ---------------- frames ---------------- */
#define SYNC0 0xA5U
#define SYNC1 0x5AU
#define T_INFO   0x02U
#define T_TRACE  0x04U
#define T_EVENT  0x05U
#define T_RESULT 0x06U
#define T_SWAP   0x07U
#define T_ACK    0x08U
#define T_STATUS 0x09U
#define LEN_INFO 12U
#define LEN_TRACE 46U
#define LEN_EVENT 13U
#define LEN_RESULT 83U
#define LEN_SWAP 18U
#define LEN_ACK 6U
#define LEN_STATUS 35U

#define ACK_OK          0U
#define ACK_BAD_ARG     1U
#define ACK_BAD_CHECK   2U
#define ACK_TIMEOUT     3U
#define ACK_NOT_ALLOWED 4U
#define ACK_NO_BIT      5U
#define ACK_PCAP_ERR    6U
#define ACK_PCAP_DMA_TIMEOUT  7U
#define ACK_PCAP_DONE_TIMEOUT 8U

/* RESULT status bits */
#define ST_ACC_TIMEOUT  0x01U
#define ST_DROPPED_IN_W 0x02U
#define ST_SW_MISMATCH  0x04U
#define ST_NO_CLS_VLD   0x08U

/* ---------------- state ---------------- */
static XUartPs UartInst;
static XIicPs  IicInst;
static XGpio   GpioDecouple;
static XDcfg   DcfgInst;
static int     uart_ready = 0;
static int     iic_ready = 0;
static int     gpio_ready = 0;
static int     pcap_ready = 0;
static u8      imu_addr = IMU_ADDR_A;
static u8      who_am_i = 0;

static int16_t ring[RING][NCH];
static u8      ring_ok[RING];
static fir_state_t fir;
static iir_state_t iir;

static int   acq_on = 0, trace_on = 0, sw_on = 0;
static u8    filter_id = FILTER_IIR;
static u8    model = MODEL_CNN;
static u32   seq = 0;
static u32   since_reset = 0;
static XTime t_start = 0, next_tick = 0;
static u32   dropped_total = 0, i2c_errors = 0, pred_count = 0, replay_count = 0;
static u32   cont_hop = 0, next_cont = 0;
static int   trig_active = 0;
static u32   trig_seq0 = 0;
static u32   last_uart_ticks = 0;
static u32   cnn_bit_size = 0, snn_bit_size = 0;

static const XTime period = (XTime)(TIMER_HZ / FS_HZ);

/* ================================================================================ helpers */
static XTime now_ticks(void) { XTime t; XTime_GetTime(&t); return t; }
static u32 t_us_now(void) { return (u32)(((now_ticks() - t_start) * 1000000ULL) / TIMER_HZ); }

static void uart_send_exact(const u8 *buf, u32 len)
{
    if (!uart_ready || len == 0U) return;
    u32 sent = 0;
    XTime t0 = now_ticks();
    const XTime max_wait = (XTime)(TIMER_HZ / 2ULL); /* 500 ms guard against stuck TX */
    while (sent < len) {
        u32 n = XUartPs_Send(&UartInst, (u8 *)(buf + sent), len - sent);
        if (n > 0U) {
            sent += n;
            t0 = now_ticks();
        } else if ((now_ticks() - t0) > max_wait) {
            break;
        }
    }
}

static int uart_try_recv(u8 *c)
{
    if (!uart_ready) return 0;
    return (XUartPs_Recv(&UartInst, c, 1) == 1) ? 1 : 0;
}

static int uart_recv_timeout(u8 *buf, u32 len, u32 timeout_ms)
{
    if (!uart_ready) return XST_FAILURE;
    u32 got = 0;
    XTime last = now_ticks();
    const XTime limit = (XTime)(TIMER_HZ / 1000ULL) * timeout_ms;
    while (got < len) {
        u32 n = XUartPs_Recv(&UartInst, buf + got, len - got);
        if (n > 0U) {
            got += n;
            last = now_ticks();
        } else if ((now_ticks() - last) > limit) {
            return XST_FAILURE;
        }
    }
    return XST_SUCCESS;
}

static void uart_print(const char *s)
{
    if (s != NULL) uart_send_exact((const u8 *)s, (u32)strlen(s));
}

static void diag_print(const char *s)
{
#if BOOT_DIAG_PRINTS
    uart_print(s);
#else
    (void)s;
#endif
}

static void put_u16(u8 *p, u16 v) { p[0] = (u8)v; p[1] = (u8)(v >> 8); }
static void put_u32(u8 *p, u32 v) { p[0] = (u8)v; p[1] = (u8)(v >> 8); p[2] = (u8)(v >> 16); p[3] = (u8)(v >> 24); }
static u16 get_u16(const u8 *p) { return (u16)(p[0] | (p[1] << 8)); }
static u32 get_u32(const u8 *p) { return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24); }

static void send_frame(u8 *f, u32 len, u8 type)
{
    u32 s = 0;
    f[0] = SYNC0; f[1] = SYNC1; f[2] = type;
    for (u32 i = 2; i < len - 1; i++) s += f[i];
    f[len - 1] = (u8)s;
    uart_send_exact(f, len);
}

static void send_ack(u8 cmd, u8 code)
{
    u8 f[LEN_ACK];
    f[3] = cmd; f[4] = code;
    send_frame(f, LEN_ACK, T_ACK);
}

static void send_info(void)
{
    u8 f[LEN_INFO];
    f[3] = who_am_i;
    put_u16(&f[4], (u16)FS_HZ);
    f[6] = (u8)ACCEL_RANGE_G;
    put_u16(&f[7], (u16)GYRO_RANGE_DPS);
    f[9] = (u8)ODR_CODE;
    f[10] = 0;
    send_frame(f, LEN_INFO, T_INFO);
}

static void send_status(void)
{
    u8 f[LEN_STATUS];
    f[3] = (u8)acq_on; f[4] = (u8)trace_on; f[5] = filter_id; f[6] = model;
    put_u16(&f[7], (u16)cont_hop);
    f[9] = (u8)sw_on;
    put_u32(&f[10], seq);
    put_u32(&f[14], dropped_total);
    put_u32(&f[18], i2c_errors);
    put_u32(&f[22], pred_count);
    put_u32(&f[26], cnn_bit_size);
    put_u32(&f[30], snn_bit_size);
    send_frame(f, LEN_STATUS, T_STATUS);
}

static void send_event(u8 kind, u32 s)
{
    u8 f[LEN_EVENT];
    f[3] = kind;
    put_u32(&f[4], s);
    put_u32(&f[8], t_us_now());
    send_frame(f, LEN_EVENT, T_EVENT);
}

static int uart_setup(void)
{
    XUartPs_Config *ucfg = XUartPs_LookupConfig(UART_CONFIG_ID);
    if (ucfg == NULL) return XST_FAILURE;
    if (XUartPs_CfgInitialize(&UartInst, ucfg, ucfg->BaseAddress) != XST_SUCCESS) return XST_FAILURE;
    if (XUartPs_SetBaudRate(&UartInst, UART_BAUD) != XST_SUCCESS) return XST_FAILURE;
    uart_ready = 1;
    return XST_SUCCESS;
}

/* ================================================================================ IMU (I2C) */
static void iic_recover(void)
{
    if (!iic_ready) return;
    XIicPs_Reset(&IicInst);
    XIicPs_SetSClk(&IicInst, IIC_SCLK_HZ);
}

static int iic_wait_idle(void)
{
    XTime t0 = now_ticks();
    while (XIicPs_BusIsBusy(&IicInst)) {
        if (now_ticks() - t0 > (XTime)(TIMER_HZ / 200ULL)) {
            iic_recover();
            return XST_FAILURE;
        }
    }
    return XST_SUCCESS;
}

static int imu_write_reg(u8 reg, u8 val)
{
    if (!iic_ready) return XST_FAILURE;
    u8 buf[2] = { reg, val };
    int st = XIicPs_MasterSendPolled(&IicInst, buf, 2, imu_addr);
    if (iic_wait_idle() != XST_SUCCESS) return XST_FAILURE;
    return st;
}

static int imu_read_regs(u8 reg, u8 *dst, u32 len)
{
    if (!iic_ready) return XST_FAILURE;
    int st = XIicPs_MasterSendPolled(&IicInst, &reg, 1, imu_addr);
    if (iic_wait_idle() != XST_SUCCESS || st != XST_SUCCESS) return XST_FAILURE;
    st = XIicPs_MasterRecvPolled(&IicInst, dst, (s32)len, imu_addr);
    if (iic_wait_idle() != XST_SUCCESS) return XST_FAILURE;
    return st;
}

static void delay_ms(u32 ms)
{
    XTime t0 = now_ticks();
    while (now_ticks() - t0 < (XTime)(TIMER_HZ / 1000ULL) * ms) { }
}

static int iic_setup(void)
{
    XIicPs_Config *icfg = XIicPs_LookupConfig(IIC_BASE);
    if (icfg == NULL) return XST_FAILURE;
    if (XIicPs_CfgInitialize(&IicInst, icfg, icfg->BaseAddress) != XST_SUCCESS) return XST_FAILURE;
    XIicPs_SetSClk(&IicInst, IIC_SCLK_HZ);
    iic_ready = 1;
    return XST_SUCCESS;
}

static int imu_init(void)
{
    if (!iic_ready) return XST_FAILURE;
    int st = 0;
    who_am_i = 0;
    imu_addr = IMU_ADDR_A;
    if (imu_read_regs(REG_WHO_AM_I, &who_am_i, 1) != XST_SUCCESS || who_am_i != IMU_WHO_AM_I_VALUE) {
        imu_addr = IMU_ADDR_B;
        who_am_i = 0;
        if (imu_read_regs(REG_WHO_AM_I, &who_am_i, 1) != XST_SUCCESS) {
            who_am_i = 0;
            imu_addr = IMU_ADDR_A;
            return XST_FAILURE;
        }
    }
    st |= imu_write_reg(REG_CTRL3_C, 0x01U);
    delay_ms(20);
    st |= imu_write_reg(REG_CTRL3_C, 0x44U);
    st |= imu_write_reg(REG_CTRL1_XL, CTRL1_XL_VALUE);
    st |= imu_write_reg(REG_CTRL2_G, CTRL2_G_VALUE);
    delay_ms(100);
    return (st == XST_SUCCESS) ? XST_SUCCESS : XST_FAILURE;
}

static int imu_read_sample(int16_t out[NCH])
{
    u8 r[12];
    if (imu_read_regs(REG_OUTX_L_G, r, 12) != XST_SUCCESS) return XST_FAILURE;
    out[3] = (int16_t)((r[1] << 8) | r[0]);
    out[4] = (int16_t)((r[3] << 8) | r[2]);
    out[5] = (int16_t)((r[5] << 8) | r[4]);
    out[0] = (int16_t)((r[7] << 8) | r[6]);
    out[1] = (int16_t)((r[9] << 8) | r[8]);
    out[2] = (int16_t)((r[11] << 8) | r[10]);
    return XST_SUCCESS;
}

static void i2c_diagnostics(void)
{
    char line[64];
    uart_print("\r\n--- I2C diagnostics ---\r\n");
    u8 saved = imu_addr;
    const u8 addrs[2] = { IMU_ADDR_A, IMU_ADDR_B };
    for (int i = 0; i < 2; i++) {
        u8 w = 0;
        imu_addr = addrs[i];
        int st = imu_read_regs(REG_WHO_AM_I, &w, 1);
        snprintf(line, sizeof(line), "WHO_AM_I @0x%02X: %s 0x%02X\r\n",
                 addrs[i], st == XST_SUCCESS ? "" : "no answer", w);
        uart_print(line);
    }
    imu_addr = saved;
}

/* ================================================================================ filters */
static void filters_reset(void) { fir_init(&fir); iir_init(&iir); since_reset = 0; }

/* ================================================================================ accelerator */
static u8 accel_run(const int16_t x[WIN_T][NCH], int32_t logits[5], int32_t *cls, int32_t spikes[3],
                    u32 *t_xfer, u32 *t_infer, u32 *t_read)
{
    u8 status = 0;
    const int16_t *flat = &x[0][0];
    XTime t0 = now_ticks();
    for (u32 i = 0; i < WIN_T * NCH / 2U; i++) {
        u32 w = (u32)(u16)flat[2U * i] | ((u32)(u16)flat[2U * i + 1U] << 16);
        Xil_Out32(ACCEL_BASE + ACC_X_IN + 4U * i, w);
    }
    XTime t1 = now_ticks();
    (void)Xil_In32(ACCEL_BASE + ACC_AP_CTRL);
    Xil_Out32(ACCEL_BASE + ACC_AP_CTRL, 0x1U);
    while ((Xil_In32(ACCEL_BASE + ACC_AP_CTRL) & 0x2U) == 0U) {
        if (now_ticks() - t1 > (XTime)ACC_TIMEOUT_TICKS) {
            status |= ST_ACC_TIMEOUT;
            break;
        }
    }
    XTime t2 = now_ticks();
    if ((Xil_In32(ACCEL_BASE + ACC_CLS_CTRL) & 0x1U) == 0U) status |= ST_NO_CLS_VLD;
    *cls = (int32_t)Xil_In32(ACCEL_BASE + ACC_CLS);
    for (u32 k = 0; k < 5U; k++) logits[k] = (int32_t)Xil_In32(ACCEL_BASE + ACC_LOGITS + 4U * k);
    for (u32 k = 0; k < 3U; k++) spikes[k] = (int32_t)Xil_In32(ACCEL_BASE + ACC_SPIKES + 4U * k);
    XTime t3 = now_ticks();
    *t_xfer = (u32)(t1 - t0);
    *t_infer = (u32)(t2 - t1);
    *t_read = (u32)(t3 - t2);
    return status;
}

/* ================================================================================ result */
static void classify_and_send(const int16_t x[WIN_T][NCH], u8 mode, u32 start_seq, u32 n_invalid, u32 t_build)
{
    int32_t logits[5], spikes[3], cls = -1;
    u32 t_xfer, t_infer, t_read, t_sw = 0;
    u8 status = accel_run(x, logits, &cls, spikes, &t_xfer, &t_infer, &t_read);
    if (n_invalid) status |= ST_DROPPED_IN_W;
    u8 sw_cls = 0xFFU;
    if (sw_on) {
        int32_t sl[5], ss[3], sc = -1;
        XTime s0 = now_ticks();
        if (model == MODEL_CNN) sw_cnn_infer(&x[0][0], sl, &sc, ss);
        else                    sw_snn_infer(&x[0][0], sl, &sc, ss);
        t_sw = (u32)(now_ticks() - s0);
        sw_cls = (u8)sc;
        if (sc != cls || memcmp(sl, logits, sizeof(sl)) != 0 || memcmp(ss, spikes, sizeof(ss)) != 0) {
            status |= ST_SW_MISMATCH;
        }
    }
    u8 f[LEN_RESULT];
    put_u32(&f[3], pred_count++);
    f[7] = model;
    f[8] = (mode == MODE_REPLAY) ? 0xFFU : filter_id;
    f[9] = mode;
    f[10] = (u8)cls;
    f[11] = sw_cls;
    f[12] = status;
    f[13] = (u8)(n_invalid > 255U ? 255U : n_invalid);
    put_u32(&f[14], start_seq);
    put_u32(&f[18], t_us_now());
    for (u32 k = 0; k < 5U; k++) put_u32(&f[22 + 4 * k], (u32)logits[k]);
    for (u32 k = 0; k < 3U; k++) put_u32(&f[42 + 4 * k], (u32)spikes[k]);
    put_u32(&f[54], t_build);
    put_u32(&f[58], t_xfer);
    put_u32(&f[62], t_infer);
    put_u32(&f[66], t_read);
    put_u32(&f[70], t_sw);
    put_u32(&f[74], last_uart_ticks);
    put_u32(&f[78], dropped_total);
    XTime u0 = now_ticks();
    send_frame(f, LEN_RESULT, T_RESULT);
    last_uart_ticks = (u32)(now_ticks() - u0);
}

static void run_window(u32 start_seq, u8 mode)
{
    static int16_t x[WIN_T][NCH];
    u32 n_invalid = 0;
    XTime t0 = now_ticks();
    for (u32 k = 0; k < WIN_T; k++) {
        u32 s = (start_seq + DECIM * k) & (RING - 1U);
        memcpy(x[k], ring[s], sizeof(x[k]));
        n_invalid += ring_ok[s] ? 0U : 1U;
    }
    u32 t_build = (u32)(now_ticks() - t0);
    classify_and_send(x, mode, start_seq, n_invalid, t_build);
}

/* ================================================================================ DFX */
static int gpio_setup(void)
{
    if (XGpio_Initialize(&GpioDecouple, GPIO_DECOUPLE_BASE) != XST_SUCCESS) return XST_FAILURE;
    XGpio_SetDataDirection(&GpioDecouple, 1, 0x0);
    XGpio_DiscreteWrite(&GpioDecouple, 1, 0);
    gpio_ready = 1;
    return XST_SUCCESS;
}

static int pcap_init(void)
{
    XDcfg_Config *cfg = XDcfg_LookupConfig(DEVCFG_BASE);
    if (!cfg) return XST_FAILURE;
    if (XDcfg_CfgInitialize(&DcfgInst, cfg, cfg->BaseAddr) != XST_SUCCESS) return XST_FAILURE;
    XDcfg_SetControlRegister(&DcfgInst, XDCFG_CTRL_PCAP_MODE_MASK | XDCFG_CTRL_PCAP_PR_MASK);
    pcap_ready = 1;
    return XST_SUCCESS;
}

static void swap_model(u8 target)
{
    u8 f[LEN_SWAP];
    u32 size = (target == MODEL_CNN) ? cnn_bit_size : snn_bit_size;
    UINTPTR addr = (target == MODEL_CNN) ? CNN_BIT_ADDR : SNN_BIT_ADDR;
    u8 st = ACK_OK;
    u32 ticks = 0, dropped_before = dropped_total;

    if (target > MODEL_SNN) {
        st = ACK_BAD_ARG;
    } else if (target == model) {
        st = ACK_OK;
    } else if (size == 0U || !pcap_ready || !gpio_ready) {
        st = ACK_NO_BIT;
    } else {
        const XTime pcap_timeout = (XTime)(TIMER_HZ * 3ULL);
        XTime t0 = now_ticks();
        XGpio_DiscreteWrite(&GpioDecouple, 1, 1);
        XDcfg_IntrClear(&DcfgInst, XDCFG_IXR_DMA_DONE_MASK | XDCFG_IXR_D_P_DONE_MASK);

        int r = XDcfg_Transfer(&DcfgInst, (u8 *)addr, size / 4U,
                               (u8 *)XDCFG_DMA_INVALID_ADDRESS, 0,
                               XDCFG_NON_SECURE_PCAP_WRITE);

        if (r != XST_SUCCESS) {
            st = ACK_PCAP_ERR;
        } else {
            XTime wait_start = now_ticks();

            while ((XDcfg_IntrGetStatus(&DcfgInst) & XDCFG_IXR_DMA_DONE_MASK) == 0U) {
                if (now_ticks() - wait_start >= pcap_timeout) {
                    st = ACK_PCAP_DMA_TIMEOUT;
                    break;
                }
            }

            if (st == ACK_OK) {
                wait_start = now_ticks();
                while ((XDcfg_IntrGetStatus(&DcfgInst) & XDCFG_IXR_D_P_DONE_MASK) == 0U) {
                    if (now_ticks() - wait_start >= pcap_timeout) {
                        st = ACK_PCAP_DONE_TIMEOUT;
                        break;
                    }
                }
            }
        }

        ticks = (u32)(now_ticks() - t0);

        if (st == ACK_OK) {
            XGpio_DiscreteWrite(&GpioDecouple, 1, 0);
            model = target;

            if (acq_on) {
                XTime n = now_ticks();
                while (n >= next_tick + period) {
                    next_tick += period;
                    dropped_total++;
                    ring_ok[seq & (RING - 1U)] = 0;
                    seq++;
                }
            }
        }
    }

    f[3] = target;
    f[4] = st;
    put_u32(&f[5], ticks);
    put_u32(&f[9], size);
    put_u32(&f[13], dropped_total - dropped_before);
    send_frame(f, LEN_SWAP, T_SWAP);
}

/* ================================================================================ commands */
static void handle_command(u8 c)
{
    u8 p[8];
    switch (c) {
    case 'P':
        if (who_am_i != IMU_WHO_AM_I_VALUE) (void)imu_init();
        send_info();
        send_status();
        break;
    case 'I':
        send_status();
        break;
    case 'D':
        if (!acq_on) i2c_diagnostics();
        break;
    case 'S':
        filters_reset();
        memset(ring_ok, 0, sizeof(ring_ok));
        seq = 0; dropped_total = 0; i2c_errors = 0; pred_count = 0;
        trig_active = 0; next_cont = 0;
        t_start = now_ticks();
        next_tick = t_start + period;
        acq_on = 1;
        send_ack(c, ACK_OK);
        break;
    case 'X':
        acq_on = 0; trig_active = 0;
        send_ack(c, ACK_OK);
        break;
    case 'T':
        if (uart_recv_timeout(p, 1, 100) != XST_SUCCESS) { send_ack(c, ACK_TIMEOUT); break; }
        trace_on = p[0] ? 1 : 0;
        send_ack(c, ACK_OK);
        break;
    case 'W':
        if (uart_recv_timeout(p, 1, 100) != XST_SUCCESS) { send_ack(c, ACK_TIMEOUT); break; }
        sw_on = p[0] ? 1 : 0;
        send_ack(c, ACK_OK);
        break;
    case 'F':
        if (uart_recv_timeout(p, 1, 100) != XST_SUCCESS) { send_ack(c, ACK_TIMEOUT); break; }
        if (p[0] > FILTER_IIR) { send_ack(c, ACK_BAD_ARG); break; }
        filter_id = p[0];
        filters_reset();
        trig_active = 0;
        send_ack(c, ACK_OK);
        break;
    case 'G':
        if (!acq_on || trig_active) { send_ack(c, ACK_NOT_ALLOWED); break; }
        trig_active = 1;
        trig_seq0 = seq;
        send_ack(c, ACK_OK);
        break;
    case 'C':
        if (uart_recv_timeout(p, 2, 100) != XST_SUCCESS) { send_ack(c, ACK_TIMEOUT); break; }
        cont_hop = get_u16(p);
        next_cont = seq + cont_hop;
        send_ack(c, ACK_OK);
        break;
    case 'M':
        if (uart_recv_timeout(p, 1, 100) != XST_SUCCESS) { send_ack(c, ACK_TIMEOUT); break; }
        swap_model(p[0]);
        break;
    case 'B': {
        if (uart_recv_timeout(p, 5, 200) != XST_SUCCESS) { send_ack(c, ACK_TIMEOUT); break; }
        u8 m = p[0];
        u32 len = get_u32(&p[1]);
        if (m > MODEL_SNN || len == 0U || len > MAX_BIT_SIZE || (len & 3U)) { send_ack(c, ACK_BAD_ARG); break; }
        acq_on = 0; trig_active = 0;
        UINTPTR dst = (m == MODEL_CNN) ? CNN_BIT_ADDR : SNN_BIT_ADDR;
        if (uart_recv_timeout((u8 *)dst, len, 2000) != XST_SUCCESS) { send_ack(c, ACK_TIMEOUT); break; }
        Xil_DCacheFlushRange(dst, len);
        if (m == MODEL_CNN) cnn_bit_size = len; else snn_bit_size = len;
        send_ack(c, ACK_OK);
        break;
    }
    case 'R': {
        static u8 buf[WIN_T * NCH * 2U + 1U];
        static int16_t x[WIN_T][NCH];
        if (uart_recv_timeout(buf, sizeof(buf), 2000) != XST_SUCCESS) { send_ack(c, ACK_TIMEOUT); break; }
        u32 s = 0;
        for (u32 i = 0; i < WIN_T * NCH * 2U; i++) s += buf[i];
        if ((u8)s != buf[WIN_T * NCH * 2U]) { send_ack(c, ACK_BAD_CHECK); break; }
        for (u32 i = 0; i < WIN_T * NCH; i++) (&x[0][0])[i] = (int16_t)get_u16(&buf[2U * i]);
        classify_and_send(x, MODE_REPLAY, replay_count++, 0, 0);
        break;
    }
    case 'K': {
        if (uart_recv_timeout(p, 2, 100) != XST_SUCCESS) { send_ack(c, ACK_TIMEOUT); break; }
        send_ack(c, ACK_OK);
        delay_ms(get_u16(p));
        break;
    }
    default:
        break;
    }
}

/* ================================================================================ acquisition */
static void acquire_one(void)
{
    XTime now = now_ticks();
    if (now < next_tick) return;
    u32 missed = 0;
    while (now >= next_tick + period) {
        next_tick += period;
        ring_ok[seq & (RING - 1U)] = 0;
        seq++; since_reset++;
        missed++;
    }
    next_tick += period;
    dropped_total += missed;

    int16_t raw[NCH], out[NCH];
    u8 flags = (u8)(missed > 127U ? 127U : missed);
    XTime t0 = now_ticks();
    int ok = (imu_read_sample(raw) == XST_SUCCESS);
    XTime t1 = now_ticks();
    if (!ok) { memset(raw, 0, sizeof(raw)); flags |= 0x80U; i2c_errors++; dropped_total++; }
    if (filter_id == FILTER_FIR)      fir_step(&fir, raw, out);
    else if (filter_id == FILTER_IIR) iir_step(&iir, raw, out);
    else                              memcpy(out, raw, sizeof(out));
    XTime t2 = now_ticks();

    u32 slot = seq & (RING - 1U);
    memcpy(ring[slot], out, sizeof(out));
    ring_ok[slot] = (u8)(ok && since_reset >= WARMUP);

    if (trace_on) {
        u8 f[LEN_TRACE];
        put_u32(&f[3], seq);
        put_u32(&f[7], (u32)(((now - t_start) * 1000000ULL) / TIMER_HZ));
        for (u32 i = 0; i < NCH; i++) { put_u16(&f[11 + 2 * i], (u16)raw[i]); put_u16(&f[23 + 2 * i], (u16)out[i]); }
        f[35] = filter_id;
        f[36] = flags;
        put_u32(&f[37], (u32)(t1 - t0));
        put_u32(&f[41], (u32)(t2 - t1));
        send_frame(f, LEN_TRACE, T_TRACE);
    }

    if (trig_active) {
        u32 d = seq - trig_seq0;
        if (d == 0U)                       send_event(3, seq);
        else if (d == COUNTDOWN_STEP)      send_event(2, seq);
        else if (d == 2U * COUNTDOWN_STEP) send_event(1, seq);
        else if (d == 3U * COUNTDOWN_STEP) send_event(0, seq);
        else if (d == 3U * COUNTDOWN_STEP + WIN_100HZ - 1U) {
            trig_active = 0;
            run_window(trig_seq0 + 3U * COUNTDOWN_STEP, MODE_TRIGGER);
        }
    }

    if (cont_hop && seq >= next_cont && since_reset >= WARMUP + WIN_100HZ - 1U) {
        next_cont = seq + cont_hop;
        run_window(seq + 1U - WIN_100HZ, MODE_CONTINUOUS);
    }
    seq++;
    since_reset++;
}

/* ================================================================================ main */
int main(void)
{
    if (uart_setup() == XST_SUCCESS) {
        diag_print("uart ok\r\n");
    }

    if (iic_setup() == XST_SUCCESS) diag_print("iic ok\r\n");
    else                            diag_print("err: iic\r\n");

    if (gpio_setup() == XST_SUCCESS) diag_print("gpio ok\r\n");
    else                             diag_print("err: gpio\r\n");

    if (pcap_init() == XST_SUCCESS) diag_print("pcap ok\r\n");
    else                            diag_print("err: pcap\r\n");

    if (imu_init() == XST_SUCCESS) diag_print("imu ok\r\n");
    else                           diag_print("err: imu\r\n");

    filters_reset();
    diag_print("filters ok\r\n");

    diag_print("main loop ready\r\n");

    while (1) {
        u8 c;
        if (uart_try_recv(&c)) handle_command(c);
        if (acq_on) acquire_one();
    }
    return 0;
}