/*
 * main.c — ZYNQ PS+PL+DFX firmware (tudo em um arquivo) para Hand-Gesture Recognition (CNN & SNN).
 *
 * Arquivos necessários no projeto:
 *   main.c, gesture_filters.c (+ .h), filter_coeffs.h, partial_bitstreams.S (+ cnn_partial.bin, snn_partial.bin), platform.c
 *
 * Comandos UART (115200 baud, 1 byte ASCII):
 *   'P'  Ping -> frame INFO (0x02)
 *   'D'  Diagnóstico I2C em texto
 *   'H'  Ajuda e estado atual em texto
 *   '0' / '1' / '2'  Seleciona filtro: RAW / FIR / IIR (padrão IIR)
 *   'C' / 'N'        DFX: troca partição PL para CNN ('C') ou SNN ('N') -> frame DFX (0x05)
 *   'S'  Inicia inferência ao vivo (frames PRED 0x04 a cada 0.5 s)
 *   'F'  Inicia streaming dos filtros (frames FILT 0x03 a 100 Hz)
 *   'T'  Dispara inferência imediata na janela atual
 *   'R'  Replay determinístico: recebe 1800 bytes (900 x int16) -> roda na PL -> frame PRED (0x04)
 *   'X'  Para o streaming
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
#include "xiltimer.h"
#include "xdevcfg.h"
#include "xgpio.h"
#include "gesture_filters.h"

/* ---------------- Periféricos & Endereços ---------------- */
#define UART_BASE_ADDR          XPAR_XUARTPS_0_BASEADDR
#define IIC_BASE_ADDR           XPAR_XIICPS_0_BASEADDR
#define DEVCFG_BASEADDR         XPAR_XDEVCFG_0_BASEADDR
#define GPIO_DECOUPLE_BASEADDR  XPAR_AXI_GPIO_0_BASEADDR
#define ACCEL_BASEADDR          XPAR_RP_ACCEL_CNN_ACCEL_0_BASEADDR

#define UART_BAUD_RATE          115200U
#define IIC_SCLK_HZ             100000U

#ifndef COUNTS_PER_SECOND
#define COUNTS_PER_SECOND       90000000ULL
#endif
#define TIMER_HZ                ((unsigned long long)(COUNTS_PER_SECOND))

/* ---------------- Amostragem & Janela ---------------- */
#define FS_HZ                   100U
#define WARMUP_SAMPLES          50U     /* 0.5 s de descarte inicial dos filtros */
#define DECIM_FACTOR            2U      /* 100 Hz -> 50 Hz */
#define PRED_STRIDE_50HZ        25U     /* predição a cada 0.5 s */

#define ACCEL_T                 150U
#define ACCEL_CIN               6U
#define ACCEL_WIN_LEN           (ACCEL_T * ACCEL_CIN)   /* 900 int16 */
#define ACCEL_NCLS              5U

/* ---------------- Registradores do Acelerador (xgesture_accel_hw.h) ---------------- */
#define REG_AP_CTRL             0x000U
#define REG_CLS_DATA            0x010U
#define REG_LOGITS_BASE         0x020U
#define REG_SPIKES_BASE         0x040U
#define REG_X_IN_BASE           0x800U
#define AP_START_MASK           0x01U
#define AP_DONE_MASK            0x02U
#define AP_IDLE_MASK            0x04U

/* ---------------- LSM6DSO32 ---------------- */
#define IMU_ADDR_A              0x6AU
#define IMU_ADDR_B              0x6BU
#define IMU_WHO_AM_I_VALUE      0x6CU
#define REG_WHO_AM_I            0x0FU
#define REG_CTRL1_XL            0x10U
#define REG_CTRL2_G             0x11U
#define REG_CTRL3_C             0x12U
#define REG_OUTX_L_G            0x22U

#define ODR_CODE                0x5U    /* 208 Hz */
#define ACCEL_RANGE_G           4U
#define CTRL1_XL_VALUE          ((ODR_CODE << 4) | (0x0U << 2))
#define GYRO_RANGE_DPS          500U
#define CTRL2_G_VALUE           ((ODR_CODE << 4) | (0x1U << 2))

/* ---------------- Protocolo UART ---------------- */
#define SYNC0                   0xA5U
#define SYNC1                   0x5AU
#define TYPE_INFO               0x02U
#define TYPE_FILT               0x03U
#define TYPE_PRED               0x04U
#define TYPE_DFX                0x05U

#define INFO_FRAME_LEN          12U
#define FILT_FRAME_LEN          57U
#define PRED_FRAME_LEN          68U
#define DFX_FRAME_LEN           16U
#define FLAG_I2C_ERROR          0x80U

typedef enum { FILT_RAW = 0, FILT_FIR = 1, FILT_IIR = 2 } filter_mode_t;
typedef enum { STREAM_OFF = 0, STREAM_PRED = 1, STREAM_FILT = 2 } stream_mode_t;
typedef enum { MODEL_CNN = 0, MODEL_SNN = 1 } dfx_model_t;

typedef struct {
    int32_t pred_class;
    int32_t logits[ACCEL_NCLS];
    int32_t spikes[3];
    u32     write_ticks;
    u32     infer_ticks;
    u32     read_ticks;
} accel_result_t;

extern const u8 cnn_partial_bin_start[];
extern const u8 cnn_partial_bin_end[];
extern const u8 snn_partial_bin_start[];
extern const u8 snn_partial_bin_end[];

static XUartPs     UartInst;
static XIicPs      IicInst;
static XDcfg       DcfgInst;
static XGpio       GpioDecouple;
static u8          imu_addr = IMU_ADDR_A;
static int         dfx_ready = 0;
static dfx_model_t active_model = MODEL_CNN;

/* ---------------- UART ---------------- */
static void uart_send_exact(const u8 *buf, u32 len)
{
    u32 sent = 0;
    while (sent < len) {
        sent += XUartPs_Send(&UartInst, (u8 *)(buf + sent), len - sent);
    }
}

static int uart_try_recv(u8 *c)
{
    return (XUartPs_Recv(&UartInst, c, 1) == 1) ? 1 : 0;
}

static int uart_recv_exact(u8 *buf, u32 len, u32 timeout_ms)
{
    XTime t0, now;
    XTime_GetTime(&t0);
    const XTime limit = (XTime)(TIMER_HZ / 1000ULL) * timeout_ms;
    u32 got = 0;
    while (got < len) {
        got += XUartPs_Recv(&UartInst, buf + got, len - got);
        if (got < len) {
            XTime_GetTime(&now);
            if ((now - t0) > limit) return XST_FAILURE;
        }
    }
    return XST_SUCCESS;
}

static void uart_print(const char *txt) { uart_send_exact((const u8 *)txt, (u32)strlen(txt)); }

static void print_hex8(u8 v)
{
    const char h[] = "0123456789ABCDEF";
    char t[3] = { h[v >> 4], h[v & 0xF], 0 };
    uart_print(t);
}

/* ---------------- I2C / IMU ---------------- */
static void iic_recover(void)
{
    XIicPs_Reset(&IicInst);
    XIicPs_SetSClk(&IicInst, IIC_SCLK_HZ);
}

static int iic_wait_idle(void)
{
    XTime t0, t;
    XTime_GetTime(&t0);
    while (XIicPs_BusIsBusy(&IicInst)) {
        XTime_GetTime(&t);
        if ((t - t0) > (XTime)(TIMER_HZ / 200ULL)) {
            iic_recover();
            return XST_FAILURE;
        }
    }
    return XST_SUCCESS;
}

static int imu_write_reg(u8 reg, u8 val)
{
    u8 buf[2] = { reg, val };
    int st = XIicPs_MasterSendPolled(&IicInst, buf, 2, imu_addr);
    if (iic_wait_idle() != XST_SUCCESS) return XST_FAILURE;
    return st;
}

static int imu_read_regs(u8 reg, u8 *dst, u32 len)
{
    int st = XIicPs_MasterSendPolled(&IicInst, &reg, 1, imu_addr);
    if (iic_wait_idle() != XST_SUCCESS || st != XST_SUCCESS) return XST_FAILURE;
    st = XIicPs_MasterRecvPolled(&IicInst, dst, len, imu_addr);
    if (iic_wait_idle() != XST_SUCCESS) return XST_FAILURE;
    return st;
}

static void delay_ms(u32 ms)
{
    XTime t0, t;
    XTime_GetTime(&t0);
    do { XTime_GetTime(&t); } while ((t - t0) < (XTime)(TIMER_HZ / 1000ULL) * ms);
}

static int imu_init(u8 *who_am_i)
{
    int st = 0;
    *who_am_i = 0;
    imu_addr = IMU_ADDR_A;
    if (imu_read_regs(REG_WHO_AM_I, who_am_i, 1) != XST_SUCCESS || *who_am_i != IMU_WHO_AM_I_VALUE) {
        imu_addr = IMU_ADDR_B;
        *who_am_i = 0;
        if (imu_read_regs(REG_WHO_AM_I, who_am_i, 1) != XST_SUCCESS) {
            *who_am_i = 0;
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

static int imu_read_sample(s16 out[6])
{
    u8 raw[12];
    if (imu_read_regs(REG_OUTX_L_G, raw, 12) != XST_SUCCESS) return XST_FAILURE;
    out[3] = (s16)((raw[1]  << 8) | raw[0]);
    out[4] = (s16)((raw[3]  << 8) | raw[2]);
    out[5] = (s16)((raw[5]  << 8) | raw[4]);
    out[0] = (s16)((raw[7]  << 8) | raw[6]);
    out[1] = (s16)((raw[9]  << 8) | raw[8]);
    out[2] = (s16)((raw[11] << 8) | raw[10]);
    return XST_SUCCESS;
}

/* ---------------- Acelerador PL (CNN / SNN) ---------------- */
static int accel_is_idle(void)
{
    return ((Xil_In32(ACCEL_BASEADDR + REG_AP_CTRL) & AP_IDLE_MASK) != 0U) ? 1 : 0;
}

static int accel_run(const int16_t x_in[ACCEL_WIN_LEN], accel_result_t *res)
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
    const XTime timeout = (XTime)(TIMER_HZ / 10ULL);
    while ((Xil_In32(ACCEL_BASEADDR + REG_AP_CTRL) & AP_DONE_MASK) == 0U) {
        XTime now;
        XTime_GetTime(&now);
        if ((now - t1) > timeout) return XST_FAILURE;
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

/* ---------------- DFX (PCAP + Decoupler) ---------------- */
static int dfx_init(void)
{
    XGpio_Config *gcfg = XGpio_LookupConfig(GPIO_DECOUPLE_BASEADDR);
    if (!gcfg) return XST_FAILURE;
    if (XGpio_CfgInitialize(&GpioDecouple, gcfg, gcfg->BaseAddress) != XST_SUCCESS) return XST_FAILURE;
    XGpio_SetDataDirection(&GpioDecouple, 1U, 0x0U);
    XGpio_DiscreteWrite(&GpioDecouple, 1U, 0x0U);

    XDcfg_Config *dcfg = XDcfg_LookupConfig(DEVCFG_BASEADDR);
    if (!dcfg) return XST_FAILURE;
    if (XDcfg_CfgInitialize(&DcfgInst, dcfg, dcfg->BaseAddr) != XST_SUCCESS) return XST_FAILURE;

    XDcfg_SetLockRegister(&DcfgInst, XDCFG_UNLOCK_DATA);
    XDcfg_EnablePCAP(&DcfgInst);
    XDcfg_SelectPcapInterface(&DcfgInst);

    dfx_ready = 1;
    active_model = MODEL_CNN;
    return XST_SUCCESS;
}

static int dfx_switch_model(dfx_model_t target, u32 *reconfig_ticks, u32 *bitstream_bytes)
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
        if ((t_now - t_start) > (XTime)(TIMER_HZ / 10ULL)) break;
    }

    XGpio_DiscreteWrite(&GpioDecouple, 1U, 0x1U);
    Xil_DCacheFlushRange((UINTPTR)buf, len_bytes);
    XDcfg_IntrClear(&DcfgInst, XDCFG_IXR_DMA_DONE_MASK | XDCFG_IXR_D_P_DONE_MASK | XDCFG_IXR_ERROR_FLAGS_MASK);

    if (XDcfg_Transfer(&DcfgInst, (u8 *)buf, len_words, (u8 *)XDCFG_DMA_INVALID_ADDRESS, 0U,
                       XDCFG_NON_SECURE_PCAP_WRITE) != XST_SUCCESS) {
        XGpio_DiscreteWrite(&GpioDecouple, 1U, 0x0U);
        return XST_FAILURE;
    }

    const u32 done_mask = XDCFG_IXR_DMA_DONE_MASK | XDCFG_IXR_D_P_DONE_MASK;
    const XTime timeout = (XTime)(TIMER_HZ * 2ULL);
    while (1) {
        u32 isr = XDcfg_IntrGetStatus(&DcfgInst);
        if ((isr & XDCFG_IXR_ERROR_FLAGS_MASK) != 0U) {
            XGpio_DiscreteWrite(&GpioDecouple, 1U, 0x0U);
            return XST_FAILURE;
        }
        if ((isr & done_mask) == done_mask) break;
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

/* ---------------- Frames UART ---------------- */
static u8 checksum(const u8 *buf, u32 from, u32 to_inclusive)
{
    u32 s = 0;
    for (u32 i = from; i <= to_inclusive; i++) s += buf[i];
    return (u8)(s & 0xFFU);
}

static void put_u32(u8 *p, u32 v) { p[0] = v; p[1] = v >> 8; p[2] = v >> 16; p[3] = v >> 24; }
static void put_u16(u8 *p, u16 v) { p[0] = v; p[1] = v >> 8; }

static void send_info(u8 who_am_i, filter_mode_t fmode)
{
    u8 f[INFO_FRAME_LEN];
    f[0] = SYNC0; f[1] = SYNC1; f[2] = TYPE_INFO;
    f[3] = who_am_i;
    put_u16(&f[4], (u16)FS_HZ);
    f[6] = (u8)ACCEL_RANGE_G;
    put_u16(&f[7], (u16)GYRO_RANGE_DPS);
    f[9] = (u8)ODR_CODE;
    f[10] = (u8)(((u8)active_model << 4) | ((u8)fmode & 0x0FU));
    f[11] = checksum(f, 2, 10);
    uart_send_exact(f, INFO_FRAME_LEN);
}

static void send_filt(u32 seq, u32 t_us, const s16 raw[6], const int16_t fir[6], const int16_t iir[6],
                      u32 fir_ticks, u32 iir_ticks, u8 flags)
{
    u8 f[FILT_FRAME_LEN];
    f[0] = SYNC0; f[1] = SYNC1; f[2] = TYPE_FILT;
    put_u32(&f[3], seq);
    put_u32(&f[7], t_us);
    for (u32 i = 0; i < 6U; i++) {
        put_u16(&f[11 + 2U * i], (u16)raw[i]);
        put_u16(&f[23 + 2U * i], (u16)fir[i]);
        put_u16(&f[35 + 2U * i], (u16)iir[i]);
    }
    put_u32(&f[47], fir_ticks);
    put_u32(&f[51], iir_ticks);
    f[55] = flags;
    f[56] = checksum(f, 2, 55);
    uart_send_exact(f, FILT_FRAME_LEN);
}

static u32 send_pred(u32 seq, u32 t_us, dfx_model_t model, filter_mode_t fmode,
                     const accel_result_t *res, u32 filt_ticks, u32 prev_uart_ticks, u8 flags)
{
    u8 f[PRED_FRAME_LEN];
    f[0] = SYNC0; f[1] = SYNC1; f[2] = TYPE_PRED;
    put_u32(&f[3], seq);
    put_u32(&f[7], t_us);
    f[11] = (u8)model;
    f[12] = (u8)fmode;
    f[13] = (u8)res->pred_class;
    for (u32 k = 0; k < ACCEL_NCLS; k++) put_u32(&f[14 + 4U * k], (u32)res->logits[k]);
    for (u32 s = 0; s < 3U; s++) put_u32(&f[34 + 4U * s], (u32)res->spikes[s]);
    put_u32(&f[46], filt_ticks);
    put_u32(&f[50], res->write_ticks);
    put_u32(&f[54], res->infer_ticks);
    put_u32(&f[58], res->read_ticks);
    put_u32(&f[62], prev_uart_ticks);
    f[66] = flags;
    f[67] = checksum(f, 2, 66);

    XTime tu0, tu1;
    XTime_GetTime(&tu0);
    uart_send_exact(f, PRED_FRAME_LEN);
    XTime_GetTime(&tu1);
    return (u32)(tu1 - tu0);
}

static void send_dfx_status(dfx_model_t model, u8 ok, u32 reconfig_ticks, u32 bit_bytes)
{
    u8 f[DFX_FRAME_LEN];
    f[0] = SYNC0; f[1] = SYNC1; f[2] = TYPE_DFX;
    f[3] = (u8)model;
    f[4] = ok;
    f[5] = 0;
    f[6] = 0;
    put_u32(&f[7], reconfig_ticks);
    put_u32(&f[11], bit_bytes);
    f[15] = checksum(f, 2, 14);
    uart_send_exact(f, DFX_FRAME_LEN);
}

static void i2c_diagnostics(void)
{
    uart_print("\r\n--- I2C diagnostics ---\r\nDevices that answer:");
    int found = 0;
    for (u8 a = 0x08; a < 0x78; a++) {
        u8 dummy, reg = REG_WHO_AM_I;
        int ok = (XIicPs_MasterSendPolled(&IicInst, &reg, 1, a) == XST_SUCCESS);
        (void)iic_wait_idle();
        if (ok && XIicPs_MasterRecvPolled(&IicInst, &dummy, 1, a) == XST_SUCCESS) {
            uart_print(" 0x"); print_hex8(a);
            found++;
        }
        (void)iic_wait_idle();
        iic_recover();
    }
    if (!found) uart_print(" none");

    u8 saved = imu_addr;
    const u8 addrs[2] = { IMU_ADDR_A, IMU_ADDR_B };
    for (int i = 0; i < 2; i++) {
        u8 w = 0;
        imu_addr = addrs[i];
        int st = imu_read_regs(REG_WHO_AM_I, &w, 1);
        uart_print("\r\nWHO_AM_I @0x"); print_hex8(addrs[i]); uart_print(": ");
        if (st == XST_SUCCESS) {
            uart_print("0x"); print_hex8(w);
            uart_print(w == IMU_WHO_AM_I_VALUE ? " (LSM6DSO32 OK)" : " (unexpected)");
        } else {
            uart_print("no answer");
        }
    }
    imu_addr = saved;
    uart_print("\r\n-----------------------\r\n");
}

static void print_help(filter_mode_t fmode)
{
    const char *fstr = (fmode == FILT_RAW) ? "RAW" : (fmode == FILT_FIR ? "FIR" : "IIR");
    const char *mstr = (active_model == MODEL_CNN) ? "CNN" : "SNN";
    char msg[256];
    snprintf(msg, sizeof(msg),
             "\r\n[ZYNQ Gesture] Model=%s Filter=%s DFX=%s\r\n"
             "Cmds: P=Info D=I2C A=AccelTest 0=RAW 1=FIR 2=IIR C=DFX->CNN N=DFX->SNN S=Predict F=FiltStream T=Trig R=Replay X=Stop\r\n",
             mstr, fstr, dfx_ready ? "OK" : "ERR");
    uart_print(msg);
}

/* ---------------- Buffer de janela (150 x 6 @ 50 Hz) ---------------- */
static int16_t ring_win[ACCEL_T][ACCEL_CIN];
static int16_t linear_win[ACCEL_WIN_LEN];

static void linearize_window(u32 head_idx)
{
    for (u32 t = 0; t < ACCEL_T; t++) {
        u32 src = (head_idx + t) % ACCEL_T;
        for (u32 c = 0; c < ACCEL_CIN; c++) {
            linear_win[t * ACCEL_CIN + c] = ring_win[src][c];
        }
    }
}

/* ---------------- Main ---------------- */
int main(void)
{
    XUartPs_Config *ucfg = XUartPs_LookupConfig(UART_BASE_ADDR);
    XUartPs_CfgInitialize(&UartInst, ucfg, ucfg->BaseAddress);
    XUartPs_SetBaudRate(&UartInst, UART_BAUD_RATE);

    XIicPs_Config *icfg = XIicPs_LookupConfig(IIC_BASE_ADDR);
    XIicPs_CfgInitialize(&IicInst, icfg, icfg->BaseAddress);
    XIicPs_SetSClk(&IicInst, IIC_SCLK_HZ);

    (void)dfx_init();
    u8 who_am_i = 0;
    (void)imu_init(&who_am_i);

    static fir_state_t fir;
    static iir_state_t iir;
    fir_init(&fir);
    iir_init(&iir);

    filter_mode_t fmode = FILT_IIR;
    stream_mode_t smode = STREAM_OFF;

    const XTime period = (XTime)(TIMER_HZ / FS_HZ);
    XTime t_start = 0, next_tick = 0;
    u32 seq = 0, dec_count = 0, ring_head = 0, pred_stride_cnt = 0, prev_uart_ticks = 0;

    s16 sample[6];
    int16_t out_fir[6], out_iir[6];

    while (1) {
        u8 cmd;
        if (uart_try_recv(&cmd)) {
            if (cmd == 'D') {
                i2c_diagnostics();
            } else if (cmd == 'A') {
                char abuf[160];
                u32 gpio_val = XGpio_DiscreteRead(&GpioDecouple, 1U);
                u32 ctrl = Xil_In32(ACCEL_BASEADDR + REG_AP_CTRL);
                snprintf(abuf, sizeof(abuf), "\r\n[ACCEL] decouple=%lu AP_CTRL=0x%08lX\r\n",
                         (unsigned long)gpio_val, (unsigned long)ctrl);
                uart_print(abuf);
                memset(linear_win, 0, sizeof(linear_win));
                accel_result_t res;
                int st = accel_run(linear_win, &res);
                snprintf(abuf, sizeof(abuf), "[ACCEL] run=%s cls=%ld infer_ticks=%lu wr=%lu rd=%lu\r\n",
                         (st == XST_SUCCESS) ? "OK" : "TIMEOUT",
                         (long)res.pred_class, (unsigned long)res.infer_ticks,
                         (unsigned long)res.write_ticks, (unsigned long)res.read_ticks);
                uart_print(abuf);
            } else if (cmd == 'H') {
                print_help(fmode);
            } else if (cmd == 'P') {
                if (who_am_i != IMU_WHO_AM_I_VALUE) (void)imu_init(&who_am_i);
                send_info(who_am_i, fmode);
            } else if (cmd == '0' || cmd == '1' || cmd == '2') {
                fmode = (cmd == '0') ? FILT_RAW : (cmd == '1' ? FILT_FIR : FILT_IIR);
                fir_init(&fir);
                iir_init(&iir);
                dec_count = 0; ring_head = 0; pred_stride_cnt = 0;
            } else if (cmd == 'C' || cmd == 'N') {
                dfx_model_t tgt = (cmd == 'C') ? MODEL_CNN : MODEL_SNN;
                u32 rec_ticks = 0, bit_bytes = 0;
                int ok = (dfx_switch_model(tgt, &rec_ticks, &bit_bytes) == XST_SUCCESS) ? 1 : 0;
                fir_init(&fir);
                iir_init(&iir);
                seq = 0; dec_count = 0; ring_head = 0; pred_stride_cnt = 0;
                XTime_GetTime(&t_start);
                next_tick = t_start + period;
                send_dfx_status(active_model, (u8)ok, rec_ticks, bit_bytes);
            } else if (cmd == 'S' || cmd == 'F') {
                fir_init(&fir);
                iir_init(&iir);
                seq = 0; dec_count = 0; ring_head = 0; pred_stride_cnt = 0; prev_uart_ticks = 0;
                XTime_GetTime(&t_start);
                next_tick = t_start + period;
                smode = (cmd == 'S') ? STREAM_PRED : STREAM_FILT;
            } else if (cmd == 'X') {
                smode = STREAM_OFF;
            } else if (cmd == 'T') {
                if (dec_count >= ACCEL_T) {
                    linearize_window(ring_head);
                    accel_result_t res;
                    if (accel_run(linear_win, &res) == XST_SUCCESS) {
                        XTime now;
                        XTime_GetTime(&now);
                        u32 t_us = (u32)(((now - t_start) * 1000000ULL) / TIMER_HZ);
                        prev_uart_ticks = send_pred(seq, t_us, active_model, fmode,
                                                    &res, 0U, prev_uart_ticks, 0U);
                    }
                }
            } else if (cmd == 'R') {
                smode = STREAM_OFF;
                if (uart_recv_exact((u8 *)linear_win, ACCEL_WIN_LEN * 2U, 3000U) == XST_SUCCESS) {
                    accel_result_t res;
                    if (accel_run(linear_win, &res) == XST_SUCCESS) {
                        prev_uart_ticks = send_pred(seq++, 0U, active_model, fmode,
                                                    &res, 0U, prev_uart_ticks, 0U);
                    }
                }
            }
        }

        if (smode == STREAM_OFF) continue;

        XTime now;
        XTime_GetTime(&now);
        if (now < next_tick) continue;

        u32 missed = 0;
        while (now >= next_tick + period) {
            next_tick += period;
            missed++;
        }
        next_tick += period;

        u8 flags = (u8)((missed > 127U) ? 127U : missed);
        if (imu_read_sample(sample) != XST_SUCCESS) {
            memset(sample, 0, sizeof(sample));
            flags |= FLAG_I2C_ERROR;
        }

        u32 t_us = (u32)(((now - t_start) * 1000000ULL) / TIMER_HZ);

        if (smode == STREAM_FILT) {
            XTime t0, t1, t2;
            XTime_GetTime(&t0);
            fir_step(&fir, sample, out_fir);
            XTime_GetTime(&t1);
            iir_step(&iir, sample, out_iir);
            XTime_GetTime(&t2);
            send_filt(seq++, t_us, sample, out_fir, out_iir,
                      (u32)(t1 - t0), (u32)(t2 - t1), flags);
            continue;
        }

        XTime tf0, tf1;
        int16_t *chosen = sample;
        XTime_GetTime(&tf0);
        if (fmode == FILT_FIR) {
            fir_step(&fir, sample, out_fir);
            chosen = out_fir;
        } else if (fmode == FILT_IIR) {
            iir_step(&iir, sample, out_iir);
            chosen = out_iir;
        }
        XTime_GetTime(&tf1);
        u32 filt_ticks = (u32)(tf1 - tf0);

        u32 cur_seq = seq++;
        if (cur_seq < WARMUP_SAMPLES) continue;

        if ((cur_seq % DECIM_FACTOR) == 0U) {
            for (u32 c = 0; c < ACCEL_CIN; c++) {
                ring_win[ring_head][c] = chosen[c];
            }
            ring_head = (ring_head + 1U) % ACCEL_T;
            dec_count++;
            pred_stride_cnt++;

            if (dec_count >= ACCEL_T && pred_stride_cnt >= PRED_STRIDE_50HZ) {
                pred_stride_cnt = 0;
                linearize_window(ring_head);
                accel_result_t res;
                if (accel_run(linear_win, &res) == XST_SUCCESS) {
                    prev_uart_ticks = send_pred(cur_seq, t_us, active_model, fmode,
                                                &res, filt_ticks, prev_uart_ticks, flags);
                }
            }
        }
    }
    return 0;
}
