/*
 * imu_filters_main.c — Mini Project, step 2: IMU acquisition + FIR/IIR filters running on the PS.
 *
 * Same acquisition as imu_stream_main.c (LSM6DSO32 on PMOD B via PS I2C0/EMIO, 100 Hz,
 * global-timer time base, UART0 115200). Each sample is filtered on the board with the
 * bit-exact fixed-point filters from gesture_filters.c, and one FILT frame per sample carries:
 * raw counts, FIR output, IIR output and how long each filter took (timer counts).
 *
 * Files in src/: imu_filters_main.c, gesture_filters.c, gesture_filters.h, filter_coeffs.h
 *
 * ---------------------------------------------------------------------------
 * PC -> board commands (single ASCII byte):
 *   'P'  ping  -> INFO frame (same as imu_stream)
 *   'S'  start -> resets seq, timestamps AND the filter states, starts streaming FILT frames
 *   'X'  stop
 *   'D'  plain-text I2C diagnostics
 *
 * FILT frame (57 bytes, little-endian):
 *   [0] 0xA5 [1] 0x5A [2] 0x03
 *   [3..6]   seq   u32        [7..10] t_us u32
 *   [11..22] raw   6 x int16  (ax ay az gx gy gz)
 *   [23..34] fir   6 x int16
 *   [35..46] iir   6 x int16
 *   [47..50] fir_ticks u32    time of fir_step() for 6 channels, global-timer counts (325 MHz)
 *   [51..54] iir_ticks u32    time of iir_step() for 6 channels
 *   [55] flags (bit7 = I2C error, bits0..6 = missed ticks)   [56] checksum = sum([2..55]) & 0xFF
 * 57 B x 100 Hz = 45.6 kbit/s with start/stop bits -> fits in 115200 baud (~40 % load).
 * ---------------------------------------------------------------------------
 */

#include <stdio.h>
#include <string.h>
#include "xparameters.h"
#include "xil_types.h"
#include "xstatus.h"
#include "xuartps.h"
#include "xiicps.h"
#include "xiltimer.h"
#include "gesture_filters.h"

/* ---------------- Board / peripheral configuration ---------------- */
#define UART_BASE_ADDR      0xE0000000U   /* PS UART0 = PYNQ-Z2 USB-UART (same as Assignment 2) */
#define IIC_BASE_ADDR       0xE0004000U   /* PS I2C0 */
#define UART_BAUD_RATE      115200U       /* 25 B x 100 Hz = 20 kbit/s, fits easily; works in any terminal */
#define IIC_SCLK_HZ         100000U       /* 100 kHz: safe with weak pull-ups; 12 bytes take ~1.3 ms */

/* Zynq-7000 global timer runs at CPU_CLK/2 = 325 MHz on the PYNQ-Z2 (650 MHz CPU).
 * xiltimer.h may define COUNTS_PER_SECOND as "FREQ / 2" WITHOUT parentheses, which breaks
 * expressions like  x / COUNTS_PER_SECOND  (it becomes x / FREQ / 2). So we wrap it once
 * in TIMER_HZ and only use TIMER_HZ below. */
#ifndef COUNTS_PER_SECOND
#define COUNTS_PER_SECOND   325000000ULL
#endif
#define TIMER_HZ            ((unsigned long long)(COUNTS_PER_SECOND))

/* ---------------- Sampling configuration ---------------- */
#define FS_HZ               100U          /* sensor sampling rate (document this in the report) */

/* ---------------- LSM6DSO32 ---------------- */
#define IMU_ADDR_A          0x6AU         /* SDO/SA0 = GND */
#define IMU_ADDR_B          0x6BU         /* SDO/SA0 = 3.3 V */
#define IMU_WHO_AM_I_VALUE  0x6CU
#define REG_WHO_AM_I        0x0FU
#define REG_CTRL1_XL        0x10U         /* accel ODR [7:4], full scale [3:2] */
#define REG_CTRL2_G         0x11U         /* gyro  ODR [7:4], full scale [3:1] */
#define REG_CTRL3_C         0x12U         /* BDU (bit6), IF_INC (bit2), SW_RESET (bit0) */
#define REG_CTRL4_C         0x13U         /* I2C_disable (bit2) - keep 0, we use I2C */
#define REG_OUTX_L_G        0x22U         /* 12 bytes: GX GY GZ AX AY AZ, little-endian */

/* Output data rate 208 Hz for both sensors (ODR code 0101). We read at FS_HZ = 100 Hz,
 * so each read returns a sample that is at most ~4.8 ms old. BDU makes sure the low and
 * high bytes of one value always belong to the same sample. */
#define ODR_CODE            0x5U

/* Full scales: accel +/-4 g (FS_XL = 00 -> 0.122 mg/LSB),
 *              gyro  +/-500 dps (FS_G = 01 -> 17.50 mdps/LSB).
 * Note: the LSM6DSO32 FS_XL encoding is 00=4g, 10=8g, 11=16g, 01=32g.
 * Hand gestures rarely exceed 4 g / 500 dps; check_recording.py warns about saturation. */
#define ACCEL_RANGE_G       4U
#define CTRL1_XL_VALUE      ((ODR_CODE << 4) | (0x0U << 2))
#define GYRO_RANGE_DPS      500U
#define CTRL2_G_VALUE       ((ODR_CODE << 4) | (0x1U << 2))

/* ---------------- Frames ---------------- */
#define SYNC0               0xA5U
#define SYNC1               0x5AU
#define TYPE_SAMPLE         0x01U
#define TYPE_INFO           0x02U
#define TYPE_FILT           0x03U
#define INFO_FRAME_LEN      12U
#define FILT_FRAME_LEN      57U
#define FLAG_I2C_ERROR      0x80U

static XUartPs UartInst;
static XIicPs  IicInst;
static u8      imu_addr = IMU_ADDR_A;   /* set by imu_init() to the address that answers */

/* ---------------- UART helpers ---------------- */
static void uart_send_exact(const u8 *buf, u32 len)
{
    u32 sent = 0;
    while (sent < len) {
        sent += XUartPs_Send(&UartInst, (u8 *)(buf + sent), len - sent);
    }
}

/* Non-blocking: returns 1 and writes *c if a byte was waiting */
static int uart_try_recv(u8 *c)
{
    return (XUartPs_Recv(&UartInst, c, 1) == 1) ? 1 : 0;
}

/* ---------------- I2C helpers ---------------- */
/* Re-initialise the I2C controller (used after a timeout or a bus scan with NACKs) */
static void iic_recover(void)
{
    XIicPs_Reset(&IicInst);
    XIicPs_SetSClk(&IicInst, IIC_SCLK_HZ);
}

/* Wait until the bus is free, but never forever: after ~5 ms reset the controller. */
static int iic_wait_idle(void)
{
    XTime t0, t;
    XTime_GetTime(&t0);
    while (XIicPs_BusIsBusy(&IicInst)) {
        XTime_GetTime(&t);
        if ((t - t0) > (XTime)(TIMER_HZ / 200ULL)) {   /* 5 ms */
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

/* Register read: write the start address, then read len bytes.
 * IF_INC = 1 makes the sensor auto-increment the address for multi-byte reads. */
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
    /* Try 0x6A first, then 0x6B (depends on the SDO/SA0 pin level) */
    *who_am_i = 0;
    imu_addr = IMU_ADDR_A;
    if (imu_read_regs(REG_WHO_AM_I, who_am_i, 1) != XST_SUCCESS || *who_am_i != IMU_WHO_AM_I_VALUE) {
        imu_addr = IMU_ADDR_B;
        *who_am_i = 0;
        if (imu_read_regs(REG_WHO_AM_I, who_am_i, 1) != XST_SUCCESS) {
            *who_am_i = 0;
            imu_addr = IMU_ADDR_A;
            return XST_FAILURE;                          /* nobody answered: WHO_AM_I = 0x00 */
        }
    }
    st |= imu_write_reg(REG_CTRL3_C, 0x01U);             /* software reset */
    delay_ms(20);
    st |= imu_write_reg(REG_CTRL3_C, 0x44U);             /* BDU = 1, IF_INC = 1 */
    st |= imu_write_reg(REG_CTRL1_XL, CTRL1_XL_VALUE);   /* accel 208 Hz, +/-4 g */
    st |= imu_write_reg(REG_CTRL2_G, CTRL2_G_VALUE);     /* gyro 208 Hz, +/-500 dps */
    delay_ms(100);                                       /* let the gyro start up */
    return (st == XST_SUCCESS) ? XST_SUCCESS : XST_FAILURE;
}

/* One burst read of gyro + accel. out = ax ay az gx gy gz (raw counts) */
static int imu_read_sample(s16 out[6])
{
    u8 raw[12];
    if (imu_read_regs(REG_OUTX_L_G, raw, 12) != XST_SUCCESS) return XST_FAILURE;
    out[3] = (s16)((raw[1]  << 8) | raw[0]);   /* GX */
    out[4] = (s16)((raw[3]  << 8) | raw[2]);   /* GY */
    out[5] = (s16)((raw[5]  << 8) | raw[4]);   /* GZ */
    out[0] = (s16)((raw[7]  << 8) | raw[6]);   /* AX */
    out[1] = (s16)((raw[9]  << 8) | raw[8]);   /* AY */
    out[2] = (s16)((raw[11] << 8) | raw[10]);  /* AZ */
    return XST_SUCCESS;
}

/* ---------------- Frame builders ---------------- */
static u8 checksum(const u8 *buf, u32 from, u32 to_inclusive)
{
    u32 s = 0;
    for (u32 i = from; i <= to_inclusive; i++) s += buf[i];
    return (u8)(s & 0xFFU);
}

static void put_u32(u8 *p, u32 v) { p[0] = v; p[1] = v >> 8; p[2] = v >> 16; p[3] = v >> 24; }
static void put_u16(u8 *p, u16 v) { p[0] = v; p[1] = v >> 8; }

static void send_info(u8 who_am_i)
{
    u8 f[INFO_FRAME_LEN];
    f[0] = SYNC0; f[1] = SYNC1; f[2] = TYPE_INFO;
    f[3] = who_am_i;
    put_u16(&f[4], (u16)FS_HZ);
    f[6] = (u8)ACCEL_RANGE_G;
    put_u16(&f[7], (u16)GYRO_RANGE_DPS);
    f[9] = (u8)ODR_CODE;
    f[10] = 0;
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
    for (u32 i = 0; i < 6; i++) {
        put_u16(&f[11 + 2 * i], (u16)raw[i]);
        put_u16(&f[23 + 2 * i], (u16)fir[i]);
        put_u16(&f[35 + 2 * i], (u16)iir[i]);
    }
    put_u32(&f[47], fir_ticks);
    put_u32(&f[51], iir_ticks);
    f[55] = flags;
    f[56] = checksum(f, 2, 55);
    uart_send_exact(f, FILT_FRAME_LEN);
}

/* ---------------- Diagnostics (command 'D', plain text) ---------------- */
static void uart_print(const char *txt) { uart_send_exact((const u8 *)txt, (u32)strlen(txt)); }

static void print_hex8(u8 v)
{
    const char h[] = "0123456789ABCDEF";
    char t[3] = { h[v >> 4], h[v & 0xF], 0 };
    uart_print(t);
}

/* Lists every I2C address that acknowledges, then reads WHO_AM_I at 0x6A and 0x6B. */
static void i2c_diagnostics(void)
{
    uart_print("\r\n--- I2C diagnostics ---\r\nDevices that answer:");
    int found = 0;
    for (u8 a = 0x08; a < 0x78; a++) {
        u8 dummy;
        u8 reg = REG_WHO_AM_I;
        int ok = (XIicPs_MasterSendPolled(&IicInst, &reg, 1, a) == XST_SUCCESS);
        (void)iic_wait_idle();
        if (ok && XIicPs_MasterRecvPolled(&IicInst, &dummy, 1, a) == XST_SUCCESS) {
            uart_print(" 0x"); print_hex8(a);
            found++;
        }
        (void)iic_wait_idle();
        iic_recover();                       /* clear any NACK/error state left by the probe */
    }
    if (!found) uart_print(" none (check pins in the XDC, the bitstream in Vitis, power and CS high)");

    u8 saved = imu_addr;
    const u8 addrs[2] = { IMU_ADDR_A, IMU_ADDR_B };
    for (int i = 0; i < 2; i++) {
        u8 w = 0;
        imu_addr = addrs[i];
        int st = imu_read_regs(REG_WHO_AM_I, &w, 1);
        uart_print("\r\nWHO_AM_I @0x"); print_hex8(addrs[i]); uart_print(": ");
        if (st == XST_SUCCESS) { uart_print("0x"); print_hex8(w); uart_print(w == IMU_WHO_AM_I_VALUE ? " (LSM6DSO32 OK)" : " (unexpected)"); }
        else uart_print("no answer");
    }
    imu_addr = saved;
    uart_print("\r\n-----------------------\r\n");
}

/* ---------------- Main ---------------- */
int main(void)
{
    /* UART0 at 115200 baud */
    XUartPs_Config *ucfg = XUartPs_LookupConfig(UART_BASE_ADDR);
    XUartPs_CfgInitialize(&UartInst, ucfg, ucfg->BaseAddress);
    XUartPs_SetBaudRate(&UartInst, UART_BAUD_RATE);

    /* PS I2C0 */
    XIicPs_Config *icfg = XIicPs_LookupConfig(IIC_BASE_ADDR);
    XIicPs_CfgInitialize(&IicInst, icfg, icfg->BaseAddress);
    XIicPs_SetSClk(&IicInst, IIC_SCLK_HZ);

    u8 who_am_i = 0;
    (void)imu_init(&who_am_i);    /* failure shows up as WHO_AM_I != 0x6C in the INFO frame */

    const XTime period = (XTime)(TIMER_HZ / FS_HZ);
    int   streaming = 0;
    u32   seq = 0;
    XTime t_start = 0, next_tick = 0;
    s16   sample[6];
    int16_t out_fir[6], out_iir[6];
    static fir_state_t fir;              /* static: keep the large state off the stack */
    static iir_state_t iir;
    fir_init(&fir);
    iir_init(&iir);

    while (1) {
        /* 1. Commands from the PC (non-blocking) */
        u8 c;
        if (uart_try_recv(&c)) {
            if (c == 'D') {
                i2c_diagnostics();
            } else if (c == 'P') {
                if (who_am_i != IMU_WHO_AM_I_VALUE) {
                    (void)imu_init(&who_am_i);   /* retry, e.g. after re-plugging the sensor */
                }
                send_info(who_am_i);
            } else if (c == 'S') {
                fir_init(&fir);              /* filters start from zero state, like the Python model */
                iir_init(&iir);
                seq = 0;
                XTime_GetTime(&t_start);
                next_tick = t_start + period;
                streaming = 1;
            } else if (c == 'X') {
                streaming = 0;
            }
        }
        if (!streaming) continue;

        /* 2. Fixed-rate sampling on the global timer */
        XTime now;
        XTime_GetTime(&now);
        if (now < next_tick) continue;

        /* Count ticks we were too late for (should stay 0; report it if not) */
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

        /* filters on the PS, timed with the global timer */
        XTime t0, t1, t2;
        XTime_GetTime(&t0);
        fir_step(&fir, sample, out_fir);
        XTime_GetTime(&t1);
        iir_step(&iir, sample, out_iir);
        XTime_GetTime(&t2);

        u32 t_us = (u32)(((now - t_start) * 1000000ULL) / TIMER_HZ);
        send_filt(seq++, t_us, sample, out_fir, out_iir, (u32)(t1 - t0), (u32)(t2 - t1), flags);
    }
    return 0;
}
