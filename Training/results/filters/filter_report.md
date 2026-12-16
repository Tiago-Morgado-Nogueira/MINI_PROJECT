# Filter report

Training data only: 120 gesture windows, 108 rest windows.

## Cutoff

| channel | ax | ay | az | gx | gy | gz |
|---|---|---|---|---|---|---|
| 90% of gesture power below (Hz) | 5.1 | 7.8 | 24.2 | 7.8 | 3.9 | 5.1 |
| 95% of gesture power below (Hz) | 10.6 | 11.3 | 37.5 | 10.9 | 7.8 | 9.0 |
| 99% of gesture power below (Hz) | 39.5 | 31.2 | 47.7 | 30.9 | 14.1 | 18.4 |

Gesture power = PSD of gesture windows minus PSD of rest windows (removes noise/tremor that is always there).
Chosen cutoff: **10.0 Hz** (median 95% = 10.7 Hz, median 99% = 31.1 Hz).
Raw samples at sensor full scale inside gesture windows: 0.

## Frequency response

| | FIR | IIR |
|---|---|---|
| structure | 25 taps, Hamming | Butterworth order 4 (2 biquads) |
| -3 dB frequency | 8.34 Hz | 10.01 Hz |
| attenuation 15 / 20 / 25 Hz | -28.0 / -54.0 / -53.2 dB | -15.7 / -27.9 / -39.0 dB |
| max passband deviation 0-5 Hz | 0.40 dB | 0.01 dB |
| delay | 12 samples = 120 ms (constant) | 40 ms @1 Hz, 47 ms @5 Hz (frequency dependent) |

## Specification view (lecture metrics)

| | FIR | IIR |
|---|---|---|
| passband edge fp / stopband edge fs | 5.0 Hz / 15.0 Hz | same |
| transition bandwidth | 10.0 Hz | same |
| passband ripple Rp (0-fp) | 0.40 dB | 0.014 dB |
| stopband attenuation As (>= fs) | 28.1 dB | 15.8 dB |
| multiplies / sample / channel | 25 (13 with symmetry) | 10 |
| accumulator width needed (Bx+Bc+log2 N) | 37 bits (exact bound 32) | 67 bits worst case, exact bound 55 (int64 OK; internal signals <= 25 bits, int32 OK) |
| clock cycles between samples @100 MHz | 1000000 | same |

## Fixed point

- FIR: Q1.15 (int16), DC gain after quantisation 0.99994, max error vs float 2.12 LSB (rms 0.357) over 585252 samples; 0 output samples saturated.
- IIR: Q2.29 (int32), signals int32 with 8 extra fractional bits. Max pole radius 0.79545 (float) -> 0.79545 (quantised), stable: True. Max error vs float 0.59 LSB (rms 0.290) over 585251 samples; 1 output samples saturated (IIR overshoot above int16 on a gyro value already at full scale; excluded from the error).
- Why not 16-bit IIR coefficients (Q2.13)? Pole radius 0.79542, passband error 0.05 dB, DC gain 1.006 (vs 0.0000 dB for Q2.29).

## Effect on the training recordings

| | ax | ay | az | gx | gy | gz |
|---|---|---|---|---|---|---|
| FIR noise 15.0-50.0 Hz (dB) | -45.2 | -42.2 | -45.9 | -43.1 | -41.9 | -41.0 |
| FIR gesture 0.3-5.0 Hz kept (%) | 101 | 100 | 102 | 102 | 103 | 103 |
| IIR noise 15.0-50.0 Hz (dB) | -28.4 | -26.5 | -28.6 | -26.3 | -25.3 | -24.9 |
| IIR gesture 0.3-5.0 Hz kept (%) | 100 | 100 | 101 | 101 | 101 | 101 |
