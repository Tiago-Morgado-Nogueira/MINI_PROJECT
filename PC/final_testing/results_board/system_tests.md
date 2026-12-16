# System tests (SNN, IIR)

Sampling: {'frames': 2001, 'fs_measured_hz': 100.0, 'period_us': {'n': 2000, 'mean': 10000.0, 'std': 0.0, 'min': 10000.0, 'max': 10000.0}, 'sequence_gaps': 0, 'dropped_counter': 0, 'i2c_errors': 0}

Stall test: {'stall_ms': 55, 'expected_lost': 5, 'largest_sequence_gap': 4, 'dropped_counter_increase': 4, 'frames_with_missed_flag': 1}

| filter | time per sample, 6 ch [us] | I2C read [us] | settles after [samples] |
|---|---|---|---|
| raw | 0.14 +- 0.61 (n=504) | 1632 | 0 |
| FIR | 14.30 +- 0.90 (n=502) | 1632 | 0 |
| IIR | 8.06 +- 0.40 (n=503) | 1632 | 0 |

| hop | predictions/s | expected | dropped | accelerator [us] |
|---|---|---|---|---|
| 1000 ms | 1.00 | 1.00 | 0 | 398.5 |
| 500 ms | 2.00 | 2.00 | 0 | 419.0 |
| 200 ms | 5.12 | 5.00 | 0 | 417.8 |
| 100 ms | 10.00 | 10.00 | 0 | 416.5 |
| 50 ms | 20.00 | 20.00 | 0 | 415.0 |
