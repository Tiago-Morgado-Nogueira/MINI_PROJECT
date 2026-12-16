# Board replay (iir, 112 val+test windows, 1 passes)

## CNN

- HW vs Python integer model: logits exact 112/112, max |deviation| 0, class agreement 100.0 %
- HW vs ARM software reference: 0 mismatches in 112 runs
- deployed accuracy: val 98.2 %, test 90.9 %
- robustness: {'bad_checksum': 'rejected: replay refused: bad checksum', 'truncated': 'rejected: replay refused: timeout', 'valid_after_errors_exact': True}

| stage | mean [us] | std | min | max | runs |
|---|---|---|---|---|---|
| axi_write_window | 138.7 | 0.0 | 138.7 | 138.8 | 112 |
| accelerator | 51.2 | 0.1 | 51.0 | 51.2 | 112 |
| axi_read_result | 2.8 | 0.0 | 2.8 | 2.8 | 112 |
| arm_software_reference | 6388.4 | 7.1 | 6380.2 | 6402.9 | 112 |
| uart_result_frame | 198.1 | 0.3 | 197.6 | 198.7 | 111 |
| pc_round_trip_incl_uart | 31992.7 | 202.3 | 31526.4 | 32565.8 | 112 |

Confusion (test, rows = true): [[10, 0, 0, 0, 0], [0, 9, 1, 0, 0], [2, 2, 6, 0, 0], [0, 0, 0, 10, 0], [0, 0, 0, 0, 15]]

## SNN

- HW vs Python integer model: logits exact 112/112, max |deviation| 0, class agreement 100.0 %, spike counts exact 112/112
- HW vs ARM software reference: 0 mismatches in 112 runs
- deployed accuracy: val 96.5 %, test 96.4 %
- robustness: {'bad_checksum': 'rejected: replay refused: bad checksum', 'truncated': 'rejected: replay refused: timeout', 'valid_after_errors_exact': True}

| stage | mean [us] | std | min | max | runs |
|---|---|---|---|---|---|
| axi_write_window | 138.7 | 0.0 | 138.7 | 138.8 | 112 |
| accelerator | 411.0 | 6.5 | 399.1 | 418.0 | 112 |
| axi_read_result | 2.8 | 0.0 | 2.8 | 2.9 | 112 |
| arm_software_reference | 7553.4 | 1581.7 | 4528.1 | 9253.5 | 112 |
| uart_result_frame | 198.1 | 0.3 | 197.3 | 198.8 | 111 |
| pc_round_trip_incl_uart | 31996.2 | 151.2 | 31584.8 | 32393.4 | 112 |

Confusion (test, rows = true): [[10, 0, 0, 0, 0], [0, 10, 0, 0, 0], [0, 2, 8, 0, 0], [0, 0, 0, 10, 0], [0, 0, 0, 0, 15]]
