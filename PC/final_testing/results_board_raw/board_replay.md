# Board replay (raw, 112 val+test windows, 1 passes)

## CNN

- HW vs Python integer model: logits exact 0/112, max |deviation| 30102888, class agreement 92.9 %
- HW vs ARM software reference: 0 mismatches in 112 runs
- deployed accuracy: val 96.5 %, test 94.5 %
- robustness: {'bad_checksum': 'rejected: replay refused: bad checksum', 'truncated': 'rejected: replay refused: timeout', 'valid_after_errors_exact': False}

| stage | mean [us] | std | min | max | runs |
|---|---|---|---|---|---|
| axi_write_window | 138.7 | 0.0 | 138.7 | 138.8 | 112 |
| accelerator | 51.2 | 0.1 | 51.0 | 51.2 | 112 |
| axi_read_result | 2.8 | 0.0 | 2.8 | 2.8 | 112 |
| arm_software_reference | 6377.9 | 6.9 | 6371.3 | 6394.7 | 112 |
| uart_result_frame | 198.1 | 0.3 | 197.4 | 198.7 | 111 |
| pc_round_trip_incl_uart | 31994.9 | 133.9 | 31588.6 | 32391.5 | 112 |

Confusion (test, rows = true): [[10, 0, 0, 0, 0], [0, 9, 1, 0, 0], [1, 1, 8, 0, 0], [0, 0, 0, 10, 0], [0, 0, 0, 0, 15]]

## SNN

- HW vs Python integer model: logits exact 0/112, max |deviation| 1885006, class agreement 95.5 %, spike counts exact 0/112
- HW vs ARM software reference: 0 mismatches in 112 runs
- deployed accuracy: val 93.0 %, test 96.4 %
- robustness: {'bad_checksum': 'rejected: replay refused: bad checksum', 'truncated': 'rejected: replay refused: timeout', 'valid_after_errors_exact': False}

| stage | mean [us] | std | min | max | runs |
|---|---|---|---|---|---|
| axi_write_window | 138.8 | 0.0 | 138.7 | 138.9 | 112 |
| accelerator | 411.6 | 6.1 | 399.7 | 418.3 | 112 |
| axi_read_result | 2.8 | 0.0 | 2.8 | 2.9 | 112 |
| arm_software_reference | 7762.7 | 1465.5 | 4728.6 | 9318.7 | 112 |
| uart_result_frame | 198.1 | 0.3 | 197.4 | 198.9 | 111 |
| pc_round_trip_incl_uart | 31996.0 | 135.7 | 31563.0 | 32272.9 | 112 |

Confusion (test, rows = true): [[10, 0, 0, 0, 0], [0, 10, 0, 0, 0], [0, 1, 9, 0, 0], [0, 0, 0, 10, 0], [0, 1, 0, 0, 14]]
