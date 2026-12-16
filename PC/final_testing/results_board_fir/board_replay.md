# Board replay (fir, 112 val+test windows, 1 passes)

## CNN

- HW vs Python integer model: logits exact 0/112, max |deviation| 12741371, class agreement 94.6 %
- HW vs ARM software reference: 0 mismatches in 112 runs
- deployed accuracy: val 96.5 %, test 92.7 %
- robustness: {'bad_checksum': 'rejected: replay refused: bad checksum', 'truncated': 'rejected: replay refused: timeout', 'valid_after_errors_exact': False}

| stage | mean [us] | std | min | max | runs |
|---|---|---|---|---|---|
| axi_write_window | 138.7 | 0.0 | 138.7 | 138.9 | 112 |
| accelerator | 51.2 | 0.1 | 51.0 | 51.2 | 112 |
| axi_read_result | 2.8 | 0.0 | 2.8 | 2.8 | 112 |
| arm_software_reference | 6387.1 | 5.5 | 6382.2 | 6395.5 | 112 |
| uart_result_frame | 198.1 | 0.3 | 197.5 | 198.7 | 111 |
| pc_round_trip_incl_uart | 31996.2 | 140.3 | 31561.2 | 32473.1 | 112 |

Confusion (test, rows = true): [[10, 0, 0, 0, 0], [0, 10, 0, 0, 0], [2, 2, 6, 0, 0], [0, 0, 0, 10, 0], [0, 0, 0, 0, 15]]

## SNN

- HW vs Python integer model: logits exact 0/112, max |deviation| 3748491, class agreement 94.6 %, spike counts exact 0/112
- HW vs ARM software reference: 0 mismatches in 112 runs
- deployed accuracy: val 96.5 %, test 94.5 %
- robustness: {'bad_checksum': 'rejected: replay refused: bad checksum', 'truncated': 'rejected: replay refused: timeout', 'valid_after_errors_exact': False}

| stage | mean [us] | std | min | max | runs |
|---|---|---|---|---|---|
| axi_write_window | 138.8 | 0.0 | 138.7 | 138.8 | 112 |
| accelerator | 410.6 | 6.6 | 398.8 | 418.0 | 112 |
| axi_read_result | 2.8 | 0.0 | 2.8 | 2.9 | 112 |
| arm_software_reference | 7426.9 | 1606.5 | 4461.7 | 9185.6 | 112 |
| uart_result_frame | 198.1 | 0.3 | 197.4 | 198.8 | 111 |
| pc_round_trip_incl_uart | 31996.6 | 142.6 | 31591.1 | 32418.8 | 112 |

Confusion (test, rows = true): [[10, 0, 0, 0, 0], [0, 10, 0, 0, 0], [0, 3, 7, 0, 0], [0, 0, 0, 10, 0], [0, 0, 0, 0, 15]]
