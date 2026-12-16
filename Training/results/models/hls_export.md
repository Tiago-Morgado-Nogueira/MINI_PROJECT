# Fixed-point export (iir)

Agreement = % of ALL windows (train+val+test) where the integer model predicts the same class as the float model; it is more sensitive than accuracy on the 55-57 val/test windows.

## CNN

| model | val | test | agrees with float | disagreements | accumulator bits |
|---|---|---|---|---|---|
| float | 98.2 % | 90.9 % | - | - | - |
| int w16a16 | 98.2 % | 90.9 % | 100.0 % | 0 | 34 |
| int w8a16 | 98.2 % | 90.9 % | 100.0 % | 0 | 26 |
| int w6a16 | 98.2 % | 92.7 % | 99.9 % | 1 | 24 |
| int w4a16 | 93.0 % | 94.5 % | 99.7 % | 5 | 21 |
| int w8a8 | 98.2 % | 90.9 % | 100.0 % | 0 | 18 |

Chosen: weights int8, activations int16, accumulator int32_t. Formats (fractional bits): {'FZ': 11, 'FW1': 8, 'FA1': 9, 'FW2': 9, 'FA2': 9, 'FW3': 8, 'R1': 10, 'R2': 9}. Largest |values|: {'acc1': 9215804, 'sum1': 27262416, 'acc2': 7385207, 'sum2': 9177237, 'acc3': 6011416}.

## SNN

| model | val | test | agrees with float | disagreements | membrane bits |
|---|---|---|---|---|---|
| float | 98.2 % | 96.4 % | - | - | - |
| int w16 | 96.5 % | 96.4 % | 99.9 % | 1 | 21 |
| int w12 | 96.5 % | 96.4 % | 99.9 % | 1 | 17 |
| int w8 | 96.5 % | 96.4 % | 99.9 % | 1 | 13 |
| int w6 | 94.7 % | 94.5 % | 99.8 % | 3 | 11 |

Chosen: weights int16. Encoder thresholds (counts): [109, 49, 126, 77, 125, 81], BETA_Q 29491/2^15. Formats: {'FS1': 14, 'FS2': 14, 'FO': 15}. Spikes per window (mean): {'input': 510.56729634002363, 'layer1': 1061.7868949232586, 'layer2': 1421.405548996458}, max: {'input': 817, 'layer1': 1614, 'layer2': 2176}.
