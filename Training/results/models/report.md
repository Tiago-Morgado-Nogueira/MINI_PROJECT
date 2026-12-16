# CNN vs SNN — 6 configurations

Split by session: train ['s01', 's02', 's03'], val ['s04'], test ['s05']. Windows: {'train': 1582, 'val': 57, 'test': 55} (train includes start-time shifts -40..40 samples). Window 3 s, decimated to 150 samples (50 Hz).

## CNN architecture search (validation accuracy)

| arch | raw | fir | iir | mean | params | MACs/window |
|---|---|---|---|---|---|---|
| small | 89.5 | 93.0 | 87.7 | 90.1 | 1581 | 53000 |
| base | 94.7 | 94.7 | 94.7 | 94.7 | 3797 | 138000 |
| base_k3 | 96.5 | 98.2 | 96.5 | 97.1 | 3093 | 83600 |
| wide | 96.5 | 94.7 | 94.7 | 95.3 | 10149 | 404000 |

Chosen: **base_k3** {'name': 'base_k3', 'c1': 16, 'c2': 16, 'k1': 3, 'k2': 3, 'pool': (3, 2)}

## Why the SNN reads out per time segment

Linear classifier on input spike counts (iir, theta 0.4, validation): 1 segment(s) -> 61.4 %, 3 segment(s) -> 77.2 %, 5 segment(s) -> 78.9 %, 10 segment(s) -> 86.0 %, 15 segment(s) -> 86.0 %. Summing over the whole window loses the order of the movement (circle ~ square).

## SNN trade-off: delta-encoding threshold (on iir, validation)

| theta [std] | val acc | input spikes/window | input spike rate | hidden spikes/window |
|---|---|---|---|---|
| 0.1 | 98.2 % | 585 | 32.50 % | 2724 |
| 0.2 | 96.5 % | 424 | 23.57 % | 3306 |
| 0.4 | 93.0 % | 250 | 13.87 % | 2971 |
| 0.8 | 87.7 % | 114 | 6.32 % | 2708 |

Chosen theta: **0.1**. SNN: {'h1': 64, 'h2': 32, 'beta': 0.9, 'slope': 25.0, 'spike_penalty': 1e-05, 'n_bins': 10, 'n_in': 12, 'theta': 0.1, 'encoding': 'signed send-on-delta, UP/DOWN per channel'}

## Results (test = s05, evaluated once)

| model | filter | val acc | test acc | test macro-F1 | params | cost per window |
|---|---|---|---|---|---|---|
| CNN | raw | 96.5 % | 98.2 % | 0.980 | 3093 | 83600 MACs |
| CNN | fir | 98.2 % | 96.4 % | 0.959 | 3093 | 83600 MACs |
| CNN | iir | 98.2 % | 90.9 % | 0.894 | 3093 | 83600 MACs |
| SNN | raw | 98.2 % | 96.4 % | 0.961 | 4517 | 624 input + 2427 hidden spikes |
| SNN | fir | 98.2 % | 98.2 % | 0.980 | 4517 | 543 input + 3654 hidden spikes |
| SNN | iir | 98.2 % | 96.4 % | 0.960 | 4517 | 571 input + 2649 hidden spikes |

## Per-class recall on test

| model | filter | circle | square | triangle | line | idle |
|---|---|---|---|---|---|---|
| CNN | raw | 90 | 100 | 100 | 100 | 100 |
| CNN | fir | 100 | 100 | 80 | 100 | 100 |
| CNN | iir | 100 | 90 | 60 | 100 | 100 |
| SNN | raw | 90 | 100 | 90 | 100 | 100 |
| SNN | fir | 90 | 100 | 100 | 100 | 100 |
| SNN | iir | 100 | 100 | 80 | 100 | 100 |
