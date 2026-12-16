# HLS accelerators (CNN and SNN, both with top function `gesture_accel`)

Both accelerators have the SAME top function name and ports
`gesture_accel(int16 x_in[900], int32 logits[5], int32 *cls, int32 spikes[3])` (the CNN writes spikes = 0),
so their AXI-Lite register maps are identical: one PS driver for both, and they can be the two
reconfigurable modules of a DFX partition. The IPs get different names: `cnn_accel` and `snn_accel`.

```
hls/
  run_hls.tcl            csim + synthesis + co-sim + IP export of both accelerators
  collect_reports.py     table latency / resources of both -> hls_versions.md
  cnn/ ds_cnn.h .cpp _tb.cpp     cnn_weights.h  tv_cnn.txt   <- these two are GENERATED
  snn/ snn_mlp.h .cpp _tb.cpp    snn_weights.h  tv_snn.txt   <- by ml/export_hls.py
```

Order:
1. `python export_hls.py --data ../dataset --results results --hls ../hls` (in the Training folder, WSL)
   -> quantises your trained models, prints the fixed-point accuracy table, writes the 4 generated files.
2. Vitis command prompt: `cd C:\vitis\MINI_PROJECT\hls` then
   `vitis_hls -f run_hls.tcl` (classic) or `vitis-run --mode hls --tcl run_hls.tcl` (Vitis unified).
   Every C simulation must print `PASS` (bit-exact with the Python integer model).
3. `python collect_reports.py`

Optimisations:
- CNN: PIPELINE II=1 on the output-channel loops, 4 output channels in parallel, MACs unrolled,
  weights partitioned, 3-tap line buffer (each input sample read once).
- SNN: event-driven - only spikes are processed; each spike updates all neurons of the next layer
  in one cycle, so latency follows the spike activity, not the number of synapses.

In a Vitis GUI component: top function `gesture_accel`; in the Package settings set the IP name
(`cnn_accel` / `snn_accel`), otherwise both IPs get the same name in the Vivado catalog.

Interface: AXI-Lite only (input window 900 x int16 written by the PS into the IP, result read back).
