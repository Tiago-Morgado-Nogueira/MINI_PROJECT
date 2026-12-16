# run_hls.tcl - builds both accelerators with Vitis HLS.
#
#   cd hls
#   vitis-run --mode hls --tcl run_hls.tcl        (Vitis unified, 2023.2 and later)
#   vitis_hls -f run_hls.tcl                      (classic Vitis HLS)
#
# Per accelerator: C simulation on all 200 test windows (must print PASS), synthesis, C/RTL
# co-simulation on a few windows (RTL checked against the same vectors + measured latency) and
# export as Vivado IP (proj_<model>/sol/impl/ip). Afterwards: python collect_reports.py

set MODELS {cnn snn}
set COSIM_WINDOWS 5                  ;# windows simulated in RTL (slow)
set PART  xc7z020clg400-1
set CLOCK 10                         ;# ns = 100 MHz (FCLK_CLK0 of the PS)

set here [file dirname [file normalize [info script]]]
cd $here

proc build {model} {
    global PART CLOCK COSIM_WINDOWS here
    if {$model eq "cnn"} {
        set ip cnn_accel; set src cnn/ds_cnn.cpp;  set tb cnn/ds_cnn_tb.cpp;  set tv cnn/tv_cnn.txt
    } else {
        set ip snn_accel; set src snn/snn_mlp.cpp; set tb snn/snn_mlp_tb.cpp; set tv snn/tv_snn.txt
    }
    set flags "-I$here/$model"
    open_project -reset proj_${model}
    set_top gesture_accel                ;# same top + ports for both -> DFX-compatible
    add_files $src -cflags $flags
    add_files -tb $tb -cflags $flags
    add_files -tb $tv
    open_solution -reset sol -flow_target vivado
    set_part $PART
    create_clock -period $CLOCK -name default
    csim_design -argv "[file tail $tv]"
    csynth_design
    cosim_design -argv "[file tail $tv] $COSIM_WINDOWS" -rtl verilog
    export_design -format ip_catalog -rtl verilog -vendor sdu.dk -library mp -version 1.0 \
        -ipname $ip -display_name $ip -description "IMU gesture classifier ($model)"
    close_project
}

foreach m $MODELS { build $m }
exit
