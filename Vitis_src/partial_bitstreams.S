    .section .rodata
    .balign 64
    .global cnn_partial_bin_start
    .global cnn_partial_bin_end
cnn_partial_bin_start:
    .incbin "cnn_partial.bin"
cnn_partial_bin_end:

    .balign 64
    .global snn_partial_bin_start
    .global snn_partial_bin_end
snn_partial_bin_start:
    .incbin "snn_partial.bin"
snn_partial_bin_end:
