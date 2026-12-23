MODEL_DIR := models
MODEL_FILE := bert_medium_int8.tflite
MODEL_PROFILE := bert_stream_fe
TENSOR_ARENA_SIZE := 11000000

# Use the toolchain's size-optimized Newlib with floating-point printf.
# Include .sbss after .bss in the range cleared by the stock startup code.
override LDLIBS := --specs=nano.specs -u _printf_float \
    -Wl,--wrap=__bss_end,--defsym=__wrap___bss_end=_heap_start -lm -lstdc++ -lc

# Optimize the TFLM operators and interpreter together at link time.
# TFLM release mode omits diagnostic strings and per-node profiler setup.
BUILD_DIR ?= $(abspath ../build/sw)
$(BUILD_DIR)/obj/tensorflow/lite/%.o: private CXX += -flto -DTF_LITE_STRIP_ERROR_STRINGS
$(BUILD_DIR)/obj/project/tflm_ops.o: private CXX += -flto -DTF_LITE_STRIP_ERROR_STRINGS
# Use one LTO partition to reduce instruction-cache conflicts between kernels.
override LDLIBS += -flto -O3 -flto-partition=one
