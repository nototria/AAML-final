MODEL_DIR := models
MODEL_FILE := bert_medium_int8.tflite
MODEL_PROFILE := bert_stream_fe
TENSOR_ARENA_SIZE := 11000000

# Use the toolchain's size-optimized Newlib with floating-point printf.
override LDLIBS := --specs=nano.specs -u _printf_float -lm -lstdc++ -lc
