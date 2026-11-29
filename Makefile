CC ?= cc
CFLAGS ?= -O2
BUILD ?= build
RKNN_SDK ?= sdk
RKNN_RUNTIME ?= $(RKNN_SDK)/lib/librknnrt.so

.PHONY: all backbone
all: $(BUILD)/m5_tts

$(BUILD)/m5_tts: src/m5_tts.c include/rknn_api.h $(RKNN_RUNTIME)
	mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -std=c11 -Wall -Wextra -Werror -Iinclude $< $(RKNN_RUNTIME) -lm -o $@

backbone:
	cd third_party/open_rknpu2_lm_infer && cargo build \
		--locked --release --no-default-features --features model-llama --example embedding_backbone
