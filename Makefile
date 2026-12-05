CC ?= cc
CFLAGS ?= -O2
BUILD ?= build
RKNN_SDK ?= sdk
RKNN_RUNTIME ?= $(RKNN_SDK)/lib/librknnrt.so

.PHONY: all backbone backbone-w4a8 hojo
all: $(BUILD)/m5_tts

$(BUILD)/m5_tts: src/m5_tts.c include/rknn_api.h $(RKNN_RUNTIME)
	mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -std=c11 -Wall -Wextra -Werror -Iinclude $< $(RKNN_RUNTIME) -lm -o $@

backbone:
	cd third_party/open_rknpu2_lm_infer && cargo build \
		--locked --release --no-default-features --features model-llama --example embedding_backbone

backbone-w4a8: hojo
	mkdir -p "$(BUILD)/m5-w4a8-source"
	tar -C third_party/open_rknpu2_lm_infer --exclude=target -cf - . | tar -xf - -C "$(BUILD)/m5-w4a8-source"
	patch --batch -d "$(BUILD)/m5-w4a8-source" -p1 < tools/patches/m5-w4a8-runner.patch
	RK_NPU_MATMUL_ROOT="$(abspath $(BUILD)/hojo/backend-source)" \
		CARGO_TARGET_DIR="$(abspath $(BUILD)/m5-w4a8)" cargo build \
		--manifest-path "$(BUILD)/m5-w4a8-source/Cargo.toml" \
		--locked --release --no-default-features --features model-llama --example embedding_backbone

hojo:
	./hojo/build.sh "$(RKNN_RUNTIME)" "$(BUILD)/hojo"
