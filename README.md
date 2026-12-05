# RK3588 M5-TTS 与 Hojo-TTS-80M

两个 Demo 均面向 RK3588 Linux AArch64，使用同一套 RKNN Toolkit2 和 Linux Runtime。仓库提供源码、转换脚本及 `rknn-2.5.1/`，模型与音色资产由下文步骤下载或生成。

| Demo | 支持配置 | 入口 |
| --- | --- | --- |
| M5-TTS | VoiceClone 五层完整版和 Lite 三层裁剪版，各支持 FP16、W4A8 Backbone | [M5-TTS](#2-m5-tts) |
| Hojo-TTS-80M | FP16 和 W4A8 流式推理 | [Hojo-TTS-80M](#3-hojo-tts-80m) |

先完成[共用环境](#1-共用环境)，再选择 Demo。[统一验收](#4-性能与精度验收)提供短、中、长句的 RTF 和音质评分方法。

## 1. 共用环境

### 1.1 获取工程和 SDK

在主机克隆以下仓库，也可在 GitHub 使用 **Code → Download ZIP**。

```bash
git clone https://github.com/wyd-3gi/rk3588-M5-TTS-Lite-and-Hojo-TTS-80M.git
cd rk3588-M5-TTS-Lite-and-Hojo-TTS-80M
```

| 文件 | 用途 |
| --- | --- |
| [Toolkit2 2.5.1 wheel](rknn-2.5.1/rknn_toolkit2-2.5.1-cp38-cp38-manylinux_2_17_x86_64.manylinux2014_x86_64.whl) | Python 3.8 的 Linux x86_64 Toolkit wheel |
| [Linux Runtime](rknn-2.5.1/linux-aarch64/librknnrt.so) | Linux AArch64 Runtime，M5 和 Hojo 共用 |
| [Android Runtime](rknn-2.5.1/arm64-v8a/librknnrt.so) | Android arm64-v8a Runtime，由 NDK r18b 按 API 24 构建 |

### 1.2 主机导出和转换环境

主机使用 Linux x86_64、Python 3.10 及 Python 3.8，分别用于 ONNX 导出和 RKNN 转换。命令均在工程根目录执行。模型和中间文件建议预留至少 8 GiB 磁盘空间。

```bash
uname -m                       # 应输出 x86_64
python3.10 --version
python3.8 --version

mkdir -p downloads assets sdk/lib
cp rknn-2.5.1/linux-aarch64/librknnrt.so sdk/lib/
python3.10 -m venv .venv-export
python3.8 -m venv .venv-rknn

.venv-export/bin/python -m pip install 'pip<26'
.venv-export/bin/python -m pip install 'torch==2.8.0' \
    --index-url https://download.pytorch.org/whl/cpu
.venv-export/bin/python -m pip install \
    'transformers==4.57.6' 'huggingface-hub==0.36.0' 'tokenizers==0.22.1' \
    'safetensors>=0.4.3' 'numpy==1.26.4' 'scipy==1.11.4' 'soundfile==0.12.1' \
    'onnx==1.18.0' 'onnxruntime==1.20.1' 'onnxsim==0.4.36' 'librosa==0.9.1'

.venv-rknn/bin/python -m pip install 'pip<25.1'
.venv-rknn/bin/python -m pip install \
    rknn-2.5.1/rknn_toolkit2-2.5.1-cp38-cp38-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
.venv-rknn/bin/python -c 'from importlib.metadata import version; from rknn.api import RKNN; print(version("rknn-toolkit2"))'
```

最后一条命令应打印 `2.5.1`。`sdk/lib/librknnrt.so` 用于板端 Linux 构建与运行。

### 1.3 板端准备

板端需要 Linux AArch64、可访问的 RKNPU 设备和至少 3 GiB 可用空间。以下以 Debian 或 Ubuntu 为例，在板端安装两套 Demo 共用的工具。M5 的 Rust 依赖见第 2.3 节。

```bash
uname -m
ls -l /dev/dri/renderD*
sudo apt-get update
sudo apt-get install -y build-essential cmake libclang-dev libgomp1 pkg-config curl file patch python3 util-linux
```

在主机执行一次源码与 Runtime 传输。将 `BOARD` 改成板端实际 SSH 账号和 IP，并在后续传输命令中沿用该变量。两个 Demo 的模型在各自章节中上传。

```bash
BOARD=user@192.0.2.10
ssh "$BOARD" 'mkdir -p ~/rk3588-tts-bench/build/benchmark'
scp -r Makefile samples.json include src third_party tools hojo sdk "$BOARD:rk3588-tts-bench/"
```

也可用 `adb push` 将相同文件复制到板端项目目录。切换到板端会话后，运行以下命令设置 Runtime 路径。

```bash
cd ~/rk3588-tts-bench
export LD_LIBRARY_PATH="$PWD/sdk/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export RKNN_LOG_LEVEL=1
file sdk/lib/librknnrt.so
```

性能复测前运行 BSP 定频脚本并核对回读。后续命令用 `taskset -c 4-7` 绑定大核。板端没有脚本时可以先做功能验证，性能对比以实际频率为准。

```bash
bash /userdata/scaling_frequency.sh -c rk3588
cat /sys/devices/system/cpu/cpufreq/policy{4,6}/scaling_cur_freq
cat /sys/class/devfreq/*{npu,dmc}/cur_freq
```

## 2. M5-TTS

五层 VoiceClone 和三层 Lite 共用同一套 Backbone、音色和 Codec。FP16 和 W4A8 切换 Backbone，Depth 和 Codec 均保持 FP16。板端接收已归一化的中文文本，输出 24 kHz 单声道 PCM16 WAV。

### 2.1 下载上游源码和模型

Backbone、embedding 和 tokenizer 从 ASLP-lab 的原始 VoiceClone 权重导出。Depth 加载 ZY-2012 公开 PyTorch checkpoint 中的 `decoder.*`，构建三层、FFN 宽度 1024 的学生模型，再导出 ONNX 并转换 RKNN。Codec 使用 ASLP-lab 官方 ONNX 中的 encoder 和缓存版 decoder。

| 下载项 | 所需文件 | 来源 |
| --- | --- | --- |
| 原始 M5-TTS 源码 | 固定到下面的 Git 提交，包含导出代码和验收参考音频 | [ASLP-lab/M5-TTS](https://github.com/ASLP-lab/M5-TTS) |
| 原始 VoiceClone 权重 | `config.json`、`conditioning.json`、`model.safetensors` 和完整 `tokenizer/` | [ASLP-lab/M5-TTS-50M-VoiceClone](https://huggingface.co/ASLP-lab/M5-TTS-50M-VoiceClone) |
| Lite 学生权重 | `pytorch/model.safetensors`，导出只读取其中的三层 Depth 参数 | [HY-2012/M5-TTS-Lite.AXERA](https://huggingface.co/HY-2012/M5-TTS-Lite.AXERA) · [ZY-2012 上游工程](https://github.com/ZY-2012/M5-TTS-Lite.AXERA) |
| 官方 Codec | `codec_encoder.onnx`、`codec_decoder_cached.onnx` | [ASLP-lab/M5-TTS-50M-ONNX](https://huggingface.co/ASLP-lab/M5-TTS-50M-ONNX/tree/main) |

```bash
git clone https://github.com/ASLP-lab/M5-TTS.git downloads/M5-TTS
git -C downloads/M5-TTS checkout 7b82cece14214243c444ae857260b60f41c169b7

.venv-export/bin/hf download ASLP-lab/M5-TTS-50M-VoiceClone \
    --revision 22a225e506c7f107503103fd386092f76af5bc5b \
    --include config.json conditioning.json model.safetensors 'tokenizer/*' \
    --local-dir downloads/voiceclone
.venv-export/bin/hf download HY-2012/M5-TTS-Lite.AXERA pytorch/model.safetensors \
    --revision e512ea9080193d756fdd920c3b1be58612f8f72a --local-dir downloads/lite
.venv-export/bin/hf download ASLP-lab/M5-TTS-50M-ONNX \
    codec_encoder.onnx codec_decoder_cached.onnx \
    --revision 6a009494173b36257c1dc8611625956de08b27f3 --local-dir downloads/codec

ls -lh downloads/voiceclone/{config.json,conditioning.json,model.safetensors} \
    downloads/voiceclone/tokenizer/*.json \
    downloads/lite/pytorch/model.safetensors \
    downloads/codec/{codec_encoder.onnx,codec_decoder_cached.onnx}
```

如果使用浏览器或离线镜像下载，请保留表格中的文件名和目录层级，再运行最后一条检查命令。浏览器下载应使用文件页面的下载按钮，确保大模型是实际权重文件。

### 2.2 导出模型、音色和 RKNN

在主机先导出两个 Depth 的 ONNX、共用 Backbone 和静态 Codec。

```bash
.venv-export/bin/python tools/export_models.py \
    downloads/M5-TTS downloads/voiceclone downloads/lite/pytorch/model.safetensors build/export \
    --full-depth build/depth_full.onnx
.venv-export/bin/python tools/export_open_backbone.py \
    downloads/M5-TTS downloads/voiceclone assets/backbone

.venv-export/bin/python tools/prepare_depth_rknn.py \
    build/export/depth_lite.onnx build/depth_frame.onnx
.venv-export/bin/python tools/prepare_depth_rknn.py \
    build/depth_full.onnx build/depth_full_frame.onnx
.venv-export/bin/python tools/export_static_codec.py \
    downloads/codec/codec_decoder_cached.onnx build/codec

ls -lh assets/backbone/{config.json,model.safetensors} \
    build/{depth_frame.onnx,depth_full_frame.onnx} build/codec/{codec_phase.onnx,rope.npz}
```

`build/export/` 保存中间模型与 embedding 表，`assets/backbone/` 保存板端权重。重新导出前请先将旧的输出目录移开。

使用上游默认音色生成参考条件，随后用交付 Toolkit 转换两个 Depth 和共用 Codec。

```bash
.venv-export/bin/python tools/prepare_voice.py \
    downloads/M5-TTS downloads/codec/codec_encoder.onnx \
    downloads/M5-TTS/assets/aslp_default_voice.wav \
    '猪携带该疾病，然后通过蚊子传染给人类。' build/voice.npz
.venv-export/bin/python tools/prepare_assets.py \
    build/export build/codec/rope.npz build/voice.npz assets --seed 42

.venv-rknn/bin/python tools/convert_rknn.py depth build/depth_frame.onnx assets/depth_frame.rknn
.venv-rknn/bin/python tools/convert_rknn.py depth build/depth_full_frame.onnx build/depth_full_frame.rknn
.venv-rknn/bin/python tools/convert_rknn.py codec build/codec/codec_phase.onnx assets/codec_phase.rknn

ls -lh assets/{depth_frame.rknn,codec_phase.rknn,voice.bin,tokenizer.json,\
text_embeddings.f32,codec_rope.f32,log_noise.f32}
```

### 2.3 构建并运行 FP16

在主机将 Lite 试跑所需的 `assets/` 拷到第 1.3 节准备好的板端目录。

```bash
scp -r assets "$BOARD:rk3588-tts-bench/"
ssh "$BOARD"
```

在板端安装 [Rust](https://www.rust-lang.org/tools/install/)。第一次构建 Backbone 需要从 Cargo 下载依赖。进入项目目录，按第 1.3 节设置 Runtime 环境，再编译并运行短句。

```bash
cd ~/rk3588-tts-bench
. "$HOME/.cargo/env"   # cargo 已在 PATH 中时可跳过
rustup toolchain install 1.95.0 --profile minimal --component rustfmt --component clippy
rustup override set 1.95.0
make all backbone

RUNNER=./third_party/open_rknpu2_lm_infer/target/release/examples/embedding_backbone
taskset -c 4-7 ./build/m5_tts assets "$RUNNER" assets/voice.bin \
    output.wav '你好，欢迎使用语音助手。' 3
file output.wav
```

上面的命令使用三层 Lite。五层完整版和两种 W4A8 配置使用第 2.4 节生成的目录，通过第 4.2 节的脚本运行。命令每轮打印计时，最后一轮输出 WAV，`eos=1` 表示正常结束。验收文本见 [M5 samples.json](samples.json)。

### 2.4 准备完整版和 W4A8 验收

完整版采用 G256 FFN 配置，裁剪版采用 G128 GPTQ down 投影配置。在主机组装两个 Depth 的测试目录并生成 Lite GPTQ 权重。

```bash
BENCH=build/benchmark
mkdir -p "$BENCH"/m5/{shared,full,lite}
cp -a assets/backbone "$BENCH/m5/shared/"
cp assets/{codec_phase.rknn,codec_rope.f32,log_noise.f32,text_embeddings.f32,tokenizer.json,voice.bin} "$BENCH/m5/shared/"
cp assets/depth_frame.rknn "$BENCH/m5/lite/depth_frame.rknn"
cp build/depth_full_frame.rknn "$BENCH/m5/full/depth_frame.rknn"
cp samples.json "$BENCH/m5/texts.json"
.venv-export/bin/python tools/calibrate_m5_w4a8.py downloads/M5-TTS \
    assets/backbone/model.safetensors build/export build/voice.npz "$BENCH/m5/lite/gptq-g128-d0.03"
```

在主机把资产同步到同一个板端目录，随后在板端构建 W4A8 runner。此目标同时构建 Hojo 共用的分组 W4A8 原生后端。 [M5 W4A8 源码补丁](tools/patches/m5-w4a8-runner.patch)

```bash
scp -r build/benchmark/m5 "$BOARD:rk3588-tts-bench/build/benchmark/"
ssh "$BOARD"
cd ~/rk3588-tts-bench
make backbone-w4a8
```

### 2.5 更换参考音色

在主机准备短参考 WAV 和对应的准确逐字稿，生成单独的音色包。

```bash
mkdir -p build/voice-assets assets/voices

prepare_voice_pack() {
    local voice_id="$1" reference_wav="$2" transcript="$3"
    .venv-export/bin/python tools/prepare_voice.py \
        downloads/M5-TTS downloads/codec/codec_encoder.onnx \
        "$reference_wav" "$transcript" "build/${voice_id}.npz" &&
    .venv-export/bin/python tools/prepare_assets.py \
        build/export build/codec/rope.npz "build/${voice_id}.npz" build/voice-assets --seed 42 &&
    cp build/voice-assets/voice.bin "assets/voices/${voice_id}.bin"
}

prepare_voice_pack speaker_a reference-a.wav '这里填写参考录音甲的实际逐字稿。'
prepare_voice_pack speaker_b reference-b.wav '这里填写参考录音乙的实际逐字稿。'
```

将 `assets/voices/` 同步到板端，运行时把第三个参数 `assets/voice.bin` 换成所需音色包。更换 seed 时重新生成 `log_noise.f32`。

## 3. Hojo-TTS-80M

FP16 和 W4A8 共用 FP16 Attention、KV、词表输出头和三核 RKNN Decoder。W4A8 在 Backbone 投影使用校准后的 INT4 权重和动态 INT8 激活，down 投影按 K=512 分组。单 KV head 的 Backbone Attention 使用一核。输出为 24 kHz 单声道 float32 WAV。

### 3.1 下载上游模型和参考音频

使用下方固定版本。参考音频为上游的 `assets/zh1.wav`，验收文本见 [Hojo samples.json](hojo/samples.json)。

```bash
git clone https://github.com/HojoAI/Hojo-TTS-Light.git downloads/Hojo-TTS-Light
git -C downloads/Hojo-TTS-Light checkout 3b89b2391dfd3b03438e4fe6bc7d72c0f8b4f989
.venv-export/bin/hf download HojoAI/Hojo-TTS-Light \
    --revision d9c02af95496b6363b44944326d71491ab8905b0 --local-dir downloads/hojo-models \
    config.json tokenizer.json tokenizer_config.json Hojo-TTS-Light-voice.npz \
    Hojo-TTS-Light-llm.onnx Hojo-TTS-Light-encoder.onnx Hojo-TTS-Light-speaker.onnx \
    Hojo-TTS-Light-decoder.onnx
```

### 3.2 导出 FP16 Backbone、音色和 Decoder

在主机从公开 ONNX 还原 Backbone 权重，生成参考音色及四个测试输入，并把 Decoder 转成七个 FP16 静态帧桶。

```bash
MODEL=downloads/hojo-models
UPSTREAM=downloads/Hojo-TTS-Light/Hojo-TTS-Light-80M
ASSETS=build/benchmark/hojo
mkdir -p "$ASSETS"

.venv-export/bin/python hojo/tools/extract_qwen3.py "$MODEL" build/hojo-weights
.venv-export/bin/python hojo/tools/export_native_lm.py build/hojo-weights "$ASSETS/lm-fp16-source.bin"
.venv-export/bin/python hojo/tools/prepare_reference.py \
    "$MODEL" "$UPSTREAM/onnx_model.py" "$UPSTREAM/assets/zh1.wav" "$ASSETS"

for frames in 20 44 68 92 116 254 255; do
  .venv-export/bin/python hojo/tools/prepare_decoder.py "$MODEL/Hojo-TTS-Light-decoder.onnx" \
    "build/hojo-static/$frames/decoder.onnx" --upstream "$UPSTREAM/onnx_model.py" \
    --tokens "$frames" --all-valid --simplify
done
.venv-export/bin/python hojo/tools/rewrite_decoder.py \
    build/hojo-static build/hojo-onnx --tokens 20 44 68 92 116 254 255
.venv-rknn/bin/python hojo/tools/convert_decoder.py \
    build/hojo-onnx "$ASSETS/decoder" --tokens 20 44 68 92 116 254 255
```

将生成的模型拷到第 1.3 节的板端目录。若同一份源码已在第 2.4 节构建了 Hojo 程序，可直接复用。FP16 可接着运行第 3.4 节。

```bash
scp -r build/benchmark/hojo "$BOARD:rk3588-tts-bench/build/benchmark/"
ssh "$BOARD"
cd ~/rk3588-tts-bench
test -x build/hojo/hojo_tts || make hojo
```

### 3.3 生成 W4A8 权重

在板端使用 FP16 Backbone 采集短、中句的投影输入。先按第 1.3 节设置 Runtime 路径。

```bash
ASSETS=build/benchmark/hojo
taskset -c 4-7 build/hojo/hojo_tts --capture \
    "$ASSETS" build/hojo-calibration "$ASSETS/prompts/short.bin" "$ASSETS/prompts/medium.bin"
```

退出 SSH 后，在主机取回校准输入，生成 `g0/` 和 `g512/` 并同步到板端。

```bash
scp -r "$BOARD:rk3588-tts-bench/build/hojo-calibration" build/
ASSETS=build/benchmark/hojo
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 .venv-export/bin/python hojo/tools/calibrate_weights.py \
    "$ASSETS/lm-fp16-source.bin" build/hojo-calibration "$ASSETS"
scp -r "$ASSETS/g0" "$ASSETS/g512" "$BOARD:rk3588-tts-bench/build/benchmark/hojo/"
```

### 3.4 板端运行

在板端项目目录选择一种精度，并按第 1.3 节设置 Runtime 路径。运行 W4A8 前完成第 3.3 节。

```bash
MODE=fp16        # 可改为 w4a8
ASSETS=build/benchmark/hojo
taskset -c 4-7 ./hojo/run.sh "$MODE" ./build/hojo/hojo_tts     "$ASSETS" "$ASSETS/prompts/official.bin" "build/hojo/out/$MODE" 3
```

程序预热一轮，随后输出逐轮 PCM、WAV 和 JSON 计时。自行生成文本输入时，可查看 `hojo/tools/prepare_prompt.py --help`。若短尾部需要额外帧桶，用第 3.2 节的三个工具按报告的帧数导出和转换。

## 4. 性能与精度验收

### 4.1 参考结果

六种配置都用“今天的天气很好，我们沿着河边慢慢走，看看桥上的风景。”作为同文本样本。主机用交付的 Toolkit 2.5.1 wheel 转换模型，板端使用 `rknn-2.5.1/linux-aarch64/librknnrt.so`。单请求执行，CPU 绑核 4–7，大核频率为 2,352 MHz，NPU 为 1,000 MHz，DDR 为 2,112 MHz。耗时和 RTF 均取三轮中位数。

| 模型 | 精度 | 首段 PCM | 合成耗时 | 同文本 RTF | CAM++ 音色余弦 | Whisper CER | 短句 RTF | 中句 RTF | 长句 RTF |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M5 VoiceClone 完整版（五层 Depth） | FP16 | 281 ms | 4.684 s | 0.839 | 0.5848 | 0%（0/23） | 0.892 | 0.839 | 0.824 |
| M5 VoiceClone 完整版（五层 Depth） | W4A8 | 281 ms | 4.670 s | 0.837 | 0.5794 | 0%（0/23） | 0.868 | 0.837 | 0.819 |
| M5 Lite 裁剪版（三层 Depth） | FP16 | 184 ms | 1.997 s | 0.534 | 0.4837 | 4.35%（1/23） | 0.583 | 0.534 | 0.518 |
| M5 Lite 裁剪版（三层 Depth） | W4A8 | 183 ms | 2.129 s | 0.535 | 0.4553 | 0%（0/23） | 0.561 | 0.535 | 0.515 |
| Hojo-TTS-80M | FP16 | 477.52 ms | 2.660 s | 0.5216 | 0.9048 | 0%（0/23） | 0.5674 | 0.5512 | 0.5095 |
| Hojo-TTS-80M | W4A8 | 362.90 ms | 1.775 s | 0.3495 | 0.9173 | 0%（0/23） | 0.3849 | 0.3701 | 0.3413 |

首段 PCM、合成耗时、同文本 RTF、CAM++ 和 CER 对应同文本样本。右侧三列分别列出各自短句、中句和长句的 RTF 中位数。M5 的中句就是同文本样本，Hojo 的中句是另一条测试文本。RTF 按实际音频时长计算。M5 计时从提示准备完成到合成结束，Hojo 从缓存条件开始计到最后一块流式 PCM。两者的计时均排除模型加载和主机前端。

CER 使用 Whisper base 中文转写，统一简繁并去除标点后计算。M5 使用默认音色，Hojo 使用官方中文示例 A。CAM++ 与各自参考音频比较，适合同一模型系列内的精度对照。参考音色由主机重新编码，浮点舍入可能使 PCM 和 CAM++ 末位有差异。

### 4.2 统一板端计时

M5 先完成第 2.3–2.4 节，Hojo 先完成第 3.2–3.3 节。以下在板端执行，先按第 1.3 节定频并保存频率回读。要单独验收一个 Demo，把 `FAMILY` 改为 `m5` 或 `hojo`。

```bash
FAMILY=all
BENCH=build/benchmark
mkdir -p "$BENCH/bin"
if [ "$FAMILY" != hojo ]; then
    cp build/m5_tts "$BENCH/bin/"
    cp third_party/open_rknpu2_lm_infer/target/release/examples/embedding_backbone "$BENCH/bin/m5-backbone-fp16"
    cp build/m5-w4a8/release/examples/embedding_backbone "$BENCH/bin/m5-backbone-w4a8"
fi
if [ "$FAMILY" != m5 ]; then
    mkdir -p "$BENCH/bin/hojo"
    cp build/hojo/{hojo_tts,librk_npu_matmul.so} "$BENCH/bin/hojo/"
fi
python3 tools/reproduce_benchmark.py run "$BENCH" sdk/lib/librknnrt.so "results-$FAMILY" --family "$FAMILY"
```

脚本每条文本默认跑三轮，输出逐轮日志、WAV 和 `timings.json`。M5 的 `medium` 和 Hojo 的 `official` 对应表中的同文本数据。各自的短、中、长句对应 `short`、`medium`、`long`。

### 4.3 统一音质评分

退出 SSH，在主机拷回对应的结果目录。主机需要 FFmpeg。将 `FAMILY` 设为本次验收使用的同一值。

```bash
FAMILY=all
scp -r "$BOARD:rk3588-tts-bench/results-$FAMILY" .
```

```bash
python3.10 -m venv .venv-eval
.venv-eval/bin/python -m pip install \
    'torch==2.8.0' 'torchaudio==2.8.0' --index-url https://download.pytorch.org/whl/cpu
.venv-eval/bin/python -m pip install \
    'numpy==1.26.4' 'librosa==0.9.1' 'soundfile==0.12.1' \
    'funasr==1.0.30' 'openai-whisper==20231117' 'opencc-python-reimplemented==0.1.7'

EVAL=build/benchmark/evaluation
mkdir -p "$EVAL"
.venv-export/bin/hf download funasr/campplus \
    config.yaml configuration.json campplus_cn_common.bin \
    --revision e4b6ede7ce16997aff4ae69fbca1f0175e2afede --local-dir "$EVAL/campplus"
.venv-eval/bin/python -c 'import whisper; whisper.load_model("base", device="cpu", download_root="build/whisper")'
cp build/whisper/base.pt "$EVAL/whisper-base.pt"
if [ -f downloads/M5-TTS/assets/aslp_default_voice.wav ]; then
    cp downloads/M5-TTS/assets/aslp_default_voice.wav "$EVAL/m5-reference.wav"
fi
if [ -f downloads/Hojo-TTS-Light/Hojo-TTS-Light-80M/assets/zh1.wav ]; then
    cp downloads/Hojo-TTS-Light/Hojo-TTS-Light-80M/assets/zh1.wav "$EVAL/hojo-reference.wav"
fi
.venv-eval/bin/python tools/reproduce_benchmark.py score build/benchmark "results-$FAMILY"
```

`results-$FAMILY/results.json` 汇总计时、CAM++、Whisper 转写、字错数和 CER。实际 RTF 受板级驱动、频率、编译器和温度影响。

## 5. 常见问题与源码许可

| 现象 | 检查方法 |
| --- | --- |
| wheel 提示平台或 Python 不匹配 | 主机应为 Linux x86_64，转换环境应使用 Python 3.8。 |
| RKNN 转换提示缺少融合算子 | 安装第 1 节的 Toolkit wheel，并按模型章节的命令使用对应的 ONNX 与转换参数。 |
| 板端找不到 `librknnrt.so` 或 NPU | 核对 `sdk/lib/`、`LD_LIBRARY_PATH`，以及 RKNPU 驱动和 `/dev/dri/renderD*` 的访问权限。 |
| 发音异常或句子过早截断 | 核对参考音频与逐字稿，先用短句验证。M5 的 `eos=0` 表示达到设定的生成帧上限。 |

如遇到软件问题，可通过 Redmine 向 Rockchip 提交。

`third_party/open_rknpu2_lm_infer/` 基于上游提交 `ebdc09671a3bce1fb19e638e9435d6188a947192`，原生算子库基于 `b5133bb0ec6e630bc1a8688701e517d43c785a9b`。对应许可和第三方声明随源码提供。

- [open_rknpu2_lm_infer 上游](https://github.com/happyme531/open_rknpu2_lm_infer)
- [rknpu2_matmul_open 上游](https://github.com/happyme531/rknpu2_matmul_open)
- [随源码附带的许可证](third_party/open_rknpu2_lm_infer/LICENSE)
- [原生算子库第三方声明](third_party/open_rknpu2_lm_infer/native/rk_npu_matmul/THIRD_PARTY_NOTICES.md)
