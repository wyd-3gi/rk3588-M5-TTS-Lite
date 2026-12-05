# RK3588 M5-TTS 与 Hojo-TTS-80M

适用于 RK3588 Linux AArch64。M5 验收覆盖五层 Depth 的 VoiceClone 完整版与三层 Depth 的 Lite 裁剪版。Hojo-TTS-80M 提供 FP16 和 W4A8 流式推理。两套 Demo 共用交付版 Linux Runtime，输出 24 kHz 单声道 WAV。

复测全部六种配置，从[验收复现](#83-验收复现)开始。第 1–7 节介绍 M5 Lite FP16 的模型转换、构建和运行，第 9 节介绍 Hojo 部署。

## 1. 检查交付文件和环境

克隆本仓库或在 GitHub 选择 **Code → Download ZIP**。源码和 [rknn-2.5.1](rknn-2.5.1/) 随仓库提供。模型、量化权重、测试输入与评分模型按后续步骤下载或生成。

```bash
git clone https://github.com/wyd-3gi/rk3588-M5-TTS-Lite-and-Hojo-TTS-80M.git
cd rk3588-M5-TTS-Lite-and-Hojo-TTS-80M
```

| 文件 | 用途 |
| --- | --- |
| 工程根目录 | M5 导出脚本、板端 C 程序和 Backbone 构建源码 |
| [Toolkit2 2.5.1 wheel](rknn-2.5.1/rknn_toolkit2-2.5.1-cp38-cp38-manylinux_2_17_x86_64.manylinux2014_x86_64.whl) | Python 3.8 的 Linux x86_64 Toolkit wheel |
| [Linux Runtime](rknn-2.5.1/linux-aarch64/librknnrt.so) | Linux AArch64 Runtime，M5 和 Hojo 共用 |
| [Android Runtime](rknn-2.5.1/arm64-v8a/librknnrt.so) | Android arm64-v8a Runtime，由 NDK r18b 按 API 24 构建 |

源码导出需要 Git、Python 3.10、Python 3.8 及对应的 `venv` 模块。ONNX 模型在 CPU 上导出。板端需要 Linux AArch64、可访问的 RKNPU 设备，以及可安装构建依赖的环境。第一次部署需要下载模型和 Cargo 依赖，建议主机预留至少 8 GiB 磁盘空间，板端预留至少 3 GiB。完成编译和拷贝后，板端合成可离线运行，无需 Python。

以下命令在**主机**的工程根目录执行。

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
    'onnx==1.18.0' 'onnxruntime==1.20.1' 'onnxsim==0.4.36'

.venv-rknn/bin/python -m pip install 'pip<25.1'
.venv-rknn/bin/python -m pip install \
    rknn-2.5.1/rknn_toolkit2-2.5.1-cp38-cp38-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
.venv-rknn/bin/python -c 'from importlib.metadata import version; from rknn.api import RKNN; print(version("rknn-toolkit2"))'
```

最后一条命令应打印 `2.5.1`。后续命令均在 Demo 根目录执行。

## 2. 在主机下载源码和原始权重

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

## 3. 在主机导出 Backbone 和 ONNX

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

`build/export/` 保存中间 ONNX 和 embedding 表，`assets/backbone/` 是板端直接加载的权重。两个导出脚本要求各自的输出目录尚不存在。需要重新导出时，先将旧的 `build/export/` 和 `assets/backbone/` 移到其他位置，再执行对应命令。

## 4. 在主机生成固定音色与 RKNN

先用随上游源码提供的参考 WAV 和对应逐字稿生成音色包，便于与本指南的板测条件对照。合成文本在板端运行时另外输入。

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



### 4.1 准备多个音色

每个音色用一段参考录音和它的准确逐字稿，在主机上一次性生成独立的 `.bin` 音色包。建议先用 3–4 秒、背景安静的单人 WAV。希望保留某种语气时，可选用带该语气的参考录音，另存一份音色包。参考逐字稿填写录音里实际说的话，待合成文本在板端命令里单独传入。

在主机的 Demo 根目录执行。将下面两个 WAV 路径和逐字稿换成自己的素材。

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

打包第 5 节的 `assets/` 时会一并带上 `assets/voices/`。已部署过时，只需把新增的 `.bin` 文件复制到板端的 `assets/voices/`。所有音色共用同一套 Depth、Codec、Backbone 和其余运行资产，切换方法见第 6.1 节。板端只需要生成好的音色包。

更换 seed 时重跑 `prepare_assets.py`，并更新板端的 `assets/log_noise.f32`。

## 5. 拷贝部署文件并在板端编译

在**主机**打包运行所需的文件。下面以 SSH 为例，将 `user@192.0.2.10` 改为板端账号和 IP。

```bash
tar -czf build/rk3588-deploy.tar.gz \
    README.md Makefile samples.json include src third_party assets sdk
BOARD=user@192.0.2.10
scp build/rk3588-deploy.tar.gz "$BOARD:~/"
ssh "$BOARD"
```

也可以用 `adb push build/rk3588-deploy.tar.gz /userdata/` 传输，然后在 `adb shell` 中将以下解包命令的归档路径替换为 `/userdata/rk3588-deploy.tar.gz`。

在**板端**执行以下命令。使用 Debian 或 Ubuntu 系统时，可用下面的 `apt-get` 命令安装编译依赖。已安装对应依赖时可跳过安装命令。

```bash
uname -m                       # 应输出 aarch64
ls -l /dev/dri/renderD*         # 确认存在 render 节点并检查当前账号权限
mkdir -p "$HOME/rk3588-M5-TTS-Lite"
tar -xzf "$HOME/rk3588-deploy.tar.gz" -C "$HOME/rk3588-M5-TTS-Lite"
cd "$HOME/rk3588-M5-TTS-Lite"
file sdk/lib/librknnrt.so       # 应显示 ELF 64-bit、ARM aarch64

sudo apt-get update
sudo apt-get install -y build-essential cmake libclang-dev libgomp1 pkg-config curl file patch python3 util-linux
```

通过 [Rust 官方安装说明](https://rust-lang.org/tools/install/) 安装 rustup。初始化后在板端执行以下步骤，第一次编译 `make backbone` 需要连接 Cargo 依赖源。

```bash
. "$HOME/.cargo/env"           # 如果 cargo 已在 PATH 中，可跳过
rustup toolchain install 1.95.0 --profile minimal --component rustfmt --component clippy

make
make backbone
test -x build/m5_tts
test -x third_party/open_rknpu2_lm_infer/target/release/examples/embedding_backbone
```

## 6. 在板端合成并验证 WAV

先验证短句。验收使用板端 BSP 提供的定频脚本，并通过 `taskset` 将进程绑到 CPU 4–7。若系统未提供定频脚本，可以先验证功能，记录实际频率后再比较性能。

```bash
cd "$HOME/rk3588-M5-TTS-Lite"
if [ -x /userdata/scaling_frequency.sh ]; then
    /userdata/scaling_frequency.sh -c rk3588
fi
export LD_LIBRARY_PATH="$PWD/sdk/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export RKNN_LOG_LEVEL=1

RUNNER=./third_party/open_rknpu2_lm_infer/target/release/examples/embedding_backbone
taskset -c 4-7 ./build/m5_tts assets "$RUNNER" assets/voice.bin \
    output.wav '你好，欢迎使用语音助手。' 3
file output.wav
```

命令参数依次为资产目录、Backbone 可执行文件、音色包、输出 WAV、待合成文本、可选的重复次数。重复次数默认为 1，可设为 1–100。使用 3 轮测性能时，每轮会打印耗时，最后一轮写入 `output.wav`。成功时日志应包含 `eos=1`，WAV 应为 24 kHz、单声道、PCM16。退出 SSH 回到**主机**后，用以下命令取回试听，SSH 账号和 IP 沿用第 5 节。

```bash
scp "$BOARD:~/rk3588-M5-TTS-Lite/output.wav" ./output.wav
```

使用 ADB 时，在主机执行 `adb pull`，源路径为板端 `$HOME/rk3588-M5-TTS-Lite/output.wav` 的实际绝对路径。其余验收文本见 [samples.json](samples.json)，将运行命令中的待合成文本和输出文件名替换后即可逐条复测。

| 日志字段 | 含义 |
| --- | --- |
| `audio_s`、`elapsed_s` | 音频时长、合成耗时。模型加载、分词、参考状态预热和 WAV 写盘在计时之外 |
| `rtf` | 合成耗时除以音频时长。小于 1 表示合成速度快于播放 |
| `first_pcm_s` | 合成开始到首段 PCM 就绪的时间 |
| `backbone_s`、`depth_s`、`codec_s` | 各模块在本轮内的累计耗时 |
| `eos` | `1` 表示正常结束，`0` 表示已达到 250 帧上限，可分句合成 |

### 6.1 切换音色

沿用第 6 节的运行环境和 `RUNNER` 变量。第三个参数指定音色包路径。下面用同一句话合成两个音色，分别保存。

```bash
taskset -c 4-7 ./build/m5_tts assets "$RUNNER" assets/voices/speaker_a.bin \
    output-a.wav '你好，欢迎使用语音助手。'
taskset -c 4-7 ./build/m5_tts assets "$RUNNER" assets/voices/speaker_b.bin \
    output-b.wav '你好，欢迎使用语音助手。'
```

### 6.2 常见问题

| 现象 | 检查方法 |
| --- | --- |
| wheel 提示平台或 Python 版本不匹配 | 在 Linux x86_64 上用 `.venv-rknn/bin/python --version` 确认是 Python 3.8 |
| 转换提示缺少融合算子 | 核对第 1 节的 Toolkit 版本和第 3 节导出的 ONNX 路径，分别使用正确的 `depth` 和 `codec` 转换参数 |
| 启动时找不到 `librknnrt.so`，或模型加载失败 | 在板端检查 `file sdk/lib/librknnrt.so`，导出 `LD_LIBRARY_PATH` 后用 `ldd build/m5_tts` 核对加载路径。确保两个 RKNN 和 Runtime 来自本指南的同一套交付版本 |
| Backbone 无法打开 NPU | 检查板端 RKNPU 驱动和 `/dev/dri/renderD*`，确认当前运行账号有访问权限 |
| 音色包无效、读音异常或过早截断 | 检查参考 WAV 和逐字稿是否对应，将文本中的数字、缩写等预先改写为期望读法，并用短句重试。Backbone 上下文上限为 2,048 行，包含提示与生成余量 |

如遇到软件问题，可通过 Redmine 向 Rockchip 提交。

## 7. Backbone 来源


`third_party/open_rknpu2_lm_infer/` 基于上游提交 `ebdc09671a3bce1fb19e638e9435d6188a947192`。目录内包含本次使用的 embedding 驱动 Llama、IOMMU domain 选择以及 FP16 投影接入。Demo 增加了 tokenizer 子命令，构建只启用 Llama 并生成一个 embedding runner。原生算子库固定在 `b5133bb0ec6e630bc1a8688701e517d43c785a9b`，嵌入它的库源码与许可文件。保留了上游 AGPL-3.0-only 许可证和第三方声明，包括算子库对 allbilly/rk3588 改编片段的权限状态说明。

- [open_rknpu2_lm_infer 上游](https://github.com/happyme531/open_rknpu2_lm_infer)
- [rknpu2_matmul_open 上游](https://github.com/happyme531/rknpu2_matmul_open)
- [随源码附带的许可证](third_party/open_rknpu2_lm_infer/LICENSE)
- [原生算子库第三方声明](third_party/open_rknpu2_lm_infer/native/rk_npu_matmul/THIRD_PARTY_NOTICES.md)

## 8. RK3588 性能与精度

### 8.1 同文本验收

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

CER 使用 Whisper base 中文转写，统一简繁并去除标点后计算。M5 使用默认音色，Hojo 使用官方中文示例 A。CAM++ 与各自参考音频比较，适合同一模型系列内的精度对照。第 8.3 节提供板端计时和主机音频评分命令。参考音色由主机重新编码，浮点舍入可能使 PCM 和 CAM++ 末位有差异。

### 8.2 精度配置

M5 的 Depth 和 Codec 保持 FP16。M5 W4A8 在 Backbone 中启用选定层的量化投影，完整版采用 G256 FFN 配置，裁剪版采用 G128 GPTQ down 投影配置。两种 Depth RKNN 由第 3–4 节生成。第 5 节的 `make backbone` 构建 FP16 runner，第 8.3 节生成 GPTQ 权重并构建 W4A8 runner。W4A8 runner 的源码增量位于 [M5 W4A8 补丁](tools/patches/m5-w4a8-runner.patch)，配合 Hojo 的分组 W4A8 原生后端。

Hojo W4A8 使用分组 Backbone 投影，Attention、KV、输出头与流式 Decoder 保持 FP16。Hojo 的 FP16 和 W4A8 共用同一个启动脚本和 Decoder 帧桶。 [第 9 节](#9-hojo-tts-80m)

### 8.3 验收复现

在 Linux 主机完成第 1–4 节。再执行以下命令，组装 M5 测试目录并从公开权重重新生成 Lite 的 G128 GPTQ 权重。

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

按[第 9.2 节](#92-导出-backbone音色和-rknn-decoder)和[第 9.3 节](#93-板端采集与-w4a8-量化)生成 `build/benchmark/hojo/`。完成后在主机执行以下命令，将 `BOARD` 改为板端实际账号和 IP。

```bash
BOARD=user@192.0.2.10
ssh "$BOARD" 'mkdir -p ~/rk3588-tts-bench/build'
scp -r Makefile include src third_party tools hojo sdk "$BOARD:rk3588-tts-bench/"
scp -r build/benchmark "$BOARD:rk3588-tts-bench/build/"
ssh "$BOARD"
```

板端安装 `python3`、`patch` 和 `util-linux`，构建依赖沿用第 5 节。确认配套 Linux Runtime 已放到 `sdk/lib/`。

```bash
cd ~/rk3588-tts-bench
make
make backbone
make backbone-w4a8

BENCH=build/benchmark
mkdir -p "$BENCH/bin/hojo"
cp build/m5_tts "$BENCH/bin/"
cp third_party/open_rknpu2_lm_infer/target/release/examples/embedding_backbone "$BENCH/bin/m5-backbone-fp16"
cp build/m5-w4a8/release/examples/embedding_backbone "$BENCH/bin/m5-backbone-w4a8"
cp build/hojo/{hojo_tts,librk_npu_matmul.so} "$BENCH/bin/hojo/"

bash /userdata/scaling_frequency.sh -c rk3588
cat /sys/devices/system/cpu/cpufreq/policy{4,6}/scaling_cur_freq
cat /sys/class/devfreq/*{npu,dmc}/cur_freq
python3 tools/reproduce_benchmark.py run "$BENCH" sdk/lib/librknnrt.so results
```

脚本默认各跑三轮，生成逐轮日志、WAV 和 `results/timings.json`。M5 的 `medium` 和 Hojo 的 `official` 对应发布表的同文本成绩，短、中、长句对应 `short`、`medium`、`long`。可用 `--family m5` 或 `--family hojo` 单独测一个系列，同时指定独立结果目录。

将板端的 `results/` 拷回主机源码目录。主机需要 FFmpeg。在主机下载公开评分模型并计算精度。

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
cp downloads/M5-TTS/assets/aslp_default_voice.wav "$EVAL/m5-reference.wav"
cp downloads/Hojo-TTS-Light/Hojo-TTS-Light-80M/assets/zh1.wav "$EVAL/hojo-reference.wav"
.venv-eval/bin/python tools/reproduce_benchmark.py score build/benchmark results
```

`results/results.json` 汇总计时、CAM++、Whisper 转写、字错数和 CER。实际 RTF 受板级驱动、频率、编译器和温度影响。

## 9. Hojo-TTS-80M

### 9.1 下载模型与准备环境

FP16 模式使用 FP16 Backbone 投影。W4A8 使用校准后的 INT4 权重和动态 INT8 激活，down 投影按 K=512 分组。两种模式共用 FP16 Attention、KV、词表输出头和三核 RKNN Decoder。单 KV head 的 Backbone Attention 使用一核。

| 资产 | 版本 |
| --- | --- |
| Hojo ONNX 模型 | [HojoAI/Hojo-TTS-Light，d9c02af](https://huggingface.co/HojoAI/Hojo-TTS-Light/tree/d9c02af95496b6363b44944326d71491ab8905b0) |
| Hojo 预处理和参考音频 | [Hojo-TTS-Light-80M，3b89b23](https://github.com/HojoAI/Hojo-TTS-Light/tree/3b89b2391dfd3b03438e4fe6bc7d72c0f8b4f989/Hojo-TTS-Light-80M) |
| RKNN Toolkit2 | 仓库 [rknn-2.5.1](rknn-2.5.1/) 目录中的 Linux x86_64 Python 3.8 wheel |
| Linux Runtime | `rknn-2.5.1/linux-aarch64/librknnrt.so` |

按[第 1 节的环境准备步骤](#1-检查交付文件和环境)创建导出和转换环境。在主机的源码根目录下载固定版本。参考音频为上游的 `assets/zh1.wav`，验收文本见 [Hojo 测试文本](hojo/samples.json)。

```bash
.venv-export/bin/python -m pip install 'librosa==0.9.1'
git clone https://github.com/HojoAI/Hojo-TTS-Light.git downloads/Hojo-TTS-Light
git -C downloads/Hojo-TTS-Light checkout 3b89b2391dfd3b03438e4fe6bc7d72c0f8b4f989
.venv-export/bin/hf download HojoAI/Hojo-TTS-Light \
    --revision d9c02af95496b6363b44944326d71491ab8905b0 --local-dir downloads/hojo-models \
    config.json tokenizer.json tokenizer_config.json Hojo-TTS-Light-voice.npz \
    Hojo-TTS-Light-llm.onnx Hojo-TTS-Light-encoder.onnx Hojo-TTS-Light-speaker.onnx \
    Hojo-TTS-Light-decoder.onnx
```

### 9.2 导出 Backbone、音色和 RKNN Decoder

在主机从公开 ONNX 还原 Backbone 权重，生成原生 FP16 容器、参考音色和四个测试输入。Decoder 转为七个 FP16 RKNN 静态帧桶。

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

### 9.3 板端采集与 W4A8 量化

板端安装 C/C++ 编译器、CMake、`patch` 和 `libgomp1`。先在主机把源码、Linux Runtime 和模型上传到 RK3588。以下以 SSH 为例，`BOARD` 改为板端实际账号和 IP。

```bash
BOARD=user@192.0.2.10
ssh "$BOARD" 'mkdir -p ~/rk3588-tts-bench/build/benchmark'
scp -r Makefile include third_party hojo sdk "$BOARD:rk3588-tts-bench/"
scp -r build/benchmark/hojo "$BOARD:rk3588-tts-bench/build/benchmark/"
ssh "$BOARD"
```

在板端编译，并用 FP16 Backbone 采集短、中句的投影输入。FP16 模式可直接使用第 9.4 节的运行命令。

```bash
cd ~/rk3588-tts-bench
make hojo
export LD_LIBRARY_PATH="$PWD/sdk/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ASSETS=build/benchmark/hojo
taskset -c 4-7 build/hojo/hojo_tts --capture \
    "$ASSETS" build/hojo-calibration "$ASSETS/prompts/short.bin" "$ASSETS/prompts/medium.bin"
```

退出 SSH 后回到主机，用同一 `BOARD` 取回校准数据。生成 `g0/` 和 `g512/` 后，再上传到板端。

```bash
scp -r "$BOARD:rk3588-tts-bench/build/hojo-calibration" build/
ASSETS=build/benchmark/hojo
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 .venv-export/bin/python hojo/tools/calibrate_weights.py \
    "$ASSETS/lm-fp16-source.bin" build/hojo-calibration "$ASSETS"
scp -r "$ASSETS/g0" "$ASSETS/g512" "$BOARD:rk3588-tts-bench/build/benchmark/hojo/"
ssh "$BOARD"
```

自备文本可用 `hojo/tools/prepare_prompt.py --help` 查看参数。参考条件由 `prepare_reference.py` 生成 `voice-profile.npz`。短尾部若需要额外的精确帧桶，用第 9.2 节命令为报告的帧数导出并转换；三个脚本均支持指定帧数。

### 9.4 板端运行

在板端运行。模型、文本和音色来自第 9.2 节，W4A8 权重来自第 9.3 节。

```bash
cd ~/rk3588-tts-bench
bash /userdata/scaling_frequency.sh -c rk3588
export LD_LIBRARY_PATH="$PWD/sdk/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ASSETS=build/benchmark/hojo
for mode in fp16 w4a8; do
  taskset -c 4-7 ./hojo/run.sh "$mode" ./build/hojo/hojo_tts \
    "$ASSETS" "$ASSETS/prompts/official.bin" "build/hojo/out/$mode" 3
done
```

程序输出 24 kHz 单声道 float32 WAV、逐轮 PCM 和 JSON 计时。RTF 从缓存条件开始计到最后一块流式 PCM 写出，排除模型加载、主机前端和可选的整句对照。程序预热一轮，随后执行计时轮次。

发布数据见[第 8 节](#8-rk3588-性能与精度)。短、中、长句的统一计时和 CAM++、CER 评分见[第 8.3 节](#83-验收复现)。
