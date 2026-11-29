# M5-TTS-Lite for RK3588

面向 Linux AArch64 的固定音色合成 Demo。使用 ZY-2012 公开蒸馏的三层 Lite Depth、ASLP-lab VoiceClone 的 Backbone 和官方 Codec。动态 FP16 Backbone 使用 open_rknpu2_lm_infer，Depth 和四帧流式 Codec 各使用一个 FP16 RKNN。三个模块串行，各自使用 NPU 三核。板端入口是 C 程序，接收已归一化的中文文本，输出 24 kHz 单声道 PCM16 WAV。

## 1. 检查交付文件和环境

将以下两个交付文件放在主机的同一个目录。

| 文件 | 用途 |
| --- | --- |
| `rk3588-M5-TTS-Lite` | Demo 源码，包含导出脚本、板端 C 程序和 Backbone 构建源码 |
| `rknn-2.5.1.zip` | 包含 Python 3.8 的 Linux x86_64 Toolkit wheel，以及 Linux AArch64 和 Android arm64-v8a 的 Runtime |

主机需要 Git、`unzip`、Python 3.10、Python 3.8 及两个版本的 `venv` 模块。模型导出走 CPU。板端需要 Linux AArch64、可访问的 RKNPU 设备，以及可安装构建依赖的环境。第一次部署需要下载模型和 Cargo 依赖，建议主机预留至少 8 GiB 磁盘空间，板端预留至少 3 GiB。完成编译和拷贝后，板端合成可离线运行，无需 Python。

以下命令在**主机**执行。从存放交付文件的目录开始。

```bash
uname -m                       # 应输出 x86_64
python3.10 --version
python3.8 --version

tar -xzf rk3588-M5-TTS-Lite.tar.gz
cd rk3588-M5-TTS-Lite

mkdir -p downloads assets build/rknn-2.5.1 sdk/lib
unzip -o ../rknn-2.5.1.zip -d build/rknn-2.5.1
cp build/rknn-2.5.1/linux-aarch64/librknnrt.so sdk/lib/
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
    build/rknn-2.5.1/rknn_toolkit2-2.5.1-cp38-cp38-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
.venv-rknn/bin/python -c 'from importlib.metadata import version; from rknn.api import RKNN; print(version("rknn-toolkit2"))'
```

最后一条命令应打印 `2.5.1`。如果已经拿到 Demo 源码目录，直接从其根目录开始，并按压缩包实际位置调整 `unzip` 的输入路径。包内 `arm64-v8a/librknnrt.so` 用于 Android 集成，本指南的 Linux 板端步骤使用 `linux-aarch64/librknnrt.so`。后续主机命令都在 Demo 根目录执行。

## 2. 在主机下载源码和原始权重

Backbone、embedding 和 tokenizer 从 ASLP-lab 的原始 VoiceClone 权重导出。Depth 加载 ZY-2012 公开 PyTorch checkpoint 中的 `decoder.*`，构建三层、FFN 宽度 1024 的学生模型，再导出 ONNX 并转换 RKNN。Codec 使用 ASLP-lab 官方 ONNX 中的 encoder 和缓存版 decoder。Lite 权重仓库名称含 `.AXERA`，从中只下载 PyTorch 权重文件，主机转换和板端运行均无需爱芯 SDK、Pulsar2 或 `.axmodel`。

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
    downloads/M5-TTS downloads/voiceclone downloads/lite/pytorch/model.safetensors build/export
.venv-export/bin/python tools/export_open_backbone.py \
    downloads/M5-TTS downloads/voiceclone assets/backbone

.venv-export/bin/python tools/prepare_depth_rknn.py \
    build/export/depth_lite.onnx build/depth_frame.onnx
.venv-export/bin/python tools/export_static_codec.py \
    downloads/codec/codec_decoder_cached.onnx build/codec

ls -lh assets/backbone/{config.json,model.safetensors} \
    build/depth_frame.onnx build/codec/{codec_phase.onnx,rope.npz}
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
.venv-rknn/bin/python tools/convert_rknn.py codec build/codec/codec_phase.onnx assets/codec_phase.rknn

ls -lh assets/{depth_frame.rknn,codec_phase.rknn,voice.bin,tokenizer.json,\
text_embeddings.f32,codec_rope.f32,log_noise.f32}
```

转换脚本会启用对应的三核、布局和融合规则，检查模型包含交付 Runtime 提供的融合内核。Depth 使用 16 段 C8 采样融合，Codec 使用 29 段 C8 Snake、反卷积三核和 Split 视图。两条转换命令应正常退出。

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
sudo apt-get install -y build-essential cmake libclang-dev libgomp1 pkg-config curl file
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

## 7. Backbone 来源


`third_party/open_rknpu2_lm_infer/` 基于上游提交 `ebdc09671a3bce1fb19e638e9435d6188a947192`。目录内包含本次使用的 embedding 驱动 Llama、IOMMU domain 选择以及 FP16 投影接入。Demo 增加了 tokenizer 子命令，构建只启用 Llama 并生成一个 embedding runner。原生算子库固定在 `b5133bb0ec6e630bc1a8688701e517d43c785a9b`，嵌入它的库源码与许可文件。保留了上游 AGPL-3.0-only 许可证和第三方声明，包括算子库对 allbilly/rk3588 改编片段的权限状态说明。

- [open_rknpu2_lm_infer 上游](https://github.com/happyme531/open_rknpu2_lm_infer)
- [rknpu2_matmul_open 上游](https://github.com/happyme531/rknpu2_matmul_open)
- [随源码附带的许可证](third_party/open_rknpu2_lm_infer/LICENSE)
- [原生算子库第三方声明](third_party/open_rknpu2_lm_infer/native/rk_npu_matmul/THIRD_PARTY_NOTICES.md)

## 8. RK3588 性能复测

### 8.1 模型导出与检查

本轮从第 2 节固定的发布版本取出三层 Depth 参数，并与本次导出使用的缓存逐字节核对。主机使用 Python 3.10、PyTorch 2.8.0 CPU 和 ONNX 1.18.0 重新导出模型，在 Conda `rk2` 的 Python 3.8 环境中使用与交付包一致的 Toolkit 2.5.1 转换。新导出的 Lite ONNX 与之前验收的 Lite ONNX 逐字节一致。另用六组真实 hidden 回放，ONNX 适配前后的码本和 embedding 均逐字节一致。

| 转换产物 | 大小 | 转换日志中的融合结果 |
| --- | ---: | --- |
| `depth_frame.rknn` | 129.09 MiB | 16 段 FP16 TopK 采样融合 |
| `codec_phase.rknn` | 231.73 MiB | 29 段保留 FP16 舍入顺序的 Snake 融合 |

### 8.2 板端测试条件

使用 `linux-aarch64/librknnrt.so`，定频后通过 `taskset -c 4-7` 绑大核。板端回读 NPU 为 1,000 MHz，DDR 为 2,112 MHz，两组大核分别为 2,352 MHz 和 2,256 MHz。三个模块串行，各用 NPU 三核。使用第 4 节的默认音色和 seed 42，按 [samples.json](samples.json) 的短、中、长句各重复合成三轮。

三层和五层测试使用同一套 Backbone 权重、参考音色、采样噪声和 Codec 输入格式。本次生成的 Backbone、音色包及采样噪声与五层复测所用文件逐字节一致。

### 8.3 程序内合成耗时

| 样本 | WAV 时长 | 三轮合成耗时 | 合成耗时中位数 | RTF 中位数 | 首段 PCM 中位数 |
| --- | ---: | --- | ---: | ---: | ---: |
| 短句 | 1.900 s | 1.104 / 1.103 / 1.104 s | 1.104 s | 0.581 | 182 ms |
| 中句 | 3.740 s | 1.985 / 1.978 / 1.979 s | 1.979 s | 0.529 | 183 ms |
| 长句 | 12.540 s | 6.438 / 6.424 / 6.420 s | 6.424 s | 0.512 | 195 ms |

| 样本 | Backbone 中位数 | Depth 中位数 | Codec 中位数 |
| --- | ---: | ---: | ---: |
| 短句 | 0.110 s | 0.564 s | 0.430 s |
| 中句 | 0.189 s | 1.068 s | 0.722 s |
| 长句 | 0.575 s | 3.462 s | 2.387 s |

三组样本共九轮均到达 `eos=1`，合成阶段 RTF 均低于 1。长句的 Depth 约占合成时间的 54%。计时从提示准备完成后开始，模型加载、分词、参考状态预热和 WAV 写盘在计时之外。

### 8.4 与五层 VoiceClone 复测对照

五层数据来自先前用同版 Toolkit、Runtime、CPU 绑核和默认音色的复测。本轮按第 3 节导出三层 Lite Depth。两档 RTF 按各自生成的实际 WAV 时长计算。

| 样本 | 五层 VoiceClone 音频 / 合成 | 五层 VoiceClone RTF | 三层 Lite 音频 / 合成 | 三层 Lite RTF |
| --- | --- | ---: | --- | ---: |
| 短句 | 2.060 / 1.818 s | 0.883 | 1.900 / 1.104 s | 0.581 |
| 中句 | 5.580 / 4.630 s | 0.830 | 3.740 / 1.979 s | 0.529 |
| 长句 | 15.340 / 12.489 s | 0.814 | 12.540 / 6.424 s | 0.512 |

长句合成少用 6.065 秒，其中 Depth 少用 5.411 秒。根据 WAV 样本数，Depth 调用由 194 次降至 159 次，均包含 EOS 判定。平均单次 Depth 从约 45.7 ms 降至 21.8 ms。两档合成的帧数和输出音频时长也有差异。

### 8.5 每句独立启动进程的耗时

沿用第 8.2 节的设置，每条样本独立启动 C 程序三次，每个进程只合成一轮。板端从启动可执行文件计时到进程退出，包含模型加载、分词、参考预热、写 WAV 和清理。测试沿用系统文件缓存。RTF 使用该次输出 WAV 的实际时长。

| 样本 | 进程总耗时中位数 | 进程级 RTF 中位数 | 程序内计时区间之外的耗时中位数 |
| --- | ---: | ---: | ---: |
| 短句 | 3.268 s | 1.720 | 2.170 s |
| 中句 | 4.138 s | 1.107 | 2.157 s |
| 长句 | 8.607 s | 0.686 | 2.162 s |

九次输出均与第 8.3 节对应的 WAV 逐字节一致。每句重新启动时，短句和中句的进程级 RTF 高于 1，长句仍快于实时。

### 8.6 输出核对

三个 WAV 均为 24 kHz、单声道 PCM16，样本数与程序报告的音频时长相符，未检出满幅削波。使用相同的默认参考 WAV 计算 CAMPPlus 音色余弦，用离线 Paraformer 转写计算去标点后的字错率。

| 样本 | Lite ASR 字错数 | Lite ASR 字错率 | Lite 音色余弦 | 五层音色余弦 |
| --- | ---: | ---: | ---: | ---: |
| 短句 | 0 / 10 | 0% | 0.550 | 0.615 |
| 中句 | 0 / 23 | 0% | 0.515 | 0.632 |
| 长句 | 3 / 67 | 4.48% | 0.489 | 0.556 |

本次三个 WAV 与此前同一音色、同一种子的三层 Lite 验收 WAV 逐字节一致。与五层 VoiceClone 的 ASR 转写也一致，长句 ASR 将“刚停”转写为“缸亭”，将“面包香”转写为“面包箱”。三处均为同音字，未检出增字或漏字。Lite 的三个样本音色余弦均低于五层版，中句差值最大，约 0.117。音色余弦为自动指标，主观自然度需通过试听判断。
