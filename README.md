# M5-TTS-Lite for RK3588

面向 Linux AArch64 的固定音色合成 Demo。动态 FP16 Backbone 使用 open_rknpu2_lm_infer，Depth 和四帧流式 Codec 各使用一个 FP16 RKNN。三个模块串行，各自使用 NPU 三核。板端入口是 C 程序，接收已归一化的中文文本，输出 24 kHz 单声道 PCM16 WAV。

## 1. 交付与环境

- 主机使用匹配的 RKNN Toolkit wheel 转换模型。交付 wheel 面向 Linux x86_64 和 Python 3.8。模型源码导出使用 Python 3.10、PyTorch 2.8.0、Transformers 4.57.6、ONNX 1.18.0、ONNX Runtime 1.20.1 和 onnxsim 0.4.36。
- 板端使用 RK3588、Linux AArch64、可访问的 RKNPU 设备和配套 `librknnrt.so`。C 入口编译需要 GCC 和 Make。Backbone 需要 Rust 1.95、Cargo、CMake、C/C++ 编译器、libclang 和 OpenMP。
- Demo 源码包含模型导出工具、C 入口、所用 RKNN C API 头文件及 Backbone 构建源码。模型权重、参考 WAV 和生成的模型文件按下面的步骤准备。

## 2. 准备原始模型

准备 M5-TTS 源码、Lite 蒸馏使用的原始五层 VoiceClone 教师目录、Lite 学生的 safetensors、官方 Codec 的 `codec_encoder.onnx` 和 `codec_decoder_cached.onnx`。教师目录须保留原始 `config.json`、`model.safetensors` 及 tokenizer 文件。学生可用完整 checkpoint，导出只加载其中的 `decoder.*`。本版使用 M5-TTS 源码版本 `7b82cece14214243c444ae857260b60f41c169b7`。

- [ASLP-lab/M5-TTS](https://github.com/ASLP-lab/M5-TTS)
- [原始 VoiceClone 权重](https://huggingface.co/ASLP-lab/M5-TTS-50M-VoiceClone)
- [Lite 蒸馏项目与权重入口](https://github.com/ZY-2012/M5-TTS-Lite.AXERA)
- [官方 Codec ONNX](https://huggingface.co/ASLP-lab/M5-TTS-50M-ONNX)

## 3. 主机导出与转换

从本仓库根目录执行。先把交付 wheel 安装到独立的 Linux x86_64 Python 3.8 环境。

```bash
python3.8 -m venv .venv-rknn
.venv-rknn/bin/pip install ./rknn_toolkit2-2.5.1+m5tts1-cp38-cp38-linux_x86_64.whl
```

在模型导出环境运行以下命令。Python 3.10 环境导出 ONNX 和数据，`.venv-rknn` 负责转换两个 RKNN。更换音色时，重新编码参考 WAV 并准备音色文件即可。

```bash
UPSTREAM=/path/to/M5-TTS
TEACHER=/path/to/M5-TTS-50M-VoiceClone
STUDENT=/path/to/lite/model.safetensors
CODEC=/path/to/official-codec
RKNN_PYTHON="$PWD/.venv-rknn/bin/python"

mkdir -p assets
python tools/export_models.py "$UPSTREAM" "$TEACHER" "$STUDENT" build/export
python tools/export_open_backbone.py "$UPSTREAM" "$TEACHER" assets/backbone
python tools/prepare_depth_rknn.py build/export/depth_lite.onnx build/depth_frame.onnx
python tools/export_static_codec.py "$CODEC/codec_decoder_cached.onnx" build/codec

python tools/prepare_voice.py "$UPSTREAM" "$CODEC/codec_encoder.onnx" \
    reference.wav '参考音频的准确中文逐字稿。' build/voice.npz
python tools/prepare_assets.py build/export build/codec/rope.npz build/voice.npz assets --seed 42

"$RKNN_PYTHON" tools/convert_rknn.py depth build/depth_frame.onnx assets/depth_frame.rknn
"$RKNN_PYTHON" tools/convert_rknn.py codec build/codec/codec_phase.onnx assets/codec_phase.rknn
```

转换脚本会启用对应的三核、布局和融合规则。Depth 使用 16 段 C8 采样融合，Codec 使用 29 段 C8 Snake、反卷积三核和 Split 视图。两个模型需要配套 Runtime 中的内置 CPU 内核。

输入文本和参考逐字稿需预先归一化。采样由主机按 seed 生成最多 250 帧的 `log_noise.f32`，板端按帧读取。需要换 seed 时重跑 `prepare_assets.py`。四帧 Codec 和 2,048 行 Backbone 最大上下文是此版静态部署的参数。

## 4. 板端构建与运行

把 `assets/`、本仓库和配套 `librknnrt.so` 放到板端。将 Runtime 放入 `sdk/lib/`，然后执行以下命令。`make backbone` 只构建 embedding runner。

```bash
make
make backbone

/userdata/scaling_frequency.sh -c rk3588
export LD_LIBRARY_PATH="$PWD/sdk/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export RKNN_LOG_LEVEL=1
taskset -c 4-7 ./build/m5_tts assets \
    ./third_party/open_rknpu2_lm_infer/target/release/examples/embedding_backbone \
    assets/voice.bin output.wav '你好，欢迎使用语音合成。'
```

最后一个可选参数是同进程重复次数。每轮打印合成耗时、RTF、首段 PCM 就绪时间、各模块耗时及 EOS 状态，最后一轮写入 WAV。`eos=0` 表示生成到达 250 帧上限。计时从准备好提示嵌入后开始，模型加载、分词、参考状态预热和 WAV 写盘在计时之外。板端运行无需 Python。

## 5. Backbone 来源

`third_party/open_rknpu2_lm_infer/` 基于上游提交 `ebdc09671a3bce1fb19e638e9435d6188a947192`。目录内包含本次使用的 embedding 驱动 Llama、IOMMU domain 选择以及 FP16 投影接入。Demo 增加了 tokenizer 子命令，构建只启用 Llama 并生成一个 embedding runner。原生算子库固定在 `b5133bb0ec6e630bc1a8688701e517d43c785a9b`，嵌入它的库源码与许可文件。保留了上游 AGPL-3.0-only 许可证和第三方声明，包括算子库对 allbilly/rk3588 改编片段的权限状态说明。

- [open_rknpu2_lm_infer 上游](https://github.com/happyme531/open_rknpu2_lm_infer)
- [rknpu2_matmul_open 上游](https://github.com/happyme531/rknpu2_matmul_open)
- [随源码附带的许可证](third_party/open_rknpu2_lm_infer/LICENSE)
- [原生算子库第三方声明](third_party/open_rknpu2_lm_infer/native/rk_npu_matmul/THIRD_PARTY_NOTICES.md)

## 6. RK3588 验收

使用交付 wheel 重新转换 Depth 和 Codec，搭配交付的 Linux AArch64 Runtime。三模块串行使用 NPU 三核，CPU 绑核 `4-7`。运行定频脚本后，板端回读 NPU 为 1,000 MHz、DDR 为 2,112 MHz，大核两簇分别为 2,352 MHz 和 2,256 MHz。下表取固定音色、seed 42 下三轮的中位数。首段 PCM 就绪时间从模型和提示准备完成后开始计算。

| 样本 | WAV 时长 | 合成耗时 | RTF | 首段 PCM 就绪 |
| --- | ---: | ---: | ---: | ---: |
| 短句 | 1.900 s | 1.114 s | 0.586 | 185 ms |
| 中句 | 3.740 s | 2.007 s | 0.537 | 185 ms |
| 长句 | 12.540 s | 6.528 s | 0.521 | 198 ms |

长句中位耗时分别为 Backbone 0.575 s、Depth 3.520 s、Codec 2.432 s。三个样本均正常结束，生成的 WAV 与同种子基线逐字节一致。复测文本见 [samples.json](samples.json)。

单模块分别回放三轮。Depth 的 159 帧码本和后续 embedding 完全一致，同轮 P50 为基线 22.03 ms/帧、交付版 22.08 ms/帧。Codec 的 40 块 PCM、KV 和卷积状态完全一致，每块包含四帧。按基线、交付版、基线的顺序回放，P50 为 65.28、65.19、65.21 ms/块。单模块回放采用相同输入和状态逐块调用，计时范围与上表的 C 合成不同。
