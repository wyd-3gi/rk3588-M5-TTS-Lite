# Hojo-TTS-80M on RK3588

## 1. 模型与工具

FP16 模式使用 FP16 Backbone 投影。W4A8 使用校准后的 INT4 权重和动态 INT8 激活，down 投影按 K=512 分组。两种模式共用 FP16 Attention、KV、词表输出头和三核 RKNN Decoder。单 KV head 的 Backbone Attention 使用一核。

| 资产 | 版本 |
| --- | --- |
| Hojo ONNX 模型 | [HojoAI/Hojo-TTS-Light，d9c02af](https://huggingface.co/HojoAI/Hojo-TTS-Light/tree/d9c02af95496b6363b44944326d71491ab8905b0) |
| Hojo 预处理和参考音频 | [Hojo-TTS-Light-80M，3b89b23](https://github.com/HojoAI/Hojo-TTS-Light/tree/3b89b2391dfd3b03438e4fe6bc7d72c0f8b4f989/Hojo-TTS-Light-80M) |
| RKNN Toolkit2 | 仓库 [rknn-2.5.1](../rknn-2.5.1/) 目录中的 Linux x86_64 Python 3.8 wheel |
| Linux Runtime | `rknn-2.5.1/linux-aarch64/librknnrt.so` |

按[主项目的环境准备步骤](../README.md#1-检查交付文件和环境)创建导出和转换环境。在主机的源码根目录下载固定版本。参考音频为上游的 `assets/zh1.wav`，验收文本见 [samples.json](samples.json)。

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

## 2. 生成模型和校准输入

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

把源码、`sdk/lib/librknnrt.so` 和生成的 `build/benchmark/hojo/` 拷到 RK3588 Linux 板。在板端项目根目录执行以下命令，使用 FP16 Backbone 对短、中句采集投影输入。

```bash
make hojo
export LD_LIBRARY_PATH="$PWD/sdk/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ASSETS=build/benchmark/hojo
taskset -c 4-7 build/hojo/hojo_tts --capture \
    "$ASSETS" build/hojo-calibration "$ASSETS/prompts/short.bin" "$ASSETS/prompts/medium.bin"
```

将板端的 `build/hojo-calibration/` 拷回主机同一路径，然后在主机执行量化。最后将生成的 `g0/`、`g512/` 拷回板端的 `build/benchmark/hojo/`。

```bash
ASSETS=build/benchmark/hojo
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 .venv-export/bin/python hojo/tools/calibrate_weights.py \
    "$ASSETS/lm-fp16-source.bin" build/hojo-calibration "$ASSETS"
```

自备文本可用 `hojo/tools/prepare_prompt.py --help` 查看参数。参考条件由 `prepare_reference.py` 生成 `voice-profile.npz`。短尾部若需要额外的精确帧桶，用第 2 节命令为报告的帧数导出并转换；三个脚本均支持指定帧数。

## 3. 板端运行

在板端源码根目录运行。模型、文本和音色均来自第 2 节。

```bash
bash /userdata/scaling_frequency.sh -c rk3588
export LD_LIBRARY_PATH="$PWD/sdk/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ASSETS=build/benchmark/hojo
for mode in fp16 w4a8; do
  taskset -c 4-7 ./hojo/run.sh "$mode" ./build/hojo/hojo_tts \
    "$ASSETS" "$ASSETS/prompts/official.bin" "build/hojo/out/$mode" 3
done
```

程序输出 24 kHz 单声道 float32 WAV、逐轮 PCM 和 JSON 计时。RTF 从缓存条件开始计到最后一块流式 PCM 写出，排除模型加载、主机前端和可选的整句对照。程序预热一轮，随后执行计时轮次。

## 4. 性能与精度

数据见 [项目 README 的性能与精度](../README.md#8-rk3588-性能与精度)。六种配置共用的计时与评分命令见[验收复现](../README.md#83-验收复现)。
