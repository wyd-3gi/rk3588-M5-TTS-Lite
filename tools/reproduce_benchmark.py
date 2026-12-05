#!/usr/bin/env python3
"""Run and score the published RK3588 TTS benchmarks with locally generated assets."""
import argparse
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import tempfile


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_case(prefix, command, environment, repeats, family):
    with prefix.with_suffix(".log").open("w", encoding="utf-8") as log:
        subprocess.run(["taskset", "-c", "4-7", *map(str, command)], env=environment,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    lines = prefix.with_suffix(".log").read_text(encoding="utf-8").splitlines()
    if family == "m5":
        rows = [dict((key, float(value)) for key, value in re.findall(r"(\w+)=([\d.]+)", line))
                for line in lines if line.startswith("run=")]
        keys = ("first_pcm_s", "elapsed_s", "rtf", "audio_s")
        wav = prefix.with_suffix(".wav")
    else:
        rows = [json.loads(line) for line in lines if line.startswith('{"round":')]
        keys = ("first_pcm_ms", "total_ms", "rtf", "audio_seconds")
        wav = prefix.with_name(prefix.name + "-0.wav")
    if len(rows) != repeats or not all(row["eos"] for row in rows) or not wav.is_file():
        raise RuntimeError(f"Incomplete benchmark output: {prefix}.log")
    timing = {key: median(row[key] for row in rows) for key in keys}
    result = dict(wav=wav.name, timing=timing, runs=rows)
    print(prefix.name, json.dumps(timing), flush=True)
    return result


def benchmark(args):
    assets, output = args.assets.resolve(), args.output.resolve()
    runtime = args.runtime.resolve(strict=True)
    if runtime.name != "librknnrt.so":
        raise ValueError("Supply the Linux AArch64 librknnrt.so file")
    binary = assets / "bin"
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("M5_BACKBONE_W4_", "HOJO_"))}
    env.update(LD_LIBRARY_PATH=os.pathsep.join([str(runtime.parent), str(binary)]),
               OMP_NUM_THREADS="4", RKNN_LOG_LEVEL="1")
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    if args.family in ("all", "m5"):
        m5 = assets / "m5"
        texts = load_json(m5 / "texts.json")
        with tempfile.TemporaryDirectory(prefix="m5-assets-", dir=output) as temporary:
            combined = Path(temporary)
            for artifact in (m5 / "shared").iterdir():
                (combined / artifact.name).symlink_to(artifact)
            for spec in ("full", "lite"):
                depth = combined / "depth_frame.rknn"
                depth.unlink(missing_ok=True)
                depth.symlink_to(m5 / spec / depth.name)
                for sample, text in texts.items():
                    for mode in ("fp16", "w4a8"):
                        name = f"m5-{spec}-{sample}-{mode}"
                        case = env.copy()
                        if mode == "w4a8":
                            case.update(M5_BACKBONE_W4_LAYERS="130", M5_BACKBONE_W4_PREFILL_FP16="1",
                                        M5_BACKBONE_W4_GROUP="128" if spec == "lite" else "256",
                                        M5_BACKBONE_W4_SCOPE="down" if spec == "lite" else "ffn")
                            if spec == "lite":
                                case["M5_BACKBONE_W4_CALIBRATION"] = str(m5 / spec / "gptq-g128-d0.03")
                        prefix = output / name
                        command = [binary / "m5_tts", combined, binary / f"m5-backbone-{mode}",
                                   combined / "voice.bin", prefix.with_suffix(".wav"), text, args.repeats]
                        results[name] = run_case(prefix, command, case, args.repeats, "m5")
                        results[name].update(family="m5", text=text)
                        write_json(output / "timings.json", results)
    if args.family in ("all", "hojo"):
        hojo = assets / "hojo"
        run_script = Path(__file__).resolve().parents[1] / "hojo/run.sh"
        for sample, text in load_json(hojo / "texts.json").items():
            for mode in ("fp16", "w4a8"):
                name = f"hojo-{sample}-{mode}"
                prefix = output / name
                command = [run_script, mode, binary / "hojo/hojo_tts", hojo,
                           hojo / "prompts" / f"{sample}.bin", prefix, args.repeats]
                results[name] = run_case(prefix, command, env, args.repeats, "hojo")
                results[name].update(family="hojo", text=text)
                write_json(output / "timings.json", results)


def edit_count(reference, transcript):
    row = list(range(len(transcript) + 1))
    for i, a in enumerate(reference, 1):
        next_row = [i]
        for j, b in enumerate(transcript, 1):
            next_row.append(min(next_row[-1] + 1, row[j] + 1, row[j - 1] + (a != b)))
        row = next_row
    return row[-1]


def score(args):
    import unicodedata

    from funasr import AutoModel
    import numpy as np
    from opencc import OpenCC
    import torch
    import whisper

    torch.set_num_threads(4)
    evaluation = args.assets.resolve(strict=True) / "evaluation"
    convert = OpenCC("tw2sp")
    speaker = AutoModel(model=str(evaluation / "campplus"), device="cpu", disable_update=True, ncpu=4)
    recognizer = whisper.load_model(str(evaluation / "whisper-base.pt"), device="cpu")

    def normalized(text):
        return "".join(char for char in convert.convert(unicodedata.normalize("NFKC", text))
                       if char.isalnum())

    def embed(path):
        embedding = speaker.generate(input=str(path), disable_pbar=True)[0]["spk_embedding"]
        array = embedding.detach().numpy().ravel().astype(np.float64)
        return array / np.linalg.norm(array)

    results = load_json(args.output / "timings.json")
    reference = {family: embed(evaluation / f"{family}-reference.wav")
                 for family in {case["family"] for case in results.values()}}
    for name, case in results.items():
        wav = (args.output / case["wav"]).resolve()
        transcript = recognizer.transcribe(str(wav), language="zh", fp16=False, temperature=0,
                                           beam_size=5, condition_on_previous_text=False,
                                           verbose=None)["text"]
        expected = normalized(case["text"])
        errors = edit_count(expected, normalized(transcript))
        quality = dict(campp=float(embed(wav) @ reference[case["family"]]), errors=errors,
                       characters=len(expected), cer=errors / len(expected), transcript=transcript)
        case["quality"] = quality
        print(name, json.dumps(quality, ensure_ascii=False), flush=True)
    write_json(args.output / "results.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Run on RK3588 Linux")
    run.add_argument("assets", type=Path)
    run.add_argument("runtime", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--family", choices=("all", "m5", "hojo"), default="all")
    run.add_argument("--repeats", type=int, choices=range(1, 21), default=3, metavar="1–20")
    evaluate = commands.add_parser("score", help="Score the output WAV files on a CPU host")
    evaluate.add_argument("assets", type=Path)
    evaluate.add_argument("output", type=Path)
    args = parser.parse_args()
    (benchmark if args.command == "run" else score)(args)


if __name__ == "__main__":
    main()
