"""Train Qwen3 on a Windows NVIDIA desktop and prepare the Jetson handoff."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
MODEL_REPO = "Qwen/Qwen3-0.6B"
LLAMA_TAG = "b6500"
LLAMA_COMMIT = "a7a98e0fffed794396b3fbad4dcdbbc184963645"
WINDOWS_ZIP = f"llama-{LLAMA_TAG}-bin-win-cpu-x64.zip"
WINDOWS_ZIP_SHA256 = "73e00267e852e666a6fce2c3fb7a2603dd1934a37259f3f45c2c1b6983fa605a"
HF_FILES = ["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model"]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(module, *arguments):
    subprocess.run(
        [sys.executable, "-m", module, *map(str, arguments)], cwd=ROOT, check=True
    )


def get_checkpoint(revision=None):
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(MODEL_REPO, revision=revision, allow_patterns=HF_FILES))


def train(args, run_dir):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("NVIDIA GPU를 찾지 못했습니다. README의 Windows용 CUDA PyTorch 설정을 확인하세요.")
    print(f"학습 GPU {torch.cuda.get_device_name(0)} · PyTorch {torch.__version__} · CUDA {torch.version.cuda}", flush=True)
    inputs = run_dir / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    for file, destination in ((args.config, "jetson.json"), (args.phrases, "intents.json")):
        shutil.copyfile(file, inputs / destination)
    data = run_dir / "data"
    run("tools.dataset", "--config", inputs / "jetson.json", "--phrases", inputs / "intents.json", "--out", data)

    checkpoint = get_checkpoint()
    info = {"repo": MODEL_REPO, "revision": checkpoint.name}
    (run_dir / "base-model.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    run(
        "tools.train_lora", "--base", checkpoint, "--train", data / "train.jsonl",
        "--out", run_dir, "--epochs", args.epochs, "--batch-size", args.batch_size,
        "--accumulation", args.accumulation, "--seed", args.seed,
    )


def download(url, target):
    with urlopen(url, timeout=60) as response, target.open("wb") as output:
        shutil.copyfileobj(response, output)


def prepare_llama(cache):
    source = cache / f"llama.cpp-{LLAMA_COMMIT}"
    binaries = cache / f"windows-x64-{LLAMA_TAG}"
    converter = source / "convert_hf_to_gguf.py"
    quantizer = next(binaries.rglob("llama-quantize.exe"), None)
    if converter.is_file() and quantizer is not None:
        return source, quantizer

    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="download-", dir=cache) as temporary:
        temp = Path(temporary)
        if not converter.is_file():
            archive = temp / "source.zip"
            download(f"https://codeload.github.com/ggml-org/llama.cpp/zip/{LLAMA_COMMIT}", archive)
            shutil.unpack_archive(str(archive), temp)
            (temp / source.name).rename(source)
        if quantizer is None:
            archive = temp / WINDOWS_ZIP
            download(f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/{WINDOWS_ZIP}", archive)
            if digest(archive) != WINDOWS_ZIP_SHA256:
                raise RuntimeError("llama.cpp Windows 배포 ZIP의 SHA-256이 일치하지 않습니다.")
            extracted = temp / "binaries"
            shutil.unpack_archive(str(archive), extracted)
            if not any(extracted.rglob("llama-quantize.exe")):
                raise FileNotFoundError("llama-quantize.exe가 Windows 배포 ZIP에 없습니다.")
            extracted.rename(binaries)
    return source, next(binaries.rglob("llama-quantize.exe"))


def export(run_dir, cache):
    identity = json.loads((run_dir / "base-model.json").read_text(encoding="utf-8"))
    if identity["repo"] != MODEL_REPO:
        raise ValueError("학습에 사용한 베이스 모델 정보가 일치하지 않습니다.")
    checkpoint = get_checkpoint(identity["revision"])
    source, quantizer = prepare_llama(cache)
    bundle = run_dir / "jetson-handoff"
    models = {
        "workbench-base-q8.gguf": checkpoint,
        "workbench-tuned-q8.gguf": run_dir / "merged-hf",
    }
    model_dir = bundle / "models"
    evidence_file = run_dir / "training-evidence.zip"
    with TemporaryDirectory(prefix="handoff-", dir=run_dir) as temporary:
        staging = Path(temporary)
        for filename, model in models.items():
            run(
                "tools.convert_gguf", "--input", model, "--llama-cpp", source,
                "--quantize", quantizer, "--out", staging / filename,
            )
        model_dir.mkdir(parents=True, exist_ok=True)
        for filename in models:
            (staging / filename).replace(model_dir / filename)

    test_cases = bundle / "data" / "generated" / "test_cases.jsonl"
    test_cases.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(run_dir / "data" / "test_cases.jsonl", test_cases)
    delivered_files = [model_dir / filename for filename in models] + [test_cases]
    manifest = {
        "llama_cpp_tag": LLAMA_TAG,
        "llama_cpp_commit": LLAMA_COMMIT,
        "quantization": "Q8_0",
        "sha256": {path.relative_to(bundle).as_posix(): digest(path) for path in delivered_files},
    }
    manifest_path = run_dir / "handoff-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    temporary_evidence = evidence_file.with_suffix(".zip.tmp")
    with ZipFile(temporary_evidence, "w", compression=ZIP_DEFLATED) as archive:
        for relative in (
            "training.json", "base-model.json", "handoff-manifest.json",
            "inputs/intents.json", "inputs/jetson.json", "data/train.jsonl", "data/test_cases.jsonl",
        ):
            archive.write(run_dir / relative, relative)
    temporary_evidence.replace(evidence_file)
    print(f"Jetson 전달 폴더: {bundle}\n학습 증빙: {evidence_file}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all", "train", "export"], default="all")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs" / "desktop")
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "jetson.json")
    parser.add_argument("--phrases", type=Path, default=ROOT / "data" / "intents.json")
    parser.add_argument("--gpu", type=int, default=0, help="학습에 쓸 NVIDIA GPU 인덱스")
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if sys.platform != "win32" or platform.machine().lower() not in {"amd64", "x86_64"}:
        parser.error("이 명령은 64비트 Windows 데스크톱용입니다.")
    if not (3, 11) <= sys.version_info[:2] < (3, 14):
        parser.error("이 명령은 Python 3.11~3.13에서 실행하세요.")
    if args.gpu < 0:
        parser.error("--gpu에는 0 이상의 GPU 인덱스를 지정하세요.")
    run_dir = args.run_dir.resolve()
    finished_training = (run_dir / "training.json").is_file()
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu) if args.stage != "export" else ""

    if args.stage in {"all", "train"}:
        if finished_training:
            parser.error("이미 학습 기록이 있습니다. 변환만 하려면 --stage export, 재학습은 새 --run-dir를 사용하세요.")
        train(args, run_dir)
    if args.stage in {"all", "export"}:
        if not (run_dir / "training.json").is_file():
            parser.error("이 실행 폴더에는 완료된 학습이 없습니다. 먼저 --stage train을 실행하세요.")
        export(run_dir, ROOT / "runs" / "desktop-tools")


if __name__ == "__main__":
    main()
