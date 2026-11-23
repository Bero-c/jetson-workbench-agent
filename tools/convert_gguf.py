"""Convert a local Qwen3 HF checkpoint to Q8_0 GGUF with a prepared llama.cpp build."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--llama-cpp", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--quantize", type=Path)
    args = parser.parse_args()
    source = args.input.resolve()
    llama = args.llama_cpp.resolve()
    destination = args.out.resolve()
    converter = llama / "convert_hf_to_gguf.py"
    if not (source / "config.json").is_file() or not converter.is_file():
        parser.error("로컬 HF 체크포인트와 llama.cpp 소스 경로를 확인하세요.")
    if destination.suffix != ".gguf":
        parser.error("출력 파일 확장자는 .gguf여야 합니다.")

    if args.quantize:
        quantizer = args.quantize.resolve()
    else:
        candidates = (
            llama / "build" / "bin" / "llama-quantize",
            llama / "build" / "bin" / "llama-quantize.exe",
            llama / "build" / "bin" / "Release" / "llama-quantize.exe",
        )
        quantizer = next((path for path in candidates if path.is_file()), None)
        if quantizer is None:
            executable = shutil.which("llama-quantize")
            quantizer = Path(executable) if executable else None

    if quantizer is None or not quantizer.is_file():
        parser.error("빌드한 llama-quantize 경로를 --quantize로 전달하세요.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="gguf-", dir=destination.parent) as temporary:
        work = Path(temporary)
        intermediate = work / "source-f16.gguf"
        result = work / "model-q8.gguf"
        subprocess.run([
            sys.executable, str(converter), str(source), "--outfile", str(intermediate), "--outtype", "f16"
        ], check=True)
        # Relative ASCII names also work with Windows builds that parse narrow argv.
        subprocess.run(
            [str(quantizer), intermediate.name, result.name, "Q8_0"], cwd=work, check=True
        )
        if not result.stat().st_size:
            raise OSError("GGUF 변환 결과가 비어 있습니다.")
        result.replace(destination)
    print(destination)


if __name__ == "__main__":
    main()
