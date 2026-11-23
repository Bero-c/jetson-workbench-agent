"""Build Jetson TensorRT 10 FP32, FP16 and calibrated INT8 from one YOLO11n ONNX."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from workbench.config import load_config


def make_calibrator(paths, imgsz, stride, device):
    import cv2
    import numpy as np
    import tensorrt as trt
    import torch
    from ultralytics.data.augment import LetterBox

    class ImageCalibrator(trt.IInt8EntropyCalibrator2):
        def __init__(self):
            super().__init__()
            self.images = iter(paths)
            self.letterbox = LetterBox(new_shape=(imgsz, imgsz), auto=False, stride=stride)
            self.buffer = torch.empty((1, 3, imgsz, imgsz), dtype=torch.float32, device=device)
            self.seen = 0
            self.error = None

        def get_batch_size(self):
            return 1

        def get_batch(self, names):
            path = next(self.images, None)
            if path is None or self.error is not None:
                return None
            try:
                image = cv2.imread(str(path))
                if image is None:
                    raise OSError(f"보정 영상 읽기 실패: {path}")
                padded = self.letterbox(image=image)
                rgb_chw = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1))
                self.buffer.copy_(torch.from_numpy(rgb_chw).unsqueeze(0))
                self.buffer.div_(255)
                torch.cuda.synchronize(self.buffer.device)
            except (OSError, RuntimeError, ValueError) as error:
                self.error = error
                return None
            self.seen += 1
            return [int(self.buffer.data_ptr())]

        def read_calibration_cache(self):
            # 각 실험의 별도 입력으로 다시 보정한다.
            return None

        def write_calibration_cache(self, cache):
            pass

    return ImageCalibrator()


def build(onnx_model, engine, precision, metadata, calibration, device):
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)  # TensorRT 10은 explicit batch가 기본이다.
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_model)):
        issues = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("ONNX 파싱 실패:\n" + "\n".join(issues))
    imgsz = metadata["imgsz"][0]
    if network.num_inputs != 1 or tuple(network.get_input(0).shape) != (1, 3, imgsz, imgsz):
        raise ValueError("보정과 비교에는 배치 1의 고정 크기 YOLO 입력이 필요합니다.")
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    calibrator = None
    if precision == "fp16":
        if not builder.platform_has_fast_fp16:
            raise RuntimeError("현재 GPU의 TensorRT FP16 지원을 확인하세요.")
        config.set_flag(trt.BuilderFlag.FP16)
    elif precision == "int8":
        if not builder.platform_has_fast_int8:
            raise RuntimeError("현재 GPU의 TensorRT INT8 지원을 확인하세요.")
        config.set_flag(trt.BuilderFlag.INT8)
        calibrator = make_calibrator(calibration, imgsz, metadata["stride"], device)
        config.int8_calibrator = calibrator

    serialized = builder.build_serialized_network(network, config)
    if calibrator is not None:
        if calibrator.error is not None:
            raise RuntimeError(str(calibrator.error)) from calibrator.error
        if calibrator.seen != len(calibration):
            raise RuntimeError(f"INT8 보정 영상 {calibrator.seen}/{len(calibration)}장만 읽었습니다.")
    if serialized is None:
        raise RuntimeError(f"TensorRT 엔진 빌드 실패: {precision}")

    payload = json.dumps(metadata).encode("utf-8")
    temporary = engine.with_suffix(".engine.tmp")
    with temporary.open("wb") as output:
        output.write(len(payload).to_bytes(4, "little"))
        output.write(payload)
        output.write(bytes(serialized))
    temporary.replace(engine)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/jetson.json")
    parser.add_argument("--weights", type=Path, default=Path("models/yolo11n.pt"))
    parser.add_argument("--out", type=Path, default=Path("models"))
    parser.add_argument("--calibration-images", type=Path)
    parser.add_argument("--precision", nargs="+", choices=["fp32", "fp16", "int8"], default=["fp32", "fp16"])
    args = parser.parse_args()

    weights = args.weights.resolve()
    if not weights.is_file() or weights.suffix != ".pt":
        parser.error("이미 받은 YOLO11n .pt 가중치 경로가 필요합니다.")
    calibration = []
    if "int8" in args.precision:
        if args.calibration_images is None or not args.calibration_images.is_dir():
            parser.error("INT8에는 별도로 촬영한 --calibration-images 디렉터리가 필요합니다.")
        calibration = sorted(
            path for path in args.calibration_images.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if not calibration:
            parser.error("보정 이미지 디렉터리가 비어 있습니다.")

    import tensorrt as trt
    import torch
    from ultralytics import YOLO

    if trt.__version__.split(".")[0] != "10" or not torch.cuda.is_available():
        parser.error("JetPack의 TensorRT 10과 CUDA PyTorch를 사용하세요.")
    settings = load_config(args.config)["vision"]
    device_index = str(settings["device"]).removeprefix("cuda:")
    if not device_index.isdecimal() or int(device_index) >= torch.cuda.device_count():
        parser.error("vision.device에 Jetson CUDA GPU 번호를 지정하세요.")
    device = f"cuda:{int(device_index)}"
    torch.cuda.set_device(device)
    print(f"TensorRT {trt.__version__}; torch {torch.__version__}; CUDA {torch.version.cuda}")
    imgsz = settings["imgsz"]
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix="workbench-trt-") as temporary:
        copied = Path(temporary) / weights.name
        shutil.copyfile(weights, copied)
        model = YOLO(str(copied), task="detect")
        if model.names[0] != "person":
            parser.error("COCO person 클래스가 있는 가중치가 필요합니다.")
        onnx_model = Path(model.export(
            format="onnx", imgsz=imgsz, device="cpu", batch=1, dynamic=False,
            simplify=False, half=False, opset=17, nms=False,
        ))
        shutil.copyfile(onnx_model, output / (weights.stem + ".onnx"))
        metadata = {
            "task": "detect",
            "stride": int(max(model.model.stride)),
            "batch": 1,
            "channels": 3,
            "imgsz": [imgsz, imgsz],
            "names": model.names,
            "args": {"nms": False, "dynamic": False},
        }
        for precision in dict.fromkeys(args.precision):
            engine = output / f"{weights.stem}-{precision}.engine"
            print(f"{precision.upper()} 빌드" + (f", 보정 영상 {len(calibration)}장" if precision == "int8" else ""), flush=True)
            build(onnx_model, engine, precision, metadata, calibration, device)
            print(engine)


if __name__ == "__main__":
    main()
