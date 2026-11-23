"""On-device person detection for a single cropped workbench area."""

from pathlib import Path
from statistics import median
from time import perf_counter


def crop_roi(frame, roi):
    height, width = frame.shape[:2]
    left, top, right, bottom = roi
    crop = frame[int(top * height):int(bottom * height), int(left * width):int(right * width)]
    if not crop.size:
        raise ValueError("카메라 ROI가 비어 있습니다.")
    return crop


class PersonDetector:
    def __init__(self, settings, model_path=None):
        from ultralytics import YOLO

        self.settings = settings
        model_path = Path(model_path or settings["model"]).resolve()
        if not model_path.is_file():
            raise FileNotFoundError(f"전문가 모델이 없습니다: {model_path}")
        self.model = YOLO(str(model_path), task="detect")

    def inspect_frame(self, frame):
        import cv2

        crop = crop_roi(frame, self.settings["roi"])
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray_mean, gray_std = cv2.meanStdDev(gray)
        if gray_mean.item() < self.settings["min_mean_gray"] or gray_std.item() < self.settings["min_std_gray"]:
            return {"usable": False, "confidence": None, "expert_ms": None}

        started = perf_counter()
        result = self.model.predict(
            source=crop,
            imgsz=self.settings["imgsz"],
            device=self.settings["device"],
            classes=[0],
            conf=self.settings["weak_person_conf"],
            rect=False,
            verbose=False,
        )[0]
        if result.names.get(0) != "person":
            raise ValueError("클래스 0이 person인 COCO 검출 모델을 사용하세요.")
        scores = result.boxes.conf.tolist() if result.boxes is not None else []
        return {
            "usable": True,
            "confidence": max(scores, default=0.0),
            "expert_ms": (perf_counter() - started) * 1000,
            "inference_ms": result.speed.get("inference"),
        }

    def classify(self, frames):
        results = [self.inspect_frame(frame) for frame in frames]
        usable = [item for item in results if item["usable"]]
        confidence = [item["confidence"] for item in usable]
        strong = sum(score >= self.settings["person_conf"] for score in confidence)
        majority = self.settings["samples"] // 2 + 1

        if strong >= majority:
            occupancy = "occupied"
        elif len(usable) == self.settings["samples"] and all(score == 0 for score in confidence):
            occupancy = "empty"
        else:
            occupancy = "unknown"

        times = [item["expert_ms"] for item in usable]
        return {
            "occupancy": occupancy,
            "usable_frames": len(usable),
            "strong_frames": strong,
            "confidence": round(max(confidence), 3) if confidence else None,
            "expert_ms": round(median(times), 2) if times else None,
            "frame_wall_ms": times,
            "runtime_inference_ms": [item["inference_ms"] for item in usable if item["inference_ms"] is not None],
        }


class Camera:
    def __init__(self, settings):
        import cv2

        self.settings = settings
        self.detector = PersonDetector(settings)
        self.capture = cv2.VideoCapture(settings["camera"], cv2.CAP_V4L2)
        if not self.capture.isOpened():
            self.capture.release()
            raise OSError(f"카메라 장치를 열지 못했습니다: {settings['camera']}")
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, settings["width"])
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, settings["height"])
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def inspect(self):
        frames = []
        # 직전 요청 때 큐에 남았을 수 있는 프레임 한 장을 건너뛴다.
        self.capture.grab()
        for _ in range(self.settings["samples"]):
            success, frame = self.capture.read()
            if success and frame is not None and frame.size:
                frames.append(frame)
        return self.detector.classify(frames)

    def close(self):
        self.capture.release()


class FakeCamera:
    def __init__(self, occupancy):
        self.occupancy = occupancy

    def inspect(self):
        return {"occupancy": self.occupancy, "simulated": True}

    def close(self):
        pass
