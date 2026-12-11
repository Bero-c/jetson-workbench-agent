
# 공유 작업대 사용 상태·절전 에이전트

Jetson에서 카메라의 사람 검출 결과와 Arduino의 조도를 읽습니다. 파인튜닝한 Qwen3가 사용자 명령을 판단해 Arduino LED와 서보 상태판을 제어하고, 결과와 이유를 한국어로 설명합니다. 사용 중이고 어두우면 조명을 켜고, 사용 중이어도 밝으면 끕니다. 사용 여부를 알 수 없거나 조도가 불확실하면 장치 상태를 유지합니다.

## 먼저 열 파일

| 파일 | 역할 |
|---|---|
| `tools/train_desktop.py` | Windows 데스크톱 CUDA 학습부터 GGUF·Jetson 전달 파일 생성까지 |
| `FineTune_Colab.ipynb` | [Open in Colab](https://colab.research.google.com/github/Bero-c/jetson-workbench-agent/blob/master/FineTune_Colab.ipynb) |
| `config/jetson.json` | Serial 포트, 카메라 번호·ROI, 조도 임계값, 서보 위치, 모델 경로 |
| `data/intents.json` | 팀이 수정할 한국어 문장 초안. 학습과 평가의 표현을 분리 |
| `arduino/workbench_controller/workbench_controller.ino` | Arduino Uno 펌웨어 |
| `workbench/` | Jetson의 카메라·Serial·LLM 에이전트와 MQTT 상태 발행 |
| `tools/` | 데이터 생성, LoRA, 모델 변환, 하드웨어 확인 및 평가 |

## 1. Windows 데스크톱 NVIDIA GPU에서 학습

**데스크톱 GPU에서 Qwen3 0.6B LoRA를 학습하고, 베이스·튜닝 모델을 같은 Q8_0 형식으로 만들어 Jetson으로 옮깁니다.** 프로젝트 루트의 PowerShell에서 진행합니다.

> **기말 제출 확인** · 안내 PDF는 학습 환경으로 Colab을 명시하고 Colab 노트북 미제출 시 E2를 0점으로 처리합니다. 데스크톱 실행 기록을 해당 요건의 증빙으로 인정받을 수 있는지는 수업 담당자에게 확인해야 합니다. 원래 요구사항을 따르는 경로는 `FineTune_Colab.ipynb`에 포함돼 있습니다.

### 최초 1회 · 환경 준비

Windows x64, Python 3.12, CUDA를 지원하는 NVIDIA GPU와 드라이버를 기준으로 합니다. CUDA PyTorch가 이미 설치된 전용 환경이 있으면 그 환경의 Python을 사용해도 됩니다. 예시는 드라이버가 CUDA 12.8용 PyTorch를 지원하는 경우입니다. 설치 전에 `nvidia-smi`에서 GPU와 드라이버를 확인하고, GPU 세대 또는 드라이버 조건이 다르면 [PyTorch 공식 설치 안내](https://pytorch.org/get-started/locally/)에서 Windows용으로 맞는 CUDA 빌드를 선택합니다.

```powershell
nvidia-smi
py -3.12 -m venv .venv-train
$TrainPython = ".\.venv-train\Scripts\python.exe"
& $TrainPython -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128
& $TrainPython -m pip install -r tools/requirements-train.txt -r tools/requirements-gguf.txt
& $TrainPython -c "import torch; print(torch.__version__, torch.version.cuda); print(torch.ones(1, device='cuda')); print(torch.cuda.get_device_name(0))"
```

마지막 줄에는 GPU에서 만든 CUDA 텐서와 GPU 이름이 나와야 합니다. 학습은 NVIDIA GPU에서 수행합니다. GGUF 변환에는 스크립트가 처음 한 번 내려받는 llama.cpp b6500 Windows x64 CPU 배포본을 사용하므로 CMake나 Visual Studio를 별도로 빌드 환경으로 준비할 필요가 없습니다. [PyTorch Windows CUDA 휠](https://pytorch.org/get-started/previous-versions/) · [llama.cpp b6500 배포본](https://github.com/ggml-org/llama.cpp/releases/tag/b6500)

### 데이터 검수와 실행

팀이 `data/intents.json`에서 실제 시연에 쓸 문장을 검수합니다. `train`과 `test` 사이에 표현만 조금 바꾼 중복이 없는지 확인하고, 팀에서 수정한 부분을 기록합니다. 실행 명령은 해당 데이터를 복사해 보관하고, 데이터 생성 → GPU 학습·LoRA 병합 → 베이스·튜닝 GGUF 변환 → 전달 폴더 및 학습 증빙 생성을 순서대로 처리합니다. 자동 다운로드로 인해 첫 실행에는 인터넷이 필요합니다.

검수에서 `if_empty`의 첫 평가 문장을 작업등 소등 조건을 설명하는 표현으로 바꿨습니다. 빈자리가 확인됐을 때만 소등하라는 요구는 유지했고, 해당 평가 사례 7개에 변경을 반영했습니다.

```powershell
& $TrainPython -m tools.train_desktop
```

PyCharm에서는 CUDA PyTorch가 설치된 기존 환경을 프로젝트 인터프리터로 선택하고 `Train and export for Jetson` 실행 구성을 사용합니다.

기본값은 GPU 0번, 2 epoch, 배치 2, 누적 8입니다. VRAM이 부족하면 `--batch-size 1 --accumulation 16`을 붙입니다. GPU가 여러 대라면 `--gpu`에 학습할 GPU 번호를 지정합니다. 학습 완료 뒤 변환만 다시 실행하거나 학습부터 별도 폴더에서 새로 진행할 수 있습니다.

```powershell
# 완료된 학습의 변환만 다시 실행
& $TrainPython -m tools.train_desktop --stage export

# 다른 설정으로 재학습하되 기존 실행 기록을 보관
& $TrainPython -m tools.train_desktop --run-dir runs/desktop-b1 --batch-size 1 --accumulation 16
```

### Jetson에 전달

`runs/desktop/jetson-handoff/`에는 아래 세 파일이 Jetson 프로젝트와 동일한 계층으로 만들어집니다. 압축을 푼 프로젝트를 Jetson에 복사한 뒤, 아래 파일을 각 디렉터리에 옮깁니다. `runs/desktop/training-evidence.zip`은 제출용으로 보관합니다. 학습 장치·설정·손실 기록, 원본 문장, 학습·평가셋, 사용한 베이스 모델 리비전과 배포 파일의 SHA-256이 들어 있습니다.

| 전달 파일 | Jetson 프로젝트 경로 |
|---|---|
| 베이스 GGUF | `models/workbench-base-q8.gguf` |
| 튜닝 GGUF | `models/workbench-tuned-q8.gguf` |
| 고정 평가셋 | `data/generated/test_cases.jsonl` |

Jetson의 Serial 포트와 카메라 번호는 장치에 맞춰 설정합니다. 평가용 조도 경계나 상태판 각도를 조정해야 한다면 두 비교 실행에서 동일한 값을 사용하고, 평가 사례가 전제하는 조건과 맞는지 확인합니다.

## 2. Jetson 및 Arduino 준비

처음 설치하는 보드는 [Jetson 설치 및 실물 시연 절차](docs/jetson-deployment.md)를 따른다.

수업 환경인 **Jetson Orin Nano, JetPack 6.2, Ubuntu 22.04, Arduino Uno**를 기준으로 구성했습니다. Jetson에 맞는 CUDA PyTorch와 JetPack의 TensorRT Python 바인딩은 수업 환경을 사용합니다. Windows에서 쓰는 PyTorch 환경과 별개입니다. 아래 명령은 **Jetson의 프로젝트 루트**에서 실행합니다.

```bash
/usr/bin/python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -c 'import torch; print(torch.__version__, torch.cuda.is_available()); assert torch.cuda.is_available()'
python -m pip install -r requirements-base.txt -r requirements-vision.txt
python -c 'import cv2, tensorrt, torch; print(cv2.__version__, tensorrt.__version__, torch.cuda.is_available())'
curl --fail --location https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt --output models/yolo11n.pt
docker pull ghcr.io/nvidia-ai-iot/llama_cpp:r36.4-tegra-aarch64-cu126-22.04
```

모델과 Docker 이미지를 받은 뒤 인터넷을 끌 수 있습니다. 수업 이미지의 `--jinja` 함수 호출과 Jetson GPU 구성이 전제입니다. 이미 다른 팀 프로그램이 포트 8080을 쓰고 있다면 아래 실행 스크립트의 두 번째 인자로 새 포트를 주고 `llm.base_url`도 같은 값으로 바꿉니다.

### 결선

| 장치 | 연결 |
|---|---|
| USB 카메라 | Jetson USB. `vision.camera`에 장치 번호 또는 Linux의 `/dev/video0` 같은 경로 지정 |
| Arduino Uno | Jetson과 USB 연결. `serial.port`는 실제 `/dev/ttyACM0` 또는 `/dev/serial/by-id/…` 경로 사용 |
| LED | Arduino D7 → 220~330 Ω 저항 → LED 애노드. 캐소드는 GND |
| CdS 조도센서 | 실습과 같은 전압 분배. 5V → CdS → A0 → 10 kΩ → GND |
| SG90 | 신호 D9, 전원 5V, GND 공통. 별도 5V 전원을 쓰는 경우 Arduino에 신호와 공통 GND만 연결하고 서로 다른 전원의 +5V를 묶지 않습니다. |

Arduino IDE에서 `arduino/workbench_controller/workbench_controller.ino`를 Arduino Uno에 업로드합니다. 보드 부팅 시 LED는 꺼지고 서보는 90° 중립 위치에 놓입니다. 카메라는 한 자리만 보도록 두고, 작업면 조도가 바뀔 때 조도센서 수치를 보면서 `dark_max`·`bright_min`을 정합니다. 두 값 사이에는 밝기 불확실 구간이 생깁니다. 제어 LED가 조도센서 값을 직접 크게 바꾸지 않도록 배치합니다. 서보 각도는 상태판 화살표가 걸리지 않는 위치로 정합니다.

```bash
python -m tools.probe_hardware arduino
python -m tools.probe_hardware camera
```

첫 명령에서 조도 수치와 펌웨어 상태가 나오고, 두 번째에서 착석 시 `occupied`, 충분히 밝은 빈 화면에서 `empty`가 나오는지 확인합니다. 보드 포트를 여는 과정에서 Uno가 재부팅할 수 있습니다. 실제 카메라의 모든 프레임이 정상이며 검출 점수가 기준 미만일 때만 빈자리로 분류합니다. 화면이 어둡거나 대비가 낮거나 애매한 탐지가 남으면 `unknown`으로 처리합니다. 가림이 있는 장면의 오분류는 별도로 확인합니다. 이는 단일 작업대 카메라의 처리 규칙이며, 검출 오류는 현장에서 반드시 확인합니다.

## 3. 실행 및 16주차 시연

터미널 1에서 서버를 띄우고 터미널 2에서 루프백 헬스 응답을 확인합니다. 필요하면 Jetson 측 `tegrastats`로 모델 두 개가 동작할 때의 RAM과 전력도 함께 기록합니다.

```bash
# 터미널 1
bash scripts/serve_jetson.sh models/workbench-tuned-q8.gguf

# 터미널 2
curl -fsS http://127.0.0.1:8080/health
python -m workbench --fake --fake-occupancy occupied --fake-light 300 --command '작업대 상태에 맞게 정리해 줘.'
python -m workbench
```

`--fake`에서도 LLM은 실제 로컬 모델이고, 카메라와 Arduino만 모의 장치로 바뀝니다. 실제 모드에서 세 장면의 실제 LED·서보와 LLM 보고를 확인합니다. `/status`는 실행기에서도 제어를 막는 조회 전용 입력이며 프로그램 전체를 조회 전용으로 띄우려면 `--observe`를 사용합니다. `/quit`로 에이전트를 끝냅니다. 에이전트는 매 명령을 독립적으로 처리합니다. 서버를 바꾸려면 터미널 1을 종료하거나 `bash scripts/serve_jetson.sh stop`으로 프로젝트 컨테이너를 정지합니다.

| 시연 장면 | 기대 LED | 기대 상태판 |
|---|---|---|
| 사람 있음, 어두움 | 켜기 | 사용 중 |
| 사람 있음, 밝음 | 끄기 | 사용 중 |
| 빈자리 | 끄기 | 비어 있음 |
| 카메라/조도 불확실 | 유지 | 유지 |

실물과 `--fake` 실행에서는 다음 문구로 제어 범위를 지정합니다. 마침표·물음표·느낌표와 연속 공백은 정규화합니다. 목록 밖 문구는 조회 범위에서만 처리합니다.

| 입력 문구 | 허용되는 동작 |
|---|---|
| 작업대 상태에 맞게 정리해 줘 / 자리 상태에 맞춰 조명과 표시판을 정돈해 줘 | 조명, 상태판 순으로 조정 |
| 작업대 보조등만 맞춰 줘 / 조명만 알맞게 조정해 줘 | 조명 조정 |
| 자리 표시판만 맞춰 줘 | 상태판 조정 |
| 자리가 비어 있으면 보조등을 꺼 줘 | 빈자리일 때 소등 |
| 사람이 있고 어두울 때만 보조등 켜 줘 | 사용 중이면서 어두울 때 점등 |

실행기는 모델이 요청한 함수와 목표 상태를 위 범위 및 센서 결과와 대조한 뒤 Arduino에 보냅니다. 필요한 호출을 모델이 빠뜨리거나 호출이 거부되면 로그와 종료 코드에 실패를 기록합니다. 보호 규칙의 모의 회귀 테스트는 프로젝트 루트에서 `python -m unittest discover -s tests -v`로 실행합니다.

**동작 기록**은 `runs/agent.jsonl`에 있습니다. 카메라와 조도의 센서 결과, 모델의 함수 이름·인자, Arduino ACK, 펌웨어 상태, 최종 보고, 지연이 기록됩니다. `first_actuation_ack_ms`와 `last_actuation_ack_ms`는 명령 접수에서 ACK까지이고, `turn_ms`는 LLM 최종 보고까지입니다. **ACK는 펌웨어가 명령을 받았다는 확인**입니다. 서보가 실제 위치에 도달했는지와 LED가 켜졌는지는 시연에서 직접 확인합니다. ACK 시간 초과는 물리 상태가 확인되지 않은 것으로 보고 이후 동작을 중단합니다.

### 선택 사항 · MQTT

팀에서 모니터링할 로컬 브로커가 있으면 `python -m pip install -r requirements-mqtt.txt`로 선택 의존성을 설치하고 `python -m workbench --mqtt-host 127.0.0.1 --mqtt-topic team/workbench/state` 형태로 실행합니다. MQTT는 ACK를 받은 요청의 펌웨어 상태 발행에 사용합니다. 주제의 핵심 루프와 오프라인 시연에는 기본 실행 명령을 사용합니다.

## 4. 함수 호출과 종단 결과 평가

Jetson에서 베이스 모델을 띄우고 `base.json`을 생성한 후 같은 서버 옵션으로 튜닝 모델을 띄우고 `tuned.json`을 생성합니다. 두 실행에서 **학습 때 보관한 동일 평가셋·동일 조도 임계값·동일 상태판 각도**를 사용합니다. 아래 비교 도구는 평가셋과 설정의 불일치를 감지합니다.

```bash
# 베이스 모델 서버가 켜졌을 때
python -m tools.eval_agent --tag base-q8 --out runs/base.json

# 튜닝 모델 서버가 켜졌을 때
python -m tools.eval_agent --tag tuned-q8 --out runs/tuned.json
python -m tools.compare_agent runs/base.json runs/tuned.json --out runs/agent-comparison.json
```

이 평가는 사용자 문구 허용 목록을 적용하지 않은 모의 보드에서 첫 호출, 전체 이름·인자·순서, 모의 최종 장치 상태, 실패 경로를 측정합니다. `*-report-review.csv`의 마지막 두 열은 사람이 실제 보고의 정확성을 검수하는 칸입니다. 데이터 파일을 재생성해야 한다면 학습과 같은 문장·설정에서 `python -m tools.dataset`을 실행합니다. `--limit`은 환경 점검에서만 쓰고 제출할 성능 수치는 전체 사례를 사용합니다.

### 전문가 모델 FP32·FP16·INT8

에이전트를 종료해 카메라 포트를 비우고, **보정용 촬영과 평가용 촬영을 따로** 진행합니다. 촬영은 팀원과 지정 작업대에 한정합니다. 아래 횟수는 예시이며 다양한 거리, 착석 자세, 빈자리, 밝기별 촬영을 반복합니다. 평가 프레임은 어두운 환경의 실패 사례까지 별도로 라벨링합니다.

```bash
python -m tools.capture_vision --split calibration --groups 40
python -m tools.capture_vision --split evaluation --label occupied --scene '밝은 작업대 착석' --groups 10
python -m tools.capture_vision --split evaluation --label empty --scene '빈 작업대' --groups 10
python -m tools.export_vision --precision fp32 fp16 int8 --calibration-images data/local/vision/calibration/images
python -m tools.eval_vision --labels data/local/vision/evaluation/labels.jsonl \
  --model fp32=models/yolo11n-fp32.engine --model fp16=models/yolo11n-fp16.engine \
  --model int8=models/yolo11n-int8.engine --out runs/vision.json
```

같은 고정 크기 ONNX에서 세 엔진을 빌드하며 TF32를 끕니다. FP16과 INT8은 지정 정밀도를 허용한 엔진으로 일부 연산은 더 높은 정밀도로 실행될 수 있습니다. INT8은 별도 영상으로 보정합니다. 이 변환 코드는 수업의 JetPack에 설치된 TensorRT 10 Python 바인딩을 사용합니다. 비교 결과에서 허용할 정확도와 지연을 검토하고 실제 배포할 엔진을 `vision.model`에 지정합니다. 모델의 GPU 런타임 추론 시간과 프레임 처리 벽시계 시간, 작업대 에이전트의 명령 종단 지연을 보고서에서 분리합니다.

### 센서 융합 비교

실제 시연 로그의 카메라·조도 관측과 미리 정한 목표 LED 상태를 `data/fusion_scenes.example.jsonl` 형식으로 별도 파일에 적습니다. `python -m tools.eval_fusion data/local/fusion_scenes.jsonl --out runs/fusion.json`은 같은 관측에서 카메라 단독 정책과 카메라·조도 결합 정책을 비교합니다. 평가셋이나 예시 파일의 합성 결과를 실제 벤치마크 수치로 쓰지 않습니다.

## 동작 원리와 출처

- 11주차 Serial Lab.1의 A0·D7·D9 결선에 명령 ID를 붙여 응답을 짝짓습니다. Python이 도구와 인자를 확인하고 실제 장치를 실행합니다.
- 13주차의 `llama-server --jinja` 흐름을 사용합니다. 조회·행동마다 도구 결과를 메시지에 넣어 다음 판단과 보고의 근거로 삼습니다. Python 실행기는 도구, 인자, 센서 상태, 요청 범위, 제어 순서를 확인합니다. 고정 평가셋에서는 모델이 시도한 호출 순서를 채점합니다.
- 14주차 Function Calling II의 LoRA 및 재채점 구조에서, Qwen3의 공식 채팅 템플릿과 프로젝트 도구 정의를 데이터 생성·학습·로컬 추론이 공유합니다.
- 12주차 MQTT 실습은 상태 발행 선택 기능에, Jetson Timing/Precision과 ONNX·TensorRT 자료는 전문가 모델 평가에 대응합니다.
- 팀의 실제 결과, 최종 부품 구매 내역, AI 활용 검증 기록, 발표·보고서는 구현 및 시연 확인 후 팀이 작성합니다.

[수업 카메라 실습](https://github.com/bgloh/ai_iot/tree/main/Camera) · [Qwen3 모델과 채팅 템플릿](https://huggingface.co/Qwen/Qwen3-0.6B) · [llama.cpp 함수 호출](https://github.com/ggml-org/llama.cpp/blob/master/docs/function-calling.md) · [Ultralytics TensorRT](https://docs.ultralytics.com/integrations/tensorrt/)
