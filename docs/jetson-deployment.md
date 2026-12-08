# Jetson 설치 및 실물 시연 절차

수업 환경인 Jetson Orin Nano, JetPack 6.2 계열, Ubuntu 22.04와 Arduino Uno를 기준으로 한다. Jetson에 CUDA 지원 PyTorch가 설치돼 있고, 코드와 학습 모델은 랩톱에 있다고 가정한다. SSH로 실행해도 화면 출력 없이 USB 카메라를 점검할 수 있다.

## 1. Jetson 확인 및 소스 전송

Jetson 터미널에서 확인한다.

```bash
uname -m
head -n 1 /etc/nv_tegra_release
df -h .
sudo apt update
sudo apt install git curl python3-venv v4l-utils
```

저장소 주소를 넣어 아래 명령을 실행한다. 기존 복제본이면 해당 폴더에서 `git pull --ff-only`를 실행한다. `ae4a653` 또는 해당 커밋이 포함된 버전에는 서버 시작 수정과 장치 제어 규칙이 들어 있다.

```bash
git clone '<저장소 URL>' jetson-workbench-agent
cd jetson-workbench-agent
git log -1 --oneline
git merge-base --is-ancestor ae4a653 HEAD && echo 'Deployment fixes present'
mkdir -p models
```

랩톱 PowerShell을 로컬 프로젝트 루트에서 열고 아래 명령의 계정과 주소를 Jetson SSH 접속 정보로 바꾼다. 첫 시연에는 tuned GGUF만 필요하며, base GGUF는 비교 평가에 사용한다.

```powershell
scp models/workbench-tuned-q8.gguf models/workbench-base-q8.gguf '계정@주소:~/jetson-workbench-agent/models/'
```

Jetson 프로젝트 루트에서 카메라 모델을 받는다. 학교 네트워크에서 다운로드가 막히면 동일한 파일을 랩톱에서 받아 `scp`로 옮긴다. 고정 평가셋 `data/generated/test_cases.jsonl`은 소스와 함께 내려온다.

```bash
curl -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt -o models/yolo11n.pt
ls -lh models/workbench-{base,tuned}-q8.gguf models/yolo11n.pt
```

## 2. Python과 Docker 준비

시스템 Python에서 PyTorch가 보이는 보드의 예시다. 이미 CUDA 지원 PyTorch를 포함한 전용 가상환경이 있다면 해당 환경을 활성화하고, 아래의 가상환경 생성 두 줄을 건너뛴다. 새 터미널을 열 때마다 올바른 환경을 활성화한다.

```bash
/usr/bin/python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -c 'import sys, torch; print(sys.executable, torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.ones(1, device="cuda"))'
```

기존 Jetson용 PyTorch와 torchvision의 버전을 고정한 상태에서 프로젝트 의존성을 설치한다. torchvision을 가져오지 못하거나 연산자 오류가 나면, 기존 Jetson용 torch에 대응하는 torchvision을 먼저 준비한다. 제약 충돌이 나면 오류에 표시된 패키지의 호환성을 확인한다.

```bash
torch_constraints=$(mktemp)
python -c 'from importlib.metadata import version; print("torch==" + version("torch")); print("torchvision==" + version("torchvision"))' > "$torch_constraints" &&
python -m pip install -c "$torch_constraints" -r requirements-base.txt -r requirements-vision.txt
python -c 'import serial, cv2, ultralytics, torch, torchvision; print(serial.__file__, cv2.__version__, torch.__version__, torchvision.__version__); assert torch.cuda.is_available()'
```

Docker가 없다면 Ubuntu의 `docker.io` 패키지를 설치하고 데몬을 시작한다. 수업 이미지에 Docker가 이미 설치돼 있으면 기존 설치를 사용한다.

```bash
sudo apt install docker.io
sudo systemctl enable --now docker
```

`sudo docker info --format '{{json .Runtimes}}'`에서 `nvidia`가 보여야 한다. 빠져 있다면 보드의 JetPack에 맞는 NVIDIA Container Toolkit을 설치한 뒤 Docker 런타임을 구성한다. `nvidia-ctk`가 설치된 경우 아래 명령으로 등록한다. Docker 재시작은 해당 보드의 실행 중인 컨테이너에 영향을 줄 수 있으므로 공유 보드에서는 먼저 사용 여부를 확인한다.

```bash
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
sudo docker info --format '{{json .Runtimes}}'
```

프로젝트 스크립트는 R36.4 계열 이미지를 사용하고 자동 다운로드를 끈 상태로 시작하므로, 처음에 이미지를 받는다.

```bash
sudo docker pull ghcr.io/nvidia-ai-iot/llama_cpp:r36.4-tegra-aarch64-cu126-22.04
```

참고 문서 [NVIDIA JetPack 6.2.1 구성](https://docs.nvidia.com/jetson/jetpack/6.2.1/introduction/index.html) · [NVIDIA Container Toolkit 설치 및 Docker 구성](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)

## 3. Arduino 및 카메라 연결

1. 랩톱의 Arduino IDE에서 Arduino Uno와 해당 포트를 선택해 `arduino/workbench_controller/workbench_controller.ino`를 업로드한다. IDE의 시리얼 모니터를 닫고 Uno를 Jetson에 USB로 연결한다.
2. 결선은 [README의 Jetson 및 Arduino 준비](../README.md#2-jetson-및-arduino-준비)를 따른다. Arduino 기준 보조 LED는 D7, 서보 신호는 D9, CdS 분압 출력은 A0이다.
3. USB 카메라를 Jetson에 직접 연결하고, 착석자의 상체와 빈자리를 구분할 수 있게 한 자리 위주로 고정한다.

```bash
ls -l /dev/ttyACM* /dev/ttyUSB* /dev/serial/by-id/ 2>/dev/null
v4l2-ctl --list-devices
id -nG
```

`config/jetson.json`에서 `serial.port`를 실제 Arduino 포트로 바꾼다. `/dev/serial/by-id/`에 Arduino 링크가 있으면 해당 경로를 사용할 수 있다. `vision.camera`에는 USB 카메라의 번호 또는 `"/dev/video0"` 같은 실제 캡처 장치 경로를 넣는다. 기본값은 `/dev/ttyACM0`과 카메라 번호 `0`이다.

포트 접근이 거부되고 장치 소유 그룹이 `dialout`이라면, 현재 사용자를 그룹에 추가한 뒤 SSH나 데스크톱 세션에서 완전히 로그아웃하고 다시 로그인한다.

```bash
sudo usermod -aG dialout "$USER"
```

다시 접속하면 `id -nG`에서 그룹을 확인한다. Python 점검과 에이전트 실행은 일반 사용자로 한다. `serial.__file__`이 `~/.local`을 가리키는 환경에서 `sudo python`을 사용하면 해당 패키지를 불러오지 못할 수 있다.

## 4. LLM 없이 하드웨어 확인 및 보정

프로젝트 루트에서 가상환경을 활성화하고 각각 실행한다.

```bash
python -m tools.probe_hardware arduino
python -m tools.probe_hardware camera
```

- **Arduino**에서 조도 샘플 3개와 LED·서보 상태가 출력된다. 밝은 장면과 어두운 장면에서 반복 측정해 `light.dark_max`와 `light.bright_min`을 정한다. 두 임계값 사이의 조도는 미확인으로 처리한다.
- **카메라**에서 착석 시 `occupied`, 관측 가능한 빈자리에서 `empty`가 나오는지 확인한다. 옆자리가 포함되면 카메라 방향이나 `vision.roi`를 조정한다. 작업면이 어두워도 착석자는 검출돼야 착석·어두움 시연이 가능하다.
- `vision.samples`의 기본값은 3이다. 한 번의 조회에서 프레임 3장을 읽으며, 별도의 초당 프레임 제한 없이 기본값으로 시연한다.

## 5. 서버 시작 및 실물 시연

터미널 1에서 프로젝트 루트로 이동한 뒤 실행한다.

```bash
sudo bash scripts/serve_jetson.sh models/workbench-tuned-q8.gguf
```

터미널 2에서도 프로젝트 루트로 이동해 가상환경을 활성화한다. 서버 상태 확인, 모의 제어, 실물 조회, 실물 제어 순서로 진행한다.

```bash
curl -fsS http://127.0.0.1:8080/health
python -m workbench --fake --fake-occupancy occupied --fake-light 300 --command '작업대 상태에 맞게 정리해 줘.'
python -m workbench --observe --command '지금 작업대 상태만 알려 줘.'
python -m workbench
```

대화형 프롬프트에 `작업대 상태에 맞게 정리해 줘.`를 입력해 아래 장면을 확인한다. 같은 프로세스에서 반복하면 명령마다 Arduino 시리얼 연결을 새로 열 때 발생할 수 있는 보드 리셋을 피할 수 있다. 유지 검증은 먼저 LED를 켜고 상태판을 움직인 다음 진행한다.

| 장면 | LED | 서보 상태판 |
|---|---|---|
| 착석 · 어두움 | 켜짐 | 사용 중 |
| 착석 · 밝음 | 꺼짐 | 사용 중 |
| 빈자리 · 관측 가능 | 꺼짐 | 비어 있음 |
| 점유 또는 조도 미확인 | 기존 상태 유지 | 기존 위치 유지 |

센서 결과, 한국어 보고, Arduino ACK와 실물 움직임을 대조한다. ACK는 펌웨어 응답이므로 실제 LED와 화살표도 직접 확인한다. 화살표 위치를 맞출 때는 `sign.occupied_angle`과 `sign.empty_angle`을 조정한다. 허용되는 제어 문구는 README의 시연 절에 있다. `/status`로 조회하고 `/quit`로 종료한다. 서버는 Ctrl+C 또는 아래 명령으로 종료한다.

```bash
sudo bash scripts/serve_jetson.sh stop
```

## 6. 문제 해결 및 결과 보관

| 증상 | 확인할 내용 |
|---|---|
| `No module named 'serial'` | 가상환경을 활성화하고 `python -m pip install -r requirements-base.txt`로 의존성을 설치한다. 같은 터미널에서 `python -c 'import sys, serial; print(sys.executable, serial.__file__)'`를 실행한 뒤 sudo 없이 점검한다. |
| `Permission denied: /dev/ttyACM0` | `ls -l /dev/ttyACM0`와 `id -nG`로 장치 소유 그룹과 로그인 세션 권한을 확인한다. |
| 포트가 없거나 응답 시간이 초과됨 | USB 데이터 케이블, 실제 포트 경로, 업로드한 스케치, IDE 시리얼 모니터 등 다른 프로그램의 포트 점유를 확인한다. |
| 카메라를 열지 못함 | `v4l2-ctl --list-devices`에서 실제 영상 장치를 찾고, 카메라를 열어 둔 다른 프로그램을 종료한다. |
| `exec: "--model": executable file not found` | 최신 `scripts/serve_jetson.sh`에서 이미지의 명령으로 `llama-server`가 명시돼 있는지 확인한다. |
| 서버 포트 충돌 | 실행 스크립트의 두 번째 인자로 사용 가능한 포트를 주고, `llm.base_url`과 헬스 확인 URL에도 같은 포트를 지정한다. |

실물 실행 로그는 `runs/agent.jsonl`에 저장되며 Git에서 제외되므로 필요한 로그를 별도로 옮긴다. 시연이 안정되면 [README의 평가 절차](../README.md#4-함수-호출과-종단-결과-평가)에 따라 베이스·튜닝 GGUF 비교, TensorRT 정밀도 비교, 센서 융합 평가를 실행한다. TensorRT 변환에는 JetPack의 TensorRT 10 Python 바인딩이 필요하다.
