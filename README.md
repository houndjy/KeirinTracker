# KeirinTracker (경륜 실시간 AI 선수 추적 & On-Air 방송 자막 스튜디오)

실시간 경륜(Keirin) 중계 영상 또는 녹화 파일에서 1~7번 선수를 YOLO11m + 1:1 헝가리안 매칭으로 추적하고, **고령·시니어 TV 시청자 가독성에 최적화된 1080p On-Air 방송 자막**을 송출하는 PyQt6 기반 방송 그래픽 스튜디오입니다.

---

## 목차

1. [권장 시스템 사양](#1-권장-시스템-사양)
2. [처음 설치하기 (Windows · NVIDIA GPU 권장)](#2-처음-설치하기-windows--nvidia-gpu-권장)
3. [처음 설치하기 (macOS · Apple Silicon)](#3-처음-설치하기-macos--apple-silicon)
4. [프로그램 실행 방법](#4-프로그램-실행-방법)
5. [실행 직후 초기 설정 마법사 (Wizard) 사용법](#5-실행-직후-초기-설정-마법사-wizard-사용법)
6. [생방송 오퍼레이터 조작 & 단축키](#6-생방송-오퍼레이터-조작--단축키)
7. [vMix / OBS 투명 배경(NDI Alpha) 연동](#7-vmix--obs-투명-배경ndi-alpha-연동)
8. [대량 영상 자동 렌더링 (배치 CLI)](#8-대량-영상-자동-렌더링-배치-cli)
9. [로컬 AI 모델 재학습 (선택)](#9-로컬-ai-모델-재학습-선택)
10. [자주 발생하는 문제 해결 (Troubleshooting)](#10-자주-발생하는-문제-해결-troubleshooting)

---

## 1. 권장 시스템 사양

| 항목 | 권장 사양 (생방송 1080p 60fps) | 최소 사양 (파일 재생 / 테스트) |
|---|---|---|
| **OS** | Windows 10 / 11 (64-bit) | Windows 10+ 또는 macOS 13+ (Apple Silicon) |
| **Python** | **Python 3.11** (3.10~3.12 지원) | Python 3.10+ |
| **GPU** | NVIDIA RTX 3060 / 3080 이상 (CUDA 12.4, VRAM 8GB+) | Apple Silicon MPS 또는 CPU (속도 저하) |
| **모델 가중치** | `keirin_model_yolo11m_v13.pt` (저장소에 기본 포함, 40.5MB) | 동일 |

> **참고**: RTX 3080 + CUDA FP16 환경 기준 `keirin_model_yolo11m_v13.pt` 추론 속도는 약 **8~10ms/frame (95+ FPS)** 입니다.

---

## 2. 처음 설치하기 (Windows · NVIDIA GPU 권장)

### 1단계: 필수 도구 설치
- **Git**: https://git-scm.com/download/win
- **Python 3.11 (64-bit)**: https://www.python.org/downloads/ (설치 시 **"Add python.exe to PATH"** 반드시 체크)
- **NVIDIA 최신 그래픽 드라이버**: CUDA 12.4 이상 지원 버전

### 2단계: 저장소 복제 (Clone)
PowerShell 또는 명령 프롬프트(CMD)를 열고 원하는 폴더에서 실행합니다.

```powershell
git clone https://github.com/houndjy/KeirinTracker.git
cd KeirinTracker
```

> 기본 AI 모델 파일(`keirin_model_yolo11m_v13.pt`)이 저장소에 포함되어 있어 별도 모델 다운로드 없이 바로 실행할 수 있습니다.

### 3단계: 가상환경(`.venv`) 생성 및 활성화

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

> PowerShell 실행 정책 오류가 뜨면 아래 명령으로 현재 창만 허용한 뒤 다시 활성화하세요:
> ```powershell
> Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
> .\.venv\Scripts\Activate.ps1
> ```

### 4단계: PyTorch (CUDA GPU 버전) 먼저 설치 ⚠️ 중요
`requirements.txt`를 바로 설치하면 CPU용 PyTorch가 깔릴 수 있으므로, **반드시 CUDA용 PyTorch를 먼저 설치**하세요.

```powershell
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

### 5단계: 핵심 패키지 설치

```powershell
pip install -r requirements.txt
```

### 6단계: GPU 인식 정상 여부 확인

```powershell
python -c "import torch, PyQt6, ultralytics, cv2, scipy; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

출력에 `CUDA: True NVIDIA GeForce ...` 가 나오면 설치 완료입니다!

---

## 3. 처음 설치하기 (macOS · Apple Silicon)

```bash
git clone https://github.com/houndjy/KeirinTracker.git
cd KeirinTracker

python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install torch torchvision
pip install -r requirements.txt
```

> Apple Silicon(M1/M2/M3/M4)에서는 자동으로 `MPS` 가속이 활성화됩니다.

---

## 4. 프로그램 실행 방법

### Windows — 간편 실행 (권장)
폴더 안의 **`run.bat`** 을 더블클릭하거나 터미널에서 실행합니다.

```powershell
.\run.bat
```

`run.bat`은 다음 순서로 Python 실행 파일을 자동 탐색합니다:
1. 환경변수 `KEIRIN_PYTHON` (커스텀 가상환경 지정 시)
2. 프로젝트 폴더 내 `.venv\Scripts\python.exe` 또는 `venv\Scripts\python.exe`
3. 방송 PC 기본 경로 (`%USERPROFILE%\Desktop\to win\venv\Scripts\python.exe`)
4. 시스템 전역 `py -3` 또는 `python`

다른 위치의 가상환경을 쓰고 싶다면 실행 전 환경변수를 지정할 수 있습니다:
```powershell
$env:KEIRIN_PYTHON = "C:\path\to\your\venv\Scripts\python.exe"
.\run.bat
```

### Windows / macOS — 직접 실행
가상환경을 활성화한 상태에서 실행합니다.

```powershell
python main.py
```

macOS에서는 **`run.command`** 를 더블클릭해도 실행됩니다 (`chmod +x run.command` 최초 1회 필요).

---

## 5. 실행 직후 초기 설정 마법사 (Wizard) 사용법

프로그램을 실행하면 **설정 마법사(Wizard)** 창이 먼저 열립니다.

1. **입력 소스 선택**
   - **동영상 파일**: 로컬 `.mp4`, `.mxf`, `.mov`, `.mkv` 경주 영상을 선택해 테스트·편집.
   - **라이브 캡처보드 / 카메라**: Blackmagic, Elgato, Magewell, vMix Virtual Capture 등 실시간 방송 입력 장치 선택 (1080p60 MJPG 자동 요청).
2. **출주표(선수 명단·훈련지) 불러오기**
   - **KSPO 공공데이터 API 연동**: 인증키(Service Key), 경주일(`YYYYMMDD`), 경주 번호를 입력해 자동 로드.
     - 매번 키를 입력하지 않으려면 OS 환경변수 `KSPO_API_KEY` 를 등록해 두면 자동 입력됩니다.
   - **JSON 파일 불러오기** 또는 **수동 입력**: 1~7번 선수 이름·훈련지·등급을 직접 입력/수정할 수 있습니다.
   - **연대 자동 판별**: `개인`이 아닌 같은 훈련지 선수가 2명 이상이면 자동으로 연대 리본 연결선과 이름표 훈련지 칩(색상 1:1 매칭)이 활성화됩니다.
3. **오버레이 프리셋 선택**
   - **`A` TV 방송형 (권장)**: 100% 불투명 플랫 화이트 카드 + 좌측 차번 블록 + 우측 훈련지 칩.
   - **`B` 팀 연대형**: 좌측 도형 훈련지 배지 + 원형 차번 배지 + 선수 이름.
4. **시작 버튼 클릭** → **컨트롤 스튜디오(Preview + 제어 독)** 와 **별도 On-Air 송출 창(Program Output)** 이 열립니다.

---

## 6. 생방송 오퍼레이터 조작 & 단축키

한글/영문 입력기(IME) 상태와 무관하게 Windows · macOS 모두에서 동작합니다.

| 단축키 | 기능 |
|---|---|
| **`1` ~ `7`** | 해당 차번 선수 포커스 토글 (하단 중앙 포커스 카드 표시 + 타 선수 디밍) |
| **`0`** | 선수 포커스 해제 |
| **`H`** | 전체 오버레이 ON / OFF (긴급 자막 내리기) |
| **`T`** | 연대 연결선(두꺼운 3중 리본 아치) ON / OFF |
| **`M`** | 오버레이 프리셋 전환 (`A TV 방송형` ↔ `B 팀 연대형`) |
| **`G`** | 송출 배경 모드 전환 (`영상` → `그린스크린 크로마키` → `투명 Alpha/NDI`) |
| **`K`** | 스카이라인 레일 모드 ON / OFF |
| **`S`** | 흔들림 억제 강도 전환 (`강함` ↔ `표준`) |
| **`Shift + R`** | 트래커 & 색도 보정 즉시 리셋 (갑작스러운 카메라 전환/오작동 대응) |
| **`B`** | AI 디버그 BBox 표시 (Preview 창 전용 — On-Air 송출 화면에는 절대 노출 안 됨) |
| **`P`** | Preview 영상 표시 ON / OFF (부하 절감용) |
| **`Space`** | 파일 재생 모드 일시정지 / 재생 |

### 주요 실시간 제어 기능 (우측 제어 독)
- **7명 선수 라이브 스트립**: 각 선수의 인식 상태 LED 확인, 개별 **Mute(숨기기)**, **ID 스왑(3↔7번 등 오인식 즉시 맞바꾸기)**.
- **라이브 신뢰도 임계값(`conf`)**: 낮출수록 멀리 있거나 가려진 선수를 잘 잡지만 오검출 위험이 늘고, 높일수록 확실한 선수만 깔끔하게 표시됩니다 (기본 `0.22` ~ 권장 `0.25~0.35`).
- **필터 반응속도(`smoothing`)**: 낮출수록 움직임이 묵직·부드러워지고, 높일수록 선수 움직임을 즉각 따라갑니다.
- **수동 녹화(`REC`)**: 상단 바의 REC 버튼으로 현재 오버레이가 입혀진 1080p MP4를 타임스탬프 파일명으로 즉시 녹화.

---

## 7. vMix / OBS 투명 배경(NDI Alpha) 연동

송출 PC에서 vMix·OBS로 투명 배경(Straight RGBA) 자막만 넘기려면:

1. **NDI Runtime 설치**: https://ndi.video/tools/ 에서 NDI Tools / Runtime 설치
2. **`ndi-python` 설치** (가상환경 활성화 상태):
   ```powershell
   pip install ndi-python
   ```
3. 프로그램 실행 후 배경 모드를 **`G` 키**로 **`Alpha (NDI)`** 로 전환하면 `KeirinTracker Overlay` NDI 소스로 1080p 투명 알파 자막이 비동기 송출됩니다.
4. NDI 없이 연동하려면 배경 모드를 **그린스크린(`G`)** 으로 전환해 별도 송출 창(Program Output)을 보조 모니터 전체화면으로 띄우고 캡처/크로마키로 받을 수 있습니다.

---

## 8. 대량 영상 자동 렌더링 (배치 CLI)

GUI 없이 폴더 내 여러 경주 영상을 한 번에 렌더링할 때 사용합니다.

```powershell
# 대상 파일 목록 미리 확인 (dry-run)
python cli_batch.py --input-dir "D:\videos\raw" --output-dir "D:\videos\out" --dry-run

# 실제 일괄 렌더링 (CUDA 자동 감지, 완료 로그 기반 이어받기 지원)
python cli_batch.py `
  --input-dir "D:\videos\raw" `
  --output-dir "D:\videos\out" `
  --preset A `
  --conf 0.30 `
  --resume-manifest "batch_done.jsonl"
```

주요 옵션:
- `--preset A|B` : 방송 오버레이 스타일 (`A` 표준 / `B` 훈련지 배지)
- `--device auto|cuda|mps|cpu` : 추론 장치 강제 지정
- `--lineup-json lineup.json` : 출주표 JSON 적용
- `--shard 1/4` : 여러 대의 PC/프로세스로 작업 분할 처리

---

## 9. 로컬 AI 모델 재학습 (선택)

새 경륜장 조명이나 추가 데이터셋으로 모델을 재학습할 때 사용합니다.

```powershell
pip install -r requirements-train.txt

# Roboflow 데이터셋 다운로드 시 (API 키는 코드에 적지 말고 환경변수 사용)
$env:ROBOFLOW_API_KEY = "YOUR_API_KEY"

# 컬러 보존 HSV 증강(3번 빨강 ↔ 7번 분홍 보호)으로 YOLO11m 학습
python train_yolo11.py `
  --model yolo11m.pt `
  --data "datasets/Keirin-Tracking-13/data.yaml" `
  --imgsz 640 `
  --epochs 45 `
  --batch 8 `
  --workers 0
```

> RTX 3080 (10GB VRAM) 기준 `imgsz=640, batch=8` 설정이 VRAM ~5.5GB로 안정적이며 에폭당 약 80초 소요됩니다.

---

## 10. 자주 발생하는 문제 해결 (Troubleshooting)

- **`No installed Python found!` / `[ERROR] Python 3 not found.`**
  - `.venv`가 아직 없거나 PATH에 Python이 등록되지 않은 경우입니다. 위 [2단계~3단계](#2-처음-설치하기-windows--nvidia-gpu-권장)대로 `.venv`를 만들거나 `KEIRIN_PYTHON` 환경변수에 `python.exe` 전체 경로를 지정하세요.
- **실행은 되는데 FPS가 5~10으로 너무 느림 (`CPU` 표시)**
  - CPU 전용 PyTorch가 설치된 상태입니다. 아래 명령으로 CUDA 버전을 덮어씌워 주세요:
    ```powershell
    pip uninstall -y torch torchvision
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
    ```
- **한글 이름이 깨지거나 네모(`□□□`)로 보임**
  - Windows 기본 `Malgun Gothic`(맑은 고딕) / macOS `Apple SD Gothic Neo` 폰트를 사용합니다. 원격/헤드리스 환경에서는 `QT_QPA_PLATFORM=offscreen`을 쓰지 말고 일반 GUI 세션에서 실행하세요.
- **보안 참고**
  - 로컬 설정(`settings.json`), API 키(`.env`), 베이스 모델(`yolo11m.pt`), 테스트 영상(`*.mp4`, `*.mxf`)은 `.gitignore`에 의해 Git 커밋에서 자동 제외됩니다.
