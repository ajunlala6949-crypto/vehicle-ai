# vehicle-ai

YOLO11n과 ByteTrack으로 주차장 영상 속 차량을 검출·추적하고, **가상 기준선**을 지나가는 차량을 세어 입차(IN)와 출차(OUT)를 판정하는 프로젝트입니다.
**프레임 스킵**과 **ROI(관심 영역) 잘라내기**로 연산량을 줄여, 소형 장치에서도 돌릴 수 있는지를 실험합니다.

## 처리 흐름

```
영상 입력 → (a) 프레임 스킵 → (b) ROI 잘라내기 → ② YOLO11n 차량 검출 → ③ ByteTrack 추적
        → 좌표 복원 → ④ 기준선 통과·방향 판정 → ⑤ CSV 기록
```

| 단계 | 하는 일 |
|---|---|
| 프레임 스킵 | N 프레임마다 한 번만 검출·추적하고, 나머지 프레임은 직전 결과를 그대로 씀 |
| ROI | 영상 위쪽(`--roi_top` 픽셀)을 잘라 YOLO 입력 크기를 줄임 |
| 차량 검출 | YOLO11n, COCO 클래스 2(car)·5(bus)·7(truck), conf 0.25 |
| 추적 | ByteTrack으로 차량마다 ID 부여 |
| 입출차 판정 | 상자 **아래쪽 가운데**가 기준선의 어느 쪽인지 ID별로 기억하고, 바뀌면 방향에 따라 IN/OUT. 같은 ID는 한 번만 셈 |
| 기록 | `events.csv`, `frames.csv`, `summary.csv` 저장 |

설계 근거(ROI를 위쪽만 자르는 이유, 상자 중심 대신 아래쪽을 쓰는 이유 등)는 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)에 정리되어 있습니다.

## 폴더 구성

```
src/
  count_entry_exit.py        입출차 판정 본 코드 (검출 + 추적 + 스킵 + ROI + 판정 + 기록)
experiments/
  run_experiments.py         6개 조건을 각각 실행해 [표 3], [표 4] 생성
  eval.py                    정답과 비교: 차량 수 정확도, 입출차 오차
  check_my_code.py           count_entry_exit.py 동작 검사 (test.mp4 기준)
  track_vehicles.py          Week 5 검출 + ByteTrack 추적
  week05_fps_sweep.py        Week 5 처리 fps(stride)별 추적 품질 실험
  lightweight_experiment.py  Week 6 프레임 스킵 + 해상도 축소 실험
  week02_*, week03_*         초기 실습 (YOLO 테스트, 웹캠, 프레임 추출, 히트맵)
docs/ARCHITECTURE.md         Week 9 구조와 설계 근거
notes/                       주차별 노트, 코드 안내서
results/week09/              조건별 결과 CSV와 표
```

## 설치

Python 3.9 이상에서 확인했습니다.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`yolo11n.pt` 가중치는 처음 실행할 때 ultralytics가 자동으로 내려받습니다.

> 데이터셋(`datasets/`)과 이미지·영상 파일은 용량 때문에 저장소에 포함하지 않았습니다. 직접 준비한 영상을 `datasets/test.mp4`에 두고 실행하세요. 정답 파일은 `datasets/gt_frames.csv`(열: `frame, vehicles`)와 `datasets/gt_events.csv`(열: `in, out`)입니다.

## 사용법

### 입출차 판정

```bash
python src/count_entry_exit.py --video datasets/test.mp4 --line_y 700 \
    --in_direction down --skip 2 --roi_top 360 --out results/week09/skip2_roi
```

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--video` | (필수) | 입력 영상 경로 |
| `--line_y` | (필수) | 기준선의 y 좌표 (원본 픽셀) |
| `--in_direction` | `down` | 입차로 셀 방향 (`down` 또는 `up`) |
| `--skip` | `1` | N 프레임마다 한 번 검출 |
| `--roi_top` | `0` | 위쪽에서 잘라낼 픽셀 수 |
| `--imgsz` | `640` | YOLO 입력 크기 |
| `--out` | `results/week09/test` | 결과 폴더 |

결과 폴더에 저장되는 파일:

| 파일 | 열 |
|---|---|
| `events.csv` | `frame, id, event` (IN/OUT) |
| `frames.csv` | `frame, vehicles` (프레임별 차량 수) |
| `summary.csv` | `frames, calls, fps, cpu_sec, in, out` |

### 전체 실험

```bash
python experiments/run_experiments.py              # 조건마다 3번 반복, 가운데 값 사용
python experiments/run_experiments.py --repeat 1   # 한 번만
python experiments/run_experiments.py --only_eval  # 다시 돌리지 않고 정답 비교만
```

결과는 `results/week09/table3.csv`(경량화 비교)와 `table4.csv`(입출차 집계)에 저장됩니다.

### 코드 검사

```bash
python experiments/check_my_code.py
```

## 실험 결과 (test.mp4, 38초, 1144 프레임)

기준선 y = 700, ROI는 위쪽 360 픽셀을 잘라냄.

**[표 3] 경량화 비교**

| 조건 | 검출 호출 수 | 처리 FPS | 총 CPU 시간(코어·초) | 기준 대비 CPU(%) | 차량 수 정확도(%) |
|---|---:|---:|---:|---:|---:|
| 기준 | 1144 | 16.2 | 557.0 | 100.0 | 82.1 |
| skip 2 | 572 | 30.3 | 286.0 | 51.3 | 71.8 |
| skip 3 | 382 | 40.4 | 206.1 | 37.0 | 74.4 |
| skip 5 | 229 | 65.5 | 135.4 | 24.3 | 74.4 |
| ROI | 1144 | 22.3 | 401.2 | 72.0 | 84.6 |
| skip 2 + ROI | 572 | 39.4 | 226.9 | 40.7 | 82.1 |

**[표 4] 입출차 집계**: 6개 조건 모두 정답(입차 3, 출차 0)과 같아 오차 0건.

`skip 2 + ROI`는 CPU 시간을 기준의 약 41%로 줄이면서 차량 수 정확도는 기준과 같았습니다.

## 한계

- `test.mp4`에서는 3대가 모두 같은 방향으로 지나가서 **출차 판정은 아직 검증하지 못했습니다.**
- 기준선을 이 영상에 맞춰 골랐기 때문에 다른 영상에서는 정확도를 다시 확인해야 합니다.
- 추적 ID가 바뀌면 같은 차가 두 번 세어질 수 있습니다.
- 시간 측정값은 실행 환경에 따라 달라지므로 조건 간 비율로만 비교하세요.
