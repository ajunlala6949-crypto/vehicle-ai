# Week 9 코드 안내서

`src/count_entry_exit.py`와 `experiments/eval.py`가 하는 일을 블록별로 정리했습니다. 코드는 Claude(AI)가 작성했습니다. 블록마다 있는 질문에 자기 말로 답해 두면 논문 2.3과 질의응답 준비에 쓸 수 있습니다.

## 전체 순서

1. 블록별로 코드를 읽고 질문에 답합니다. (A, C)
2. 검사 도구로 코드가 맞게 도는지 확인합니다. (B)
3. 사진을 보고 정답을 셉니다. (D)
4. 실험을 돌려 [표 3]과 [표 4]를 얻습니다. (E)

## A. src/count_entry_exit.py

위에서 아래로 이어지는 한 파일입니다.

### A-1. 준비

`Path`는 결과 폴더를 만들 때 씁니다.

```python
"""가상 기준선을 이용한 차량 입출차 판정.
track_vehicles.py(검출+추적)에 ROI, 프레임 스킵, 판정 단계를 얹은 것.
"""
import argparse, csv, time
from pathlib import Path
import cv2
from ultralytics import YOLO
```

### A-2. 기준선 함수

노션은 상자 중심 `cy`를 넣었지만, 우리는 상자 **아래쪽** `y`를 넣습니다.

```python
def which_side(y, line_y):
    """상자 아래쪽 y가 기준선 아래면 +1, 위면 -1"""
    return 1 if y > line_y else -1
```

**한 문장으로 답해 보기:** 왜 중심 대신 아래쪽을 쓸까요? (힌트: 차가 다가오면 상자가 어느 방향으로 커지나요?)

### A-3. 기억할 변수들 (블록 1, 2)

노션에 `counts`, `cars`, `calls`, `c0`가 추가됐습니다. `c0`는 CPU 시간을 재기 시작하는 점입니다.

```python
def main(a):
    model = YOLO("yolo11n.pt")
    cap = cv2.VideoCapture(a.video)

    last_side = {}      # 블록 1: ID별로 마지막에 기준선의 어느 쪽이었는지
    counted = set()     # 블록 2: 이미 집계한 ID (중복 집계 방지)
    entries, exits = 0, 0
    events = []         # (프레임 번호, ID, IN/OUT)
    counts = []         # (프레임 번호, 차량 수)
    cars = []           # 직전 검출 결과: (ID, 상자 아래쪽 y)
    frame_idx, calls = 0, 0
    t0, c0 = time.time(), time.process_time()
```

**한 문장으로 답해 보기:** `last_side`와 `counted`는 각각 무엇을 막거나 기억하나요?

### A-4. 프레임 읽기

노션과 같습니다.

```python
    while True:
        ok, frame = cap.read()
        if not ok:
            break
```

### A-5. 프레임 스킵과 ROI (블록 3, 4)

가장 많이 바뀐 곳입니다. `frame[a.roi_top:]`이 위쪽을 잘라내고, `box[3] + a.roi_top`이 잘라낸 만큼 다시 더합니다. `counts.append`는 `if` **바깥**에 있어야 합니다.

```python
        # 블록 3: N프레임마다 1회만 검출+추적. 나머지는 직전 결과를 그대로 쓴다
        if frame_idx % a.skip == 0:
            roi = frame[a.roi_top:]                # 블록 4: ROI. 위쪽을 잘라낸다
            res = model.track(roi, classes=[2, 5, 7], conf=0.25, imgsz=a.imgsz,
                              tracker="bytetrack.yaml", persist=True, verbose=False)[0]
            calls += 1
            cars = []
            if res.boxes.id is not None:
                for box, tid in zip(res.boxes.xyxy.tolist(), res.boxes.id.int().tolist()):
                    cars.append((tid, box[3] + a.roi_top))   # 원본 좌표로 복원
        counts.append((frame_idx, len(cars)))
```

**한 문장으로 답해 보기:** `roi_top`을 다시 더하지 않으면 기준선 판정이 어떻게 틀릴까요?

### A-6. 통과와 방향 판정 (블록 5)

판정 방법은 노션과 같습니다. `last_side[tid] = side`는 `for` 안, 바깥쪽 `if`와 같은 깊이입니다.

```python
        # 블록 5: 기준선 통과와 방향 판정
        for tid, bottom in cars:
            side = which_side(bottom, a.line_y)
            prev = last_side.get(tid)
            if prev is not None and prev != side and tid not in counted:
                going_down = side == 1
                is_entry = going_down if a.in_direction == "down" else not going_down
                if is_entry:
                    entries += 1
                    events.append((frame_idx, tid, "IN"))
                else:
                    exits += 1
                    events.append((frame_idx, tid, "OUT"))
                counted.add(tid)
            last_side[tid] = side
        frame_idx += 1
```

**한 문장으로 답해 보기:** `prev is not None` 조건이 없으면 처음 나타난 차에게 무슨 일이 생길까요?

### A-7. 기록 (블록 6)

노션은 `events.csv` 하나였고, 우리는 세 개를 저장합니다.

```python
    # 블록 6: 기록
    sec, cpu = time.time() - t0, time.process_time() - c0
    fps = frame_idx / sec
    print(f"frames={frame_idx} calls={calls} fps={fps:.1f} cpu={cpu:.1f} IN={entries} OUT={exits}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tables = {
        "events.csv": [("frame", "id", "event")] + events,
        "frames.csv": [("frame", "vehicles")] + counts,
        "summary.csv": [("frames", "calls", "fps", "cpu_sec", "in", "out"),
                        (frame_idx, calls, round(fps, 2), round(cpu, 1), entries, exits)],
    }
    for name, rows in tables.items():
        with open(out / name, "w", newline="") as f:
            csv.writer(f).writerows(rows)
```

**한 문장으로 답해 보기:** `frames.csv`는 어떤 표를 채우는 데 필요한가요?

### A-8. 실행 옵션

`--roi_top`이 새로 생겼고, `--out`은 파일이 아니라 **폴더**입니다.

```python
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--line_y", type=int, required=True, help="기준선의 y좌표 (원본 픽셀)")
    p.add_argument("--in_direction", choices=["down", "up"], default="down", help="입차 방향")
    p.add_argument("--skip", type=int, default=1, help="N프레임마다 1회 검출")
    p.add_argument("--roi_top", type=int, default=0, help="위쪽에서 잘라낼 픽셀 수")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--out", default="results/week09/test", help="결과 폴더")
    main(p.parse_args())
```

## B. 코드 검사

터미널에서 `vehicle-ai` 폴더로 가서 실행합니다. 몇 분 걸립니다.

```bash
cd ~/vehicle-ai
source .venv/bin/activate
python experiments/check_my_code.py
```

모두 "통과"가 나와야 합니다. "실패"가 나오면 어느 블록을 볼지 아래에 함께 나옵니다. 4번 검사는 영상을 거꾸로 재생해서, 들어오던 차 3대가 출차 3대로 세어지는지 봅니다. 코드 확인용이므로 **논문의 출차 실험으로 쓰면 안 됩니다.**

## C. experiments/eval.py

### C-1. CSV 읽기

정답 파일과 결과 파일을 같은 함수로 읽습니다.

```python
"""정답과 비교: 차량 수 정확도(%)와 입출차 집계 오차(건)."""
import csv, sys


def read(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
```

### C-2. 차량 수 정확도

`same`은 시스템과 정답의 차량 수가 같은 프레임 수입니다.

```python
def frame_accuracy(gt_path, frames_path):
    """정답 프레임 중 차량 수가 일치한 비율(%)"""
    pred = {r["frame"]: int(r["vehicles"]) for r in read(frames_path)}
    gt = [r for r in read(gt_path) if r["vehicles"] != ""]
    same = sum(pred[r["frame"]] == int(r["vehicles"]) for r in gt)
    return same / len(gt) * 100
```

**한 문장으로 답해 보기:** 이 값을 왜 검출률(recall)이라고 부르면 안 되나요?

### C-3. 입출차 집계 오차

입차 오차와 출차 오차를 따로 구해 더합니다.

```python
def event_error(gt_path, events_path):
    """(정답 입차, 집계 입차, 정답 출차, 집계 출차, 오차 건수)"""
    gt, ev = read(gt_path), [r["event"] for r in read(events_path)]
    gin, gout = sum(int(r["in"]) for r in gt), sum(int(r["out"]) for r in gt)
    pin, pout = ev.count("IN"), ev.count("OUT")
    return gin, pin, gout, pout, abs(gin - pin) + abs(gout - pout)
```

**한 문장으로 답해 보기:** 이 값이 0이어도 시스템이 틀렸을 수 있는 경우는 언제일까요? (힌트: 하나를 놓치고 하나를 두 번 세면?)

### C-4. 실행

폴더 이름을 하나 받아 두 값을 출력합니다.

```python
if __name__ == "__main__":
    folder = sys.argv[1]
    print("차량 수 정확도(%):", round(frame_accuracy("datasets/gt_frames.csv", f"{folder}/frames.csv"), 1))
    print("정답입차, 집계입차, 정답출차, 집계출차, 오차:", event_error("datasets/gt_events.csv", f"{folder}/events.csv"))
```

## D. 정답 세기

**차량 수:** `datasets/gt_images`의 사진 5장에 30프레임마다 뽑은 장면 39개가 있습니다. 왼쪽 위 숫자가 프레임 번호입니다. `datasets/gt_frames.csv`의 같은 번호 옆에 차량 수를 적습니다.

세는 규칙을 먼저 정하고 끝까지 똑같이 지킵니다. 추천하는 규칙은 이렇습니다.

- 차체가 조금이라도 보이면 1대로 센다.
- 다른 차의 옆면에 **비친 모습**은 세지 않는다. (300번 장면에 있습니다)

**입출차 건수:** `datasets/test.mp4`를 보면서 화면 높이의 약 65%(y = 700)를 넘는 차를 셉니다. `datasets/gt_events.csv`에 입차와 출차를 적습니다. 없으면 빈칸이 아니라 `0`을 적습니다.

## E. 실험 돌리기

맥북에 전원을 연결하고 다른 프로그램을 닫은 뒤 실행합니다. 조건 6개를 3번씩 따로 돌리고 가운데 값을 씁니다.

```bash
python experiments/run_experiments.py
```

결과는 `results/week09/table3.csv`와 `table4.csv`에 저장됩니다.

실험을 먼저 돌리고 정답을 나중에 적었다면, 다시 돌리지 않고 정답 비교만 할 수 있습니다.

```bash
python experiments/run_experiments.py --only_eval
```

### 참고값

테스트 서버(CPU 코어 2개)에서 전체 1,144프레임을 조건마다 두 번 돌린 값입니다. 맥북에서는 FPS와 CPU 시간이 다르게 나오고, **논문에는 맥북에서 잰 값을 써야 합니다.** 검출 호출 수는 똑같이 나와야 합니다.

| 조건 | 검출 호출 수 | 처리 FPS | 기준 대비 CPU(%) | 집계 입차 | 집계 출차 |
|---|---:|---:|---:|---:|---:|
| 기준 | 1144 | 12.9~13.0 | 100 | 3 | 0 |
| skip 2 | 572 | 20.5~21.8 | 59~63 | 3 | 0 |
| skip 3 | 382 | 25.7~28.7 | 45~50 | 3 | 0 |
| skip 5 | 229 | 32.3~38.1 | 34~40 | 3 | 0 |
| ROI | 1144 | 14.8~16.4 | 79~88 | 3 | 0 |
| skip 2 + ROI | 572 | 24.2~26.8 | 49~54 | 3 | 0 |

### 결과를 읽을 때 주의할 점

- 같은 조건도 잴 때마다 값이 꽤 달라집니다. 그래서 3번 반복한 가운데 값을 씁니다.
- ROI만 쓴 효과는 프레임 스킵보다 작습니다. 영상을 읽는 시간은 ROI로 줄지 않기 때문입니다.
- 정답이 39장이라 한 장이 약 2.6%p입니다. 조건끼리 몇 %p 차이 나는 것은 한두 장 차이일 수 있습니다.
- 입차가 3대뿐이고 출차는 없습니다. 이 영상만으로 "정확도 100%"라고 쓰기는 어렵습니다.
- 기준선 y = 700은 이 영상을 보고 골랐습니다. 다른 영상에서도 확인해야 합니다.
