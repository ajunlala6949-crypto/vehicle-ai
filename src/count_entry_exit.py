"""가상 기준선을 이용한 차량 입출차 판정.
track_vehicles.py(검출+추적)에 ROI, 프레임 스킵, 판정 단계를 얹은 것.
"""
import argparse, csv, time
from pathlib import Path
import cv2
from ultralytics import YOLO


def which_side(y, line_y):
    """상자 아래쪽 y가 기준선 아래면 +1, 위면 -1"""
    return 1 if y > line_y else -1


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


    while True:
        ok, frame = cap.read()
        if not ok:
            break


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
