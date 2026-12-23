"""
Week 6 경량화 실험: 프레임 건너뛰기(#1) + 입력 해상도 축소(#2)
기반: src/track_vehicles.py (Week 5)

무엇을 하나?
  같은 영상을 여러 조건으로 돌려 보고, 조건마다
  처리 속도(FPS), CPU 점유율, 메모리, 차량 인식 결과를 표(CSV)로 저장한다.

사용:
  pip install psutil                      # CPU/메모리 측정용 (처음 한 번)
  python src/lightweight_experiment.py datasets/parking_lot.mp4
  python src/lightweight_experiment.py datasets/parking_lot.mp4 --max-frames 300   # 빠르게 일부만
  python src/lightweight_experiment.py datasets/parking_lot.mp4 --save-video       # 조건별 결과 영상도 저장
결과:
  results/week06_experiment.csv
"""
import sys
import csv
import time
import argparse
from pathlib import Path

import cv2
import psutil
from ultralytics import YOLO

VEHICLE_CLASSES = [2, 5, 7]        # Week 5와 동일: car, bus, truck
CONF = 0.25                        # Week 5와 동일

# 실험 #1: 몇 장마다 한 번 YOLO를 돌릴지 (1 = 매 장 = 기준)
SKIP_LIST = [1, 2, 3, 5]
# 실험 #2: 입력 해상도 (None = 원본). 과제 PDF의 예시 숫자 그대로
RES_LIST = [None, (1460, 840), (560, 480), (320, 260)]


def to_imgsz(w, h):
    """YOLO는 입력을 내부에서 정사각형(기본 640)으로 다시 줄인다.
    그래서 해상도를 실제로 낮추려면 imgsz도 같이 낮춰야 한다. (32의 배수, 최대 640)"""
    side = max(w, h)
    return max(32, min(640, (side // 32) * 32))


def run_condition(src_path, skip=1, res=None, max_frames=None, out_path=None,
                  model_name="yolo11n.pt"):
    """한 가지 조건으로 영상을 처리하고 측정값을 돌려준다."""
    model = YOLO(model_name)       # 조건마다 새로 만들어 추적 기억(ID)을 초기화
    cap = cv2.VideoCapture(src_path)
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tw, th = res if res else (W, H)
    imgsz = to_imgsz(tw, th)
    sx, sy = W / tw, H / th        # 줄인 좌표를 원본 크기로 되돌리는 배율

    writer = None
    if out_path:
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (W, H))

    proc = psutil.Process()
    proc.cpu_percent(None)         # CPU 측정 시작점
    peak_mem = 0
    per_frame = []                 # 프레임마다 [(id, x1, y1, x2, y2, conf, cls), ...]
    last_rows = []                 # 건너뛴 장면에서 다시 그릴 직전 결과
    n_infer = 0
    frame_idx = 0
    t0 = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and frame_idx >= max_frames):
            break

        if frame_idx % skip == 0:
            # ---- 이번 장은 YOLO + ByteTrack 실행 ----
            small = cv2.resize(frame, (tw, th)) if res else frame       # 실험 #2
            results = model.track(small, classes=VEHICLE_CLASSES, conf=CONF, imgsz=imgsz,
                                  tracker="bytetrack.yaml", persist=True, verbose=False)
            n_infer += 1
            boxes = results[0].boxes
            rows = []
            if boxes is not None and boxes.id is not None:
                for tid, (x1, y1, x2, y2), c, k in zip(boxes.id.int().tolist(),
                                                       boxes.xyxy.tolist(),
                                                       boxes.conf.tolist(),
                                                       boxes.cls.int().tolist()):
                    rows.append((tid, int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy), c, k))
            last_rows = rows
        else:
            # ---- 건너뛴 장: 직전 결과를 그대로 사용 (깜빡거림 방지) ----  실험 #1
            rows = last_rows

        per_frame.append(rows)

        if writer:
            for tid, x1, y1, x2, y2, c, k in rows:
                color = ((tid * 37) % 255, (tid * 91) % 255, (tid * 53) % 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"ID {tid} {c:.2f}", (x1, max(y1 - 6, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(frame, f"frame {frame_idx} vehicles {len(rows)} skip {skip} res {tw}x{th}",
                        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            writer.write(frame)

        peak_mem = max(peak_mem, proc.memory_info().rss)
        frame_idx += 1

    elapsed = time.perf_counter() - t0
    cpu = proc.cpu_percent(None)   # 시작점부터 지금까지 평균 CPU %
    cap.release()
    if writer:
        writer.release()

    return {
        "frames": frame_idx,
        "yolo_calls": n_infer,
        "proc_fps": frame_idx / elapsed if elapsed else 0,
        "cpu_percent": cpu,
        "peak_mem_mb": peak_mem / 1024 / 1024,
        "per_frame": per_frame,
        "res": f"{tw}x{th}",
        "imgsz": imgsz,
    }


def compare_to_baseline(per_frame, base):
    """'정확도' 대신 쓰는 기준 대비 일치율.
    정답 데이터가 없으므로, 기준 조건(매 장, 원본)의 차량 수를 정답으로 보고 비교한다."""
    n = min(len(per_frame), len(base))
    if n == 0:
        return 0.0
    same = sum(1 for i in range(n) if len(per_frame[i]) == len(base[i]))
    return same / n * 100


def stats(per_frame):
    counts = [len(r) for r in per_frame]
    ids = {row[0] for rows in per_frame for row in rows}
    changes = sum(1 for a, b in zip(counts, counts[1:]) if a != b)   # 차량 수가 바뀐 횟수(깜빡임 지표)
    avg = sum(counts) / len(counts) if counts else 0
    return avg, len(ids), changes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="입력 영상 경로")
    ap.add_argument("--max-frames", type=int, default=None, help="앞에서부터 이 장수만 처리 (빠른 테스트용)")
    ap.add_argument("--save-video", action="store_true", help="조건별 결과 영상 저장")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    src = Path(args.src)
    if not src.is_file():
        sys.exit(f"입력 영상이 없어: {src.resolve()}")
    out_dir = root / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    conditions = [("기준", 1, None)]
    conditions += [("#1 프레임 건너뛰기", s, None) for s in SKIP_LIST if s != 1]
    conditions += [("#2 해상도 축소", 1, r) for r in RES_LIST if r is not None]

    base = None
    table = []
    for name, skip, res in conditions:
        tag = f"skip{skip}_{res[0]}x{res[1]}" if res else f"skip{skip}_orig"
        print(f"[실행] {name}  skip={skip}  res={res or '원본'} ...", flush=True)
        out_path = str(out_dir / f"week06_{tag}.mp4") if args.save_video else None
        r = run_condition(str(src), skip, res, args.max_frames, out_path)
        if base is None:
            base = r["per_frame"]
        avg, n_ids, changes = stats(r["per_frame"])
        row = {
            "실험": name,
            "건너뛰기(N장마다1번)": skip,
            "입력해상도": r["res"],
            "YOLO_imgsz": r["imgsz"],
            "처리프레임": r["frames"],
            "YOLO호출수": r["yolo_calls"],
            "처리FPS": round(r["proc_fps"], 1),
            "CPU평균(%)": round(r["cpu_percent"], 1),
            "최대메모리(MB)": round(r["peak_mem_mb"], 1),
            "평균차량수": round(avg, 2),
            "고유ID수": n_ids,
            "차량수변동횟수": changes,
            "기준대비일치율(%)": round(compare_to_baseline(r["per_frame"], base), 1),
        }
        table.append(row)
        print("   ", row, flush=True)

    csv_path = out_dir / "week06_experiment.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:   # 엑셀에서 한글 안 깨지게
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows(table)
    print(f"\n완료! 결과 표: {csv_path.resolve()}")


if __name__ == "__main__":
    main()
