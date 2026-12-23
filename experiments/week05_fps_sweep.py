"""
처리 프레임 수(fps) 실험 (Week 5)
질문: 소형 장치에서 몇 fps만 처리해도 추적 + 차종 식별이 버티는가?

방법
- 원본 30fps 영상을 stride 간격으로 건너뛰며 처리 (stride 1=30fps, 2=15fps, ... 15=2fps)
- 기준(baseline) = stride 1 결과
- 모든 stride가 공통으로 보는 "검사 프레임"(30프레임마다 = 1초마다)에서 baseline과 상자를 IoU로 매칭

지표
- ms/frame        : 처리 1프레임당 추론+추적 시간 (CPU 기준, 상대 비교용)
- recall_vs_base  : baseline이 찾은 차량 중 이 설정도 찾은 비율 (검사 프레임 기준)
- frag            : baseline 트랙 1개가 몇 개의 ID로 쪼개졌나 평균 (1.0 = 완벽, 클수록 ID 끊김)
- tracks          : 생성된 고유 ID 수 (baseline보다 많으면 끊김/재생성)
- cls_agree       : 매칭된 상자의 차종이 baseline과 같은 비율
- cls_stable      : 트랙 하나 안에서 차종이 바뀌지 않은 트랙 비율
- conf_mean       : 검출 conf 평균
- hiconf_tracks   : 트랙 평균 conf >= HI_CONF 인 트랙 비율 (차종을 "자신 있게" 말할 수 있는 트랙)

사용: python experiments/week05_fps_sweep.py [영상] [--device cpu|mps]
"""
import os
# 스레드 제한은 torch/numpy import "전에" 걸어야 먹힌다 (발열 억제 + 소형 장치 흉내)
_T = os.environ.get("SWEEP_THREADS", "2")
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = _T
import sys
import json
import time
import argparse
from collections import defaultdict, Counter
from pathlib import Path

import cv2
from ultralytics import YOLO

VEHICLE_CLASSES = [2, 5, 7]
CLASS_NAMES = {2: "car", 5: "bus", 7: "truck"}
CONF = 0.25                 # 추적용 검출 문턱 (W4 결론 유지)
HI_CONF = 0.5               # 차종 식별에 "높은 conf"로 볼 기준
STRIDES = [1, 2, 3, 5, 6, 10, 15]   # 모두 30의 약수 → 1초마다 공통 검사 프레임
CHECK_EVERY = 30
IOU_MATCH = 0.5


def run(src, stride, device, model_name):
    model = YOLO(model_name)
    cap = cv2.VideoCapture(src)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    out = {}                # frame_idx -> [(id, x1,y1,x2,y2, conf, cls)]
    times = []
    idx = 0
    while True:
        if idx % stride != 0:          # 건너뛸 프레임은 grab만 (해독 비용 절약)
            if not cap.grab():
                break
            idx += 1
            continue
        ok, frame = cap.read()
        if not ok:
            break
        if True:
            t0 = time.perf_counter()
            r = model.track(frame, classes=VEHICLE_CLASSES, conf=CONF, device=device,
                            tracker="bytetrack.yaml", persist=True, verbose=False)
            times.append(time.perf_counter() - t0)
            b = r[0].boxes
            rows = []
            if b is not None and b.id is not None:
                for tid, xy, c, k in zip(b.id.int().tolist(), b.xyxy.tolist(),
                                         b.conf.tolist(), b.cls.int().tolist()):
                    rows.append((tid, *xy, c, k))
            out[idx] = rows
        idx += 1
    cap.release()
    warm = times[5:] or times          # 앞 몇 프레임은 워밍업이라 제외
    return out, sum(warm) / len(warm), src_fps


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0


def match(base_rows, rows):
    """탐욕적 IoU 매칭 → [(base_row, row)]"""
    pairs = sorted(((iou(br[1:5], r[1:5]), i, j) for i, br in enumerate(base_rows)
                    for j, r in enumerate(rows)), reverse=True)
    used_i, used_j, out = set(), set(), []
    for s, i, j in pairs:
        if s < IOU_MATCH:
            break
        if i in used_i or j in used_j:
            continue
        used_i.add(i); used_j.add(j)
        out.append((base_rows[i], rows[j]))
    return out


def track_stats(out):
    per_track = defaultdict(list)
    for rows in out.values():
        for r in rows:
            per_track[r[0]].append(r)
    n = len(per_track)
    stable = sum(1 for v in per_track.values() if len({r[6] for r in v}) == 1)
    hi = sum(1 for v in per_track.values() if sum(r[5] for r in v) / len(v) >= HI_CONF)
    confs = [r[5] for rows in out.values() for r in rows]
    return n, stable / max(n, 1), hi / max(n, 1), sum(confs) / max(len(confs), 1)


def compare(base, out):
    check = [f for f in base if f % CHECK_EVERY == 0 and f in out]
    n_base = n_hit = n_cls = 0
    id_map = defaultdict(set)          # base id -> {test ids}
    for f in check:
        m = match(base[f], out[f])
        n_base += len(base[f]); n_hit += len(m)
        for br, r in m:
            n_cls += br[6] == r[6]
            id_map[br[0]].add(r[0])
    frag = sum(len(v) for v in id_map.values()) / max(len(id_map), 1)
    return n_hit / max(n_base, 1), n_cls / max(n_hit, 1), frag


def main():
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="?", default=str(root / "datasets" / "test.mp4"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--model", default=str(root / "yolo11n.pt"))
    a = ap.parse_args()

    import torch
    torch.set_num_threads(int(_T))
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(int(_T))

    res_dir = root / "results" / "week05_fps"
    res_dir.mkdir(parents=True, exist_ok=True)

    runs = {}
    for s in STRIDES:
        out, ms, src_fps = run(a.src, s, a.device, a.model)
        runs[s] = (out, ms)
        print(f"stride {s:>2} 완료 ({ms*1000:.1f} ms/frame)", flush=True)

    base = runs[1][0]
    table = []
    for s in STRIDES:
        out, ms = runs[s]
        recall, cls_agree, frag = compare(base, out)
        n, stable, hi, cmean = track_stats(out)
        table.append(dict(stride=s, fps=round(src_fps / s, 1), ms_per_frame=round(ms * 1000, 1),
                          max_fps_capacity=round(1 / ms, 1), frames=len(out),
                          recall_vs_base=round(recall, 3), frag=round(frag, 2), tracks=n,
                          cls_agree=round(cls_agree, 3), cls_stable=round(stable, 3),
                          conf_mean=round(cmean, 3), hiconf_tracks=round(hi, 3)))

    hdr = ["fps", "frames", "ms_per_frame", "recall_vs_base", "frag", "tracks",
           "cls_agree", "cls_stable", "conf_mean", "hiconf_tracks"]
    print("\n" + " | ".join(f"{h:>13}" for h in hdr))
    for row in table:
        print(" | ".join(f"{row[h]:>13}" for h in hdr))

    (res_dir / f"sweep_{a.device}.json").write_text(json.dumps(table, indent=2, ensure_ascii=False))
    print(f"\n저장: {res_dir / f'sweep_{a.device}.json'}")


if __name__ == "__main__":
    main()
