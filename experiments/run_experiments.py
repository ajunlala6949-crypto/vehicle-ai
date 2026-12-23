"""Week 9 실험 실행 도구: 조건마다 src/count_entry_exit.py를 따로 실행하고 표로 모은다.

사용 (vehicle-ai 폴더에서):
  python experiments/run_experiments.py              # 조건마다 3번 반복, 가운데 값 사용
  python experiments/run_experiments.py --repeat 1   # 빠르게 한 번만
  python experiments/run_experiments.py --only_eval  # 다시 돌리지 않고 정답 비교만 (정답을 적은 뒤)
결과:
  results/week09/table3.csv   [표 3] 경량화 비교
  results/week09/table4.csv   [표 4] 입출차 집계
정답 파일(datasets/gt_frames.csv, gt_events.csv)이 비어 있으면 정확도 칸은 비워 둔다.
"""
import argparse
import csv
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

CONDITIONS = [            # (이름, 폴더, skip, ROI 사용)
    ("기준", "base", 1, False),
    ("skip 2", "skip2", 2, False),
    ("skip 3", "skip3", 3, False),
    ("skip 5", "skip5", 5, False),
    ("ROI", "roi", 1, True),
    ("skip 2 + ROI", "skip2_roi", 2, True),
]


def read(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:   # 엑셀에서 한글이 깨지지 않게
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def has_answers(path, column):
    return path.is_file() and any(r.get(column) not in (None, "") for r in read(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="datasets/test.mp4")
    ap.add_argument("--line_y", type=int, default=700)
    ap.add_argument("--roi_top", type=int, default=360)
    ap.add_argument("--in_direction", default="down")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--only_eval", action="store_true", help="저장된 결과로 정답 비교만 다시 한다")
    a = ap.parse_args()

    gt_frames, gt_events = ROOT / "datasets/gt_frames.csv", ROOT / "datasets/gt_events.csv"
    ok_frames, ok_events = has_answers(gt_frames, "vehicles"), has_answers(gt_events, "in")
    if ok_frames or ok_events:
        from eval import frame_accuracy, event_error

    out_root = ROOT / "results/week09"
    old = {r["조건"]: r for r in read(out_root / "table3.csv")} if a.only_eval else {}
    table3, table4, base_cpu = [], [], None
    for name, folder, skip, use_roi in CONDITIONS:
        runs = [] if not a.only_eval else [read(out_root / folder / "summary.csv")[0]]
        for k in range(0 if a.only_eval else a.repeat):
            print(f"[{name}] {k + 1}/{a.repeat}", flush=True)
            subprocess.run([sys.executable, "src/count_entry_exit.py", "--video", a.video,
                            "--line_y", str(a.line_y), "--in_direction", a.in_direction,
                            "--skip", str(skip), "--roi_top", str(a.roi_top if use_roi else 0),
                            "--out", str(out_root / folder)], cwd=ROOT, check=True)
            runs.append(read(out_root / folder / "summary.csv")[0])
        if a.only_eval:       # 반복 측정한 속도 값은 그대로 둔다
            fps, cpu = float(old[name]["처리 FPS"]), float(old[name]["총 CPU 시간(코어·초)"])
        else:
            fps = statistics.median(float(r["fps"]) for r in runs)
            cpu = statistics.median(float(r["cpu_sec"]) for r in runs)
        base_cpu = base_cpu or cpu
        last = runs[-1]
        acc = round(frame_accuracy(gt_frames, out_root / folder / "frames.csv"), 1) if ok_frames else ""
        table3.append({"조건": name, "검출 호출 수": last["calls"], "처리 FPS": round(fps, 1),
                       "총 CPU 시간(코어·초)": round(cpu, 1), "기준 대비 CPU(%)": round(cpu / base_cpu * 100, 1),
                       "차량 수 정확도(%)": acc})
        row = {"조건": name, "정답 입차": "", "집계 입차": last["in"], "정답 출차": "", "집계 출차": last["out"], "오차 건수": ""}
        if ok_events:
            gin, pin, gout, pout, err = event_error(gt_events, out_root / folder / "events.csv")
            row.update({"정답 입차": gin, "집계 입차": pin, "정답 출차": gout, "집계 출차": pout, "오차 건수": err})
        table4.append(row)

    save(out_root / "table3.csv", table3)
    save(out_root / "table4.csv", table4)
    for title, t in (("[표 3]", table3), ("[표 4]", table4)):
        print("\n" + title)
        print(" | ".join(t[0]))
        for r in t:
            print(" | ".join(str(v) if v != "" else "-" for v in r.values()))
    if not ok_frames or not ok_events:
        print("\n정답 파일이 비어 있어서 정확도 칸을 비웠습니다.")


if __name__ == "__main__":
    main()
