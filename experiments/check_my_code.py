"""src/count_entry_exit.py가 맞게 동작하는지 검사한다.

사용 (vehicle-ai 폴더에서):  python experiments/check_my_code.py
datasets/test.mp4에 맞춘 검사라서 다른 영상에는 쓰지 않는다.
"""
import csv
import subprocess
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/week09/check"
VIDEO = ROOT / "datasets/test.mp4"
failed = 0


def check(ok, what, hint):
    global failed
    print(("  통과  " if ok else "  실패  ") + what)
    if not ok:
        failed += 1
        print("        → " + hint)


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def run(video, line_y, skip, roi_top, folder, direction="down"):
    r = subprocess.run([sys.executable, "src/count_entry_exit.py", "--video", str(video), "--line_y", str(line_y),
                        "--skip", str(skip), "--roi_top", str(roi_top), "--in_direction", direction,
                        "--out", str(OUT / folder)], cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        print("  실패  실행 중 오류가 났습니다. 마지막 줄을 먼저 읽어 보세요.\n")
        sys.exit(r.stderr[-1500:])
    s = rows(OUT / folder / "summary.csv")[0]
    return int(s["calls"]), int(s["in"]), int(s["out"])


def make_reversed(path):
    """영상을 절반 크기로 줄이고 거꾸로 저장한다. 들어오던 차가 나가는 차가 된다."""
    cap, frames = cv2.VideoCapture(str(VIDEO)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.imencode(".jpg", cv2.resize(f, (960, 540)))[1])
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (960, 540))
    for b in reversed(frames):
        w.write(cv2.imdecode(b, cv2.IMREAD_COLOR))
    w.release()


OUT.mkdir(parents=True, exist_ok=True)

print("1. 기준선 함수")
sys.path.insert(0, str(ROOT / "src"))
from count_entry_exit import which_side
check(which_side(800, 700) == 1 and which_side(600, 700) == -1, "아래는 +1, 위는 -1", "which_side의 부등호 방향을 보세요.")

print("2. 프레임 스킵 (skip 5)")
calls, i, o = run(VIDEO, 700, 5, 0, "skip5")
check(calls == 229, f"검출 호출 수 229번 (결과 {calls})", "블록 3의 frame_idx % a.skip 과 calls += 1 위치를 보세요.")
check(len(rows(OUT / "skip5/frames.csv")) == 1144, "frames.csv에 1144줄", "counts.append가 if 바깥에 있는지 보세요.")
check((i, o) == (3, 0), f"입차 3, 출차 0 (결과 {i}, {o})", "블록 5의 들여쓰기와 last_side[tid] = side 위치를 보세요.")

print("3. ROI (skip 2 + ROI)")
calls, i, o = run(VIDEO, 700, 2, 360, "skip2_roi")
check((i, o) == (3, 0), f"입차 3, 출차 0 (결과 {i}, {o})", "블록 4에서 a.roi_top을 다시 더했는지 보세요.")

print("4. 반대 방향 (거꾸로 재생한 영상)")
rev = OUT / "reversed.mp4"
if not rev.is_file():
    make_reversed(rev)
calls, i, o = run(rev, 350, 2, 180, "reversed")
check((i, o) == (0, 3), f"입차 0, 출차 3 (결과 {i}, {o})", "블록 5의 is_entry와 else 부분을 보세요.")
calls, i, o = run(rev, 350, 2, 180, "reversed_up", "up")
check((i, o) == (3, 0), f"--in_direction up이면 입차 3, 출차 0 (결과 {i}, {o})", "is_entry 줄의 not going_down을 보세요.")

print("\n모두 통과했습니다." if not failed else f"\n{failed}개가 실패했습니다.")
sys.exit(1 if failed else 0)
