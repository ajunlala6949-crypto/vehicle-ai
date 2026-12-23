"""정답과 비교: 차량 수 정확도(%)와 입출차 집계 오차(건)."""
import csv, sys


def read(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def frame_accuracy(gt_path, frames_path):
    """정답 프레임 중 차량 수가 일치한 비율(%)"""
    pred = {r["frame"]: int(r["vehicles"]) for r in read(frames_path)}
    gt = [r for r in read(gt_path) if r["vehicles"] != ""]
    same = sum(pred[r["frame"]] == int(r["vehicles"]) for r in gt)
    return same / len(gt) * 100


def event_error(gt_path, events_path):
    """(정답 입차, 집계 입차, 정답 출차, 집계 출차, 오차 건수)"""
    gt, ev = read(gt_path), [r["event"] for r in read(events_path)]
    gin, gout = sum(int(r["in"]) for r in gt), sum(int(r["out"]) for r in gt)
    pin, pout = ev.count("IN"), ev.count("OUT")
    return gin, pin, gout, pout, abs(gin - pin) + abs(gout - pout)


if __name__ == "__main__":
    folder = sys.argv[1]
    print("차량 수 정확도(%):", round(frame_accuracy("datasets/gt_frames.csv", f"{folder}/frames.csv"), 1))
    print("정답입차, 집계입차, 정답출차, 집계출차, 오차:", event_error("datasets/gt_events.csv", f"{folder}/events.csv"))
