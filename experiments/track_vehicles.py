"""
차량 탐지 + ByteTrack 추적 모듈 (Week 5)
입력: 영상 파일 경로 (또는 0 = 웹캠)
출력: Track ID가 그려진 영상 파일 + 프레임별 추적 결과 리스트
사용: python src/track_vehicles.py datasets/parking_lot.mp4 results/week05_tracked.mp4
"""
import sys
import cv2
from ultralytics import YOLO
from pathlib import Path

VEHICLE_CLASSES = [2, 5, 7]        # COCO: 2=car, 5=bus, 7=truck (W4와 동일)
CONF = 0.25                        # W4 운영자 관점 결론: 놓침이 비싸므로 낮게

def track_video(src_path, out_path, model_name="yolo11n.pt", show=False):
    model = YOLO(model_name)
    cap = cv2.VideoCapture(src_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    per_frame = []                 # 프레임마다 [(id, x1, y1, x2, y2, conf, cls), ...]
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # 1) 탐지 + 추적을 한 번에. persist=True 가 "기억"을 켠다
        results = model.track(frame, classes=VEHICLE_CLASSES, conf=CONF,
                              tracker="bytetrack.yaml", persist=True, verbose=False)
        boxes = results[0].boxes
        rows = []
        if boxes is not None and boxes.id is not None:
            ids = boxes.id.int().tolist()
            xyxy = boxes.xyxy.int().tolist()
            confs = boxes.conf.tolist()
            clss = boxes.cls.int().tolist()
            for tid, (x1, y1, x2, y2), c, k in zip(ids, xyxy, confs, clss):
                rows.append((tid, x1, y1, x2, y2, c, k))
                # 2) 상자와 ID 그리기. ID는 색으로도 구분 (같은 ID = 같은 색)
                color = ((tid * 37) % 255, (tid * 91) % 255, (tid * 53) % 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"ID {tid} {c:.2f}", (x1, max(y1 - 6, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        per_frame.append(rows)
        cv2.putText(frame, f"frame {frame_idx}  vehicles {len(rows)}", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        writer.write(frame)
        if show:
            cv2.imshow("track", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        frame_idx += 1

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    return per_frame

if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "datasets" / "test.mp4"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "results" / "week05_tracked.mp4"

    if not src.is_file():
        sys.exit(f"입력 영상이 없어. 다운로드한 test.mp4를 여기에 넣어줘:\n{src.resolve()}")

    cap = cv2.VideoCapture(str(src))
    ok, _ = cap.read()
    cap.release()
    if not ok:
        sys.exit(
            f"파일은 있지만 첫 프레임을 읽을 수 없어:\n{src.resolve()}\n"
            f"파일 크기: {src.stat().st_size:,}바이트\n"
            "이 파일을 QuickTime에서 열어 실제 영상이 재생되는지 확인해줘."
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    frames = track_video(str(src), str(out), show=True)

    if not frames or not out.is_file() or out.stat().st_size == 0:
        sys.exit(f"결과 영상 저장 실패: {out.resolve()}")

    print(f"처리 프레임: {len(frames)}, 저장 위치: {out.resolve()}")