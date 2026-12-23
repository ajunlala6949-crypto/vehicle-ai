import json
import cv2
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent          # vehicle-access-system/ (어디서 실행해도 동일)
IN_DIR = ROOT / "results/week03_frames"                # week03_extract_frames.py가 저장한 프레임
OUT_DIR = ROOT / "results/week03_yolo"                 # 박스를 그린 이미지 저장 폴더
OUT_DIR.mkdir(parents=True, exist_ok=True)

CONF = 0.25                                            # 기본 문턱값 (이 이상만 "보이는" 박스)
model = YOLO(str(ROOT / "yolo11n.pt"))

records = []
for path in sorted(IN_DIR.glob("frame_*.jpg")):
    # conf를 낮게(0.05) 돌려서 문턱값 바로 아래로 떨어진 박스의 점수도 기록
    r = model(str(path), conf=0.05, verbose=False)[0]
    boxes = [
        {"cls": r.names[int(c)], "conf": round(float(s), 3), "xyxy": [round(v, 1) for v in b.tolist()]}
        for b, c, s in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf)
    ]
    records.append({"frame": path.name, "boxes": boxes})

    img = cv2.imread(str(path))                        # conf ≥ 0.25 박스만 그려서 저장
    for b in boxes:
        if b["conf"] >= CONF:
            x1, y1, x2, y2 = map(int, b["xyxy"])
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, f'{b["cls"]} {b["conf"]:.2f}', (x1, max(y1 - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(img, path.stem, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.imwrite(str(OUT_DIR / path.name), img)

(ROOT / "results/week03_yolo_detections.json").write_text(json.dumps(records, indent=1))
print(f"{len(records)}장 감지 완료 → {OUT_DIR}")
