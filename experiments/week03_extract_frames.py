import cv2
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # vehicle-access-system/ (어디서 실행해도 동일)

INTERVAL_SEC = 1                                       # 몇 초마다 한 장씩 저장할지
OUT_DIR = ROOT / "results/week03_frames"               # 이미지 저장 폴더
OUT_DIR.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(str(ROOT / "datasets/parking_lot.mp4"))
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))      # 전체 프레임 수
fps = cap.get(cv2.CAP_PROP_FPS)
print("전체 프레임:", total, "/ FPS:", fps)

step = max(1, round(fps * INTERVAL_SEC))               # 저장 간격(프레임 단위)
idx, saved = 0, 0
while True:
    ret, frame = cap.read()                            # 처음부터 순서대로 한 프레임씩 읽기
    if not ret:                                        # 영상 끝
        break
    if idx % step == 0:
        cv2.imwrite(str(OUT_DIR / f"frame_{idx:05d}.jpg"), frame)
        saved += 1
    idx += 1
cap.release()
print(f"{idx}개 프레임 중 {saved}장 저장 → {OUT_DIR}")