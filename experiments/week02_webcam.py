# 웹캠 영상으로 실시간 객체 탐지하기 (YOLO11)
from ultralytics import YOLO

# 사전 학습된 YOLO11 nano 모델 불러오기 (가장 작고 빠른 버전, 파일이 없으면 자동 다운로드)
model = YOLO("yolo11n.pt")

# source=0: 기본 웹캠을 입력으로 사용
# show=True: 탐지 결과(박스, 라벨)를 화면 창에 바로 표시
# stream=True: 프레임 결과를 한꺼번에 쌓지 않고 하나씩 넘겨주는 제너레이터로 받음 (메모리 절약)
for result in model(0, show=True, stream=True):
    # 프레임마다 추가로 할 작업이 없으므로 그냥 넘어감
    # (예: result.boxes 로 탐지된 객체 정보를 꺼내 쓸 수 있음)
    pass