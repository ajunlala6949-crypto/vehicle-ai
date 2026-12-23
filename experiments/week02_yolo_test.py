from ultralytics import YOLO

model = YOLO("yolo11n.pt")
results = model("datasets/parking.jpg", conf=0.9)
print(results[0].boxes)
results[0].save("results/week02_yolo_conf09.jpg")
