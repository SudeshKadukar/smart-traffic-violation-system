import cv2
import os
import numpy as np
from ultralytics import YOLO

model = YOLO("models/yolov8n.pt")

os.makedirs("violations", exist_ok=True)

cap = cv2.VideoCapture(0)

frame_id = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.5)

    persons = []
    bikes = []

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            if cls == 0:      # person
                persons.append((x1, y1, x2, y2))
            elif cls == 3:    # motorcycle
                bikes.append((x1, y1, x2, y2))

    for (px1, py1, px2, py2) in persons:
        person_box = frame[py1:py2, px1:px2]

        if person_box.size == 0:
            continue

        # Head region (top 25%)
        head = person_box[0:int((py2-py1)*0.25), :]

        gray = cv2.cvtColor(head, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5,5), 0)
        edges = cv2.Canny(blur, 50, 150)

        edge_density = np.sum(edges) / edges.size

        helmet = edge_density < 20  # simple heuristic

        associated_bike = False
        for (bx1, by1, bx2, by2) in bikes:
            if abs(px1 - bx1) < 150:
                associated_bike = True

        if associated_bike:
            if helmet:
                cv2.rectangle(frame, (px1, py1), (px2, py2), (0,255,0), 2)
                cv2.putText(frame, "HELMET", (px1, py1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
            else:
                cv2.rectangle(frame, (px1, py1), (px2, py2), (0,0,255), 2)
                cv2.putText(frame, "NO HELMET", (px1, py1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

                if frame_id % 10 == 0:
                    cv2.imwrite(f"violations/violation_{frame_id}.jpg", frame)

    frame_id += 1
    cv2.imshow("Helmet Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
