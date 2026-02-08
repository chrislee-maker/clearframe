import cv2
import numpy as np
from ultralytics import solutions
from ultralytics import YOLO
import matplotlib.pyplot as plt

#frame_skip = 10
#frame_count = 0

sample = "/Users/christopherlee/yolotest/sample.mp4"

cap = cv2.VideoCapture(sample)
assert cap.isOpened(), "Error reading video file"

ret, frame = cap.read()
cv2.imwrite("reference_frame.jpg", frame)
frame = cv2.imread("reference_frame.jpg")

coords = []
def callback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        coords.append((x, y))

cv2.imshow("frame", frame)
cv2.setMouseCallback("frame", callback)

while len(coords) < 4:
    cv2.waitKey(1)

cv2.destroyAllWindows()

print(coords)

dst = [(0,0), (10,0), (10,12), (0,12)]

src = np.array(coords, dtype=np.float32)
dst = np.array(dst, dtype=np.float32)

H = cv2.getPerspectiveTransform(src, dst)

def transform(x,y):
    point_camera = np.array([x, y, 1])  
    point_floor = H @ point_camera
    x_floor, y_floor = point_floor[:2] / point_floor[2]
    return x_floor, y_floor

model = YOLO("yolo26n.pt")
from datetime import datetime
detections = [] 

while cap.isOpened():
    success, im0 = cap.read()

    if not success:
        print("Video frame is empty or processing is complete.")
        break
    
    results = model.track(im0, classes=[0], persist=True)
    for box in results[0].boxes:
        x1, y1, x2, y2 = box.xyxy[0]
        x_foot = (x1 + x2)/2
        y_foot = y2
        x_floor, y_floor = transform(x_foot, y_foot)
        track_id = int(box.id.item()) if box.id is not None else None
        detections.append((datetime.now(), x_floor, y_floor, track_id))

#heatmap
x = [d[1] for d in detections]
y = [d[2] for d in detections]

plt.hist2d(x, y, bins=[10, 12], range=[[0, 10], [0, 12]])
plt.xlabel("x (meters)")
plt.ylabel("y (meters)")
plt.colorbar(label="Count")

plt.show()

#people counting
unique_ids = set(d[3] for d in detections if d[3] is not None)
print(len(unique_ids))

counter = {}
for d in detections: 
    hour = d[0].second # temporary for testing, treating second as hour
    counter.setdefault(hour, set())
    counter[hour].add(d[3])

hours = list(counter.keys())
counts = [len(ids) for ids in counter.values()]

plt.bar(hours, counts)
plt.show()


cap.release()
cv2.destroyAllWindows() 