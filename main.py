import cv2
import numpy as np
from ultralytics import solutions
from ultralytics import YOLO
import matplotlib.pyplot as plt
from supabase import create_client
from dotenv import load_dotenv
import os
from shapely.geometry import Point, Polygon

load_dotenv()
url = os.getenv("SUPABASE_URL")
key = os.getenv("SUPABASE_KEY")
supabase = create_client(url, key)

frame_skip = 5
frame_count = 0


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


frame = cv2.imread("reference_frame.jpg")
entrance_zone_points = []
checkout_zone_points = []
done = False

def entrance_callback(event, x, y, flags, param):
    global done
    if event == cv2.EVENT_LBUTTONDOWN:
        entrance_zone_points.append((x, y))
        cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
        if len(entrance_zone_points) > 1:
            cv2.line(frame, entrance_zone_points[-2], entrance_zone_points[-1], (0, 255, 0), 2)
        cv2.imshow("frame", frame)
    elif event == cv2.EVENT_RBUTTONDOWN:
        if len(entrance_zone_points) > 2:
            cv2.line(frame, entrance_zone_points[-1], entrance_zone_points[0], (0, 255, 0), 2)
            cv2.imshow("frame", frame)
        done = True

def checkout_callback(event, x, y, flags, param):
    global done
    if event == cv2.EVENT_LBUTTONDOWN:
        checkout_zone_points.append((x, y))
        cv2.circle(frame, (x, y), 5, (255, 0, 0), -1)  # different color
        if len(checkout_zone_points) > 1:
            cv2.line(frame, checkout_zone_points[-2], checkout_zone_points[-1], (255, 0, 0), 2)
        cv2.imshow("frame", frame)
    elif event == cv2.EVENT_RBUTTONDOWN:
        if len(checkout_zone_points) > 2:
            cv2.line(frame, checkout_zone_points[-1], checkout_zone_points[0], (255, 0, 0), 2)
            cv2.imshow("frame", frame)
        done = True

#draw entrance zone first
print("Click to define ENTRANCE zone, right-click when done")
cv2.imshow("frame", frame)
cv2.setMouseCallback("frame", entrance_callback)
while not done:
    cv2.waitKey(1)

#reset and draw checkout zone
done = False
print("Click to define CHECKOUT zone, right-click when done")
cv2.setMouseCallback("frame", checkout_callback)
while not done:
    cv2.waitKey(1)

cv2.destroyAllWindows()

entrance_zone_floor = [transform(p[0], p[1]) for p in entrance_zone_points]
checkout_zone_floor = [transform(p[0], p[1]) for p in checkout_zone_points]

entrance_polygon = Polygon(entrance_zone_floor)
checkout_polygon = Polygon(checkout_zone_floor)


model = YOLO("yolo26n.pt")
from datetime import datetime
detections = [] 

while cap.isOpened():
    success, im0 = cap.read()

    if not success:
        print("Video frame is empty or processing is complete.")
        break
    
    frame_count += 1
    if frame_count % frame_skip != 0:
        continue

    results = model.track(im0, classes=[0], persist=True, tracker="custom_bytetrack.yaml")
    for box in results[0].boxes:
        x1, y1, x2, y2 = box.xyxy[0]
        x_foot = (x1 + x2)/2
        y_foot = y2
        x_floor, y_floor = transform(x_foot, y_foot)
        track_id = int(box.id.item()) if box.id is not None else None
        detections.append((datetime.now(), x_floor, y_floor, track_id))

#aggregate heatmap by hour

hours = set(d[0].second for d in detections) #seconds for now
heatmaps = {}

for hour in hours:
    grid = np.zeros((12, 10))
    for d in detections:
        if d[0].second == hour: #seconds for now
            col = min(int(d[1]), 9)
            row = min(int(d[2]), 11)
            grid[row, col] += 1
    heatmaps[hour] = grid

print(heatmaps)


#heatmap
x = [d[1] for d in detections]
y = [d[2] for d in detections]

plt.hist2d(x, y, bins=[10, 12], range=[[0, 10], [0, 12]])
plt.xlabel("x (meters)")
plt.ylabel("y (meters)")
plt.colorbar(label="Count")

plt.show()

#conversion rate

MIN_CHECKOUT_FRAMES = 20

hourly_entrance = {}
hourly_checkout = {}

for d in detections:
    hour = d[0].minute
    track_id = d[3]
    if track_id is None:
        continue
    
    point = Point(d[1], d[2])
    
    hourly_entrance.setdefault(hour, set())
    hourly_checkout.setdefault(hour, {})
    
    if point.within(entrance_polygon):
        hourly_entrance[hour].add(track_id)
    
    if point.within(checkout_polygon):
        hourly_checkout[hour][track_id] = hourly_checkout[hour].get(track_id, 0) + 1

# Plot
hours_sorted = sorted(hourly_entrance.keys())
visitor_counts = [len(hourly_entrance.get(h, set())) for h in hours_sorted]

conversion_rates = []
for h in hours_sorted:
    entrance_count = len(hourly_entrance.get(h, set()))
    checkout_count = sum(1 for tid, frames in hourly_checkout.get(h, {}).items() if frames >= MIN_CHECKOUT_FRAMES)
    rate = (checkout_count / entrance_count * 100) if entrance_count > 0 else 0
    conversion_rates.append(rate)

#busy hour
plt.figure(figsize=(10, 4))
plt.bar(hours_sorted, visitor_counts)
plt.xlabel("Hour")
plt.ylabel("Unique Visitors")
plt.title("Busy Hours")
plt.show()

#conversion rate
plt.figure(figsize=(10, 4))
plt.bar(hours_sorted, conversion_rates)
plt.xlabel("Hour")
plt.ylabel("Conversion Rate (%)")
plt.title("Hourly Conversion Rate")
plt.show()

cap.release()
cv2.destroyAllWindows() 