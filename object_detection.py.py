import cv2
import numpy as np

# Load class labels
CLASSES = ["background", "aeroplane", "bicycle", "bird", "boat",
           "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
           "dog", "horse", "motorbike", "person", "pottedplant",
           "sheep", "sofa", "train", "tvmonitor" , "Book" , "hand"]

# Set random colors for each class
np.random.seed(42)  # Fix random seed
COLORS = np.random.uniform(0, 255, size=(len(CLASSES), 3))

# Load the pre-trained model (use absolute paths if necessary)
print("[INFO] Loading model...")
net = cv2.dnn.readNetFromCaffe(
    r"C:\Users\aarav\OneDrive\Desktop\object detection code and file\deploy.prototxt",
    r"C:\Users\aarav\OneDrive\Desktop\object detection code and file\mobilenet_iter_73000.caffemodel"
)

# Start webcam
print("[INFO] Starting camera...")
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("[ERROR] Could not open webcam.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Unable to receive frame from webcam.")
        break

    (h, w) = frame.shape[:2]

    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)),
                                 0.007843, (300, 300), 127.5)

    net.setInput(blob)
    detections = net.forward()

    # Loop over detections
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.2:
            idx = int(detections[0, 0, i, 1])
            if idx >= len(CLASSES):  # Index check
                continue
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")
            label = f"{CLASSES[idx]}: {confidence * 100:.2f}%"
            color = COLORS[idx].astype(int)

            cv2.rectangle(frame, (startX, startY), (endX, endY), color.tolist(), 2)
            y = startY - 15 if startY - 15 > 15 else startY + 15
            cv2.putText(frame, label, (startX, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color.tolist(), 2)

    cv2.imshow("Object Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
