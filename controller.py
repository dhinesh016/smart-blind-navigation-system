import cv2
import numpy as np
import os
import pyttsx3
import urllib.request
import time
import re

# Initialize text-to-speech
engine = pyttsx3.init()
engine.setProperty('rate', 150)

# ESP32-CAM stream URL
ESP32_CAM_URL = "http://192.168.154.151/capture"

# Paths to YOLO models
models = {
    "Currency YOLO": {
        "weights": r"C:\Users\crazy\Desktop\wearable smart glass\yolov4-custom_best.weights",
        "cfg": r"C:\Users\crazy\Desktop\wearable smart glass\yolov4-custom.cfg",
        "names": r"C:\Users\crazy\Desktop\wearable smart glass\piford.names"
    },
    "Object YOLO": {
        "weights": r"C:\Users\crazy\Desktop\wearable smart glass\yolov3.weights",
        "cfg": r"C:\Users\crazy\Desktop\wearable smart glass\yolov3.cfg",
        "names": r"C:\Users\crazy\Desktop\wearable smart glass\coco.names"
    }
}

# Load models and class labels
nets, class_names, input_sizes = {}, {}, {}

for name, paths in models.items():
    if not all(os.path.exists(paths[k]) for k in paths):
        print(f"❌ Error: Missing files for {name}")
        exit()

    with open(paths["names"], "r") as f:
        class_names[name] = [line.strip() for line in f.readlines()]

    with open(paths["cfg"], "r") as f:
        cfg_content = f.read()
        width = int(re.search(r'width=(\d+)', cfg_content).group(1))
        height = int(re.search(r'height=(\d+)', cfg_content).group(1))
        input_sizes[name] = (width, height)

    net = cv2.dnn.readNetFromDarknet(paths["cfg"], paths["weights"])
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    nets[name] = net

# Parameters
CONF_THRESHOLDS = {
    "Currency YOLO": 0.3,
    "Object YOLO": 0.6
}
NMS_THRESHOLD = 0.4

# Distance estimation
KNOWN_WIDTH = 50  # cm (adjust based on real object width)
FOCAL_LENGTH = 600  # adjust after calibration
WARNING_DISTANCE = 50  # cm

def calculate_distance(width_pixels):
    return round((KNOWN_WIDTH * FOCAL_LENGTH) / width_pixels, 2) if width_pixels > 0 else -1

def determine_position(x, frame_width):
    if x < frame_width / 3:
        return "left"
    elif x > 2 * frame_width / 3:
        return "right"
    else:
        return "center"

def get_opposite_direction(position):
    return {
        "left": "Move right",
        "right": "Move left",
        "center": "Stay centered"
    }.get(position, "Unknown")

# Main loop
while True:
    try:
        response = urllib.request.urlopen(ESP32_CAM_URL, timeout=10)
        img_array = np.asarray(bytearray(response.read()), dtype=np.uint8)
        frame = cv2.imdecode(img_array, -1)

        if frame is None or frame.size == 0:
            raise ValueError("❌ Empty frame received.")

        height, width = frame.shape[:2]
        object_announcements = []
        currency_announcements = []

        for model_name, net in nets.items():
            input_width, input_height = input_sizes[model_name]
            blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (input_width, input_height), swapRB=True, crop=False)
            net.setInput(blob)

            output_layers = [net.getLayerNames()[i - 1] for i in net.getUnconnectedOutLayers()]
            outputs = net.forward(output_layers)

            boxes, confidences, class_ids = [], [], []

            for output in outputs:
                for detection in output:
                    scores = detection[5:]
                    class_id = np.argmax(scores)
                    confidence = scores[class_id]
                    if confidence > CONF_THRESHOLDS[model_name]:
                        center_x, center_y, w, h = (detection[0:4] * np.array([width, height, width, height])).astype("int")
                        x = int(center_x - w / 2)
                        y = int(center_y - h / 2)
                        boxes.append([x, y, w, h])
                        confidences.append(float(confidence))
                        class_ids.append(class_id)

            indices = cv2.dnn.NMSBoxes(boxes, confidences, CONF_THRESHOLDS[model_name], NMS_THRESHOLD)

            if len(indices) > 0:
                for i in indices:
                    i = i[0] if isinstance(i, (list, tuple, np.ndarray)) else i
                    x, y, w, h = boxes[i]
                    label = class_names[model_name][class_ids[i]]
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
                    cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                    if model_name == "Object YOLO":
                        distance = calculate_distance(w)
                        position = determine_position(x, width)
                        direction = get_opposite_direction(position)
                        if distance < WARNING_DISTANCE:
                            message = f"Warning! {label} is too close at {distance} centimeters. {direction}."
                        else:
                            message = f"{label} detected at {distance} centimeters on the {position}."
                        object_announcements.append(message)
                    elif model_name == "Currency YOLO":
                        currency_announcements.append(f"Detected currency: {label}.")

        # Speak only if any object or currency was detected
        for msg in object_announcements + currency_announcements:
            print("🔊", msg)
            engine.say(msg)
            engine.runAndWait()

        cv2.imshow("ESP32-CAM Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    except Exception as e:
        print(f"⚠️ Error: {e}")
        time.sleep(1)

cv2.destroyAllWindows()
