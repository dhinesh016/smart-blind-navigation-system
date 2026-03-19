# 👓 Wearable Smart Glass for Blind Navigation & Currency Recognition

An AI-powered wearable system designed to assist visually impaired individuals by detecting objects, estimating distance, and recognizing Indian currency using **ESP32-CAM and YOLO models**.

---

## 🚀 Features

* 🧠 Real-time object detection (YOLOv3 - COCO dataset)
* 💰 Indian currency recognition (Custom YOLOv4 model)
* 📏 Distance estimation using bounding box width
* 🔊 Voice feedback using Text-to-Speech (pyttsx3)
* 📡 Live streaming from ESP32-CAM
* 🧭 Direction guidance (left / right / center)

---

## 🛠️ Tech Stack

* Python
* OpenCV (DNN)
* YOLOv3 & YOLOv4
* ESP32-CAM
* pyttsx3 (TTS)

---

## 📁 Project Structure

```id="tree01"
wearable-smart-glass/
│
├── models/                # (Not included in repo)
├── src/
│   └── main.py
├── assets/
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup Instructions

### 1️⃣ Clone Repository

```id="clone01"
git clone https://github.com/your-username/wearable-smart-glass.git
cd wearable-smart-glass
```

---

### 2️⃣ Install Dependencies

```id="inst01"
pip install -r requirements.txt
```

---

### 3️⃣ Add Model Files (Manual Step)

Download and place these inside `models/` folder:

* YOLOv3 weights & cfg (COCO)
* Custom YOLOv4 weights (currency detection)
* `.names` files

---

### 4️⃣ Update ESP32-CAM URL

```id="url01"
ESP32_CAM_URL = "http://<your-ip>/capture"
```

---

### 5️⃣ Run the Project

```id="run01"
python src/main.py
```

---

## 📸 Demo

![Detection](assets/IMG-20250523-WA0001.jpg)
![Currency](assets/Screenshot.png)

---

## 🧠 How It Works

1. ESP32-CAM streams live video
2. Frames are processed using YOLO models
3. Objects & currency are detected
4. Distance is estimated
5. Voice feedback guides the user

---

## ⚠️ Notes

* Model files are not included due to size
* Update paths before running
* Requires stable WiFi for ESP32-CAM

---

## 🔮 Future Improvements

* 🎧 Bluetooth audio output
* 📱 Mobile app integration
* ⚡ Faster model (YOLOv8 / Tiny models)
* 🧠 Edge AI deployment

---

## 👨‍💻 Author

**Dhinesh S**

---

⭐ If you like this project, give it a star!
