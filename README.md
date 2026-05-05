# Sign-language-detection-system- (Real-Time Hand Gesture Recognition AI)

A production-ready deep learning web application that detects hand gestures via your webcam and translates them into on-screen text and audio speech.

## Features
- **Real-Time Webcam Streaming**: High frame-rate MJPEG feed via Flask.
- **Hand Detection**: State-of-the-Art MediaPipe landmark tracking (21 keypoints).
- **Custom Deep Learning**: Pytorch Neural Network mapping landmarks to classes.
- **Text-to-Speech (TTS)**: Built-in voice synthesis in the browser for hands-free feedback.
- **Glassmorphic UI**: Ultra-modern, responsive frontend designed with sleek gradients and dark mode.

## Project Structure
```text
gesture_app/
│
├── backend/
│   ├── app.py                     # Main Flask Server
│   ├── train_dummy_model.py       # PyTorch Model Generator script
│   ├── model/
│   │   └── gesture_model.pt       # Compiled PyTorch Neural Net weights
│   ├── utils/
│   │   ├── camera.py              # Hardware CV2 Video Capture wrapper
│   │   ├── hand_tracker.py        # MediaPipe inference engine
│   │   └── gesture_classifier.py  # PyTorch Prediction engine
│
├── frontend/
│   ├── templates/
│   │   └── index.html             # UI Structure
│   ├── static/
│   │   ├── style.css              # Glassmorphic Styles
│   │   └── script.js              # Polling & TTS logic
│
├── requirements.txt
└── README.md
```

## Installation

### Prerequisites
- Python 3.10+
- An integrated or USB webcam

### Setup Environment
1. Clone this repository or copy the exact folder structure.
2. Install the necessary dependencies:
```bash
pip install -r requirements.txt
```

### Initializing the ML Engine
By default, the architecture provides a skeleton model. To ensure the code runs flawlessly on startup, generate the precursory Neural Network weights by running:
```bash
python backend/train_dummy_model.py
```
> **Note:** This trains a model on synthetic dummy data to satisfy the architectural pipeline. For real-world accurate predictions, modify the `generate_synthetic_data` method inside `train_dummy_model.py` to collect and stream real normalized MediaPipe landmarks mapped to actual gestures!

## Running the Application

1. Spin up the Flask server from the root directory:
```bash
python app.py
```

2. Open your web browser and navigate to:
```text
http://localhost:5000
```

3. Click the **Start Camera** button to grant permissions and begin real-time translation! Toggle the **Voice Output** switch to hear the predictions out loud.

## Future Improvements
- Multi-language Translation (expand gTTS mapping).
- Automate Data Collection Script inside the UI.
- Deploy the Web App using Docker.
