import cv2
import threading
from .hand_tracker import HandTracker
from .gesture_classifier import GestureClassifier
import numpy as np

class CameraManager:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(CameraManager, cls).__new__(cls)
                cls._instance._init()
            return cls._instance

    def _init(self):
        self.video = None
        self.is_running = False
        self.tracker = HandTracker()
        self.classifier = GestureClassifier()
        self.current_prediction = {"gesture": "-", "confidence": 0.0}

    def start(self):
        if not self.is_running:
            self.video = cv2.VideoCapture(0)
            # If camera doesn't open properly, handle graceully via read failure later
            self.is_running = True

    def stop(self):
        if self.is_running:
            self.is_running = False
            if self.video is not None:
                self.video.release()
            self.video = None

    def get_frame(self):
        if not self.is_running or self.video is None:
            return None

        success, frame = self.video.read()
        if not success:
            # Return a blank screen if there is no physical camera (like in some VM containers)
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(frame, "No Camera Detected", (180, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            ret, jpeg = cv2.imencode('.jpg', frame)
            return jpeg.tobytes()

        # Flip horizontally for natural selfie view
        frame = cv2.flip(frame, 1)

        frame = self.tracker.find_hands(frame)
        landmarks = self.tracker.get_landmarks(frame)

        if landmarks:
            gesture, confidence = self.classifier.predict(landmarks)
            self.current_prediction = {
                "gesture": gesture,
                "confidence": round(confidence * 100, 2)
            }
        else:
            self.current_prediction = {"gesture": "-", "confidence": 0.0}

        ret, jpeg = cv2.imencode('.jpg', frame)
        return jpeg.tobytes()

    def get_prediction(self):
        return self.current_prediction
