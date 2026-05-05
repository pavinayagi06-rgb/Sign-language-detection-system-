import cv2
import urllib.request
import os
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), 
    (0, 5), (5, 6), (6, 7), (7, 8), 
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16), 
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)
]

class HandTracker:
    def __init__(self, mode=False, max_hands=2, detection_con=0.7, track_con=0.7):
        model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'model', 'hand_landmarker.task')
        if not os.path.exists(model_path):
            print("Downloading hand_landmarker.task from MediaPipe...")
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            urllib.request.urlretrieve(
                "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
                model_path
            )
            print("Download complete.")

        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_con,
            min_hand_presence_confidence=track_con,
            min_tracking_confidence=track_con
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.current_result = None

    def find_hands(self, img, draw=True):
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        
        self.current_result = self.detector.detect(mp_image)
        
        if draw and self.current_result and self.current_result.hand_landmarks:
            for hand_landmarks in self.current_result.hand_landmarks:
                h, w, _ = img.shape
                points = []
                for lm in hand_landmarks:
                    x, y = int(lm.x * w), int(lm.y * h)
                    points.append((x, y))
                    cv2.circle(img, (x, y), 4, (0, 255, 255), -1)
                
                for connection in HAND_CONNECTIONS:
                    p1 = points[connection[0]]
                    p2 = points[connection[1]]
                    cv2.line(img, p1, p2, (255, 0, 255), 2)
                
        return img

    def get_landmarks(self, img):
        landmarks = []
        if self.current_result and self.current_result.hand_landmarks:
            hands_extracted = 0
            for hand in self.current_result.hand_landmarks:
                if hands_extracted >= 2:
                    break
                
                base_x, base_y, base_z = hand[0].x, hand[0].y, hand[0].z
                max_dist = max([((lm.x - base_x)**2 + (lm.y - base_y)**2 + (lm.z - base_z)**2)**0.5 for lm in hand])
                if max_dist == 0: max_dist = 1.0

                for lm in hand:
                    landmarks.extend([
                        (lm.x - base_x) / max_dist,
                        (lm.y - base_y) / max_dist,
                        (lm.z - base_z) / max_dist
                    ])
                hands_extracted += 1
            
            while hands_extracted < 2:
                landmarks.extend([0.0] * 63)
                hands_extracted += 1
        return landmarks
