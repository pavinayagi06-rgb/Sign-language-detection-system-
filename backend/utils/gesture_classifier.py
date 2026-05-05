import torch
import torch.nn as nn
import os
import json

class GestureNN(nn.Module):
    def __init__(self, input_size=126, num_classes=5):
        super(GestureNN, self).__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.relu1 = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.fc2 = nn.Linear(128, 64)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(64, num_classes)

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu1(out)
        out = self.dropout(out)
        out = self.fc2(out)
        out = self.relu2(out)
        out = self.fc3(out)
        return out

class GestureClassifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.labels = ["Unknown"]
        self.load_labels()
        self.model = GestureNN(num_classes=len(self.labels)).to(self.device)
        self.model.eval()
        self.load_model()

    def load_labels(self):
        backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        classes_path = os.path.join(backend_dir, 'model', 'classes.json')
        if os.path.exists(classes_path):
            with open(classes_path, 'r') as f:
                self.labels = json.load(f)
        else:
            self.labels = ["Hello", "Yes", "No", "Thanks", "I Love You"]

    def load_model(self):
        backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        model_path = os.path.join(backend_dir, 'model', 'gesture_model.pt')
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            print("Loaded gesture_model.pt gracefully!")
        else:
            print("WARNING: gesture_model.pt not found. The neural net contains randomized weights.")

    def predict(self, landmarks):
        if len(landmarks) != 126:
            return "-", 0.0
        
        with torch.no_grad():
            input_tensor = torch.tensor(landmarks, dtype=torch.float32).unsqueeze(0).to(self.device)
            output = self.model(input_tensor)
            probabilities = torch.nn.functional.softmax(output, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
            score = confidence.item()
            label = self.labels[predicted.item()]
            
            return label, score
