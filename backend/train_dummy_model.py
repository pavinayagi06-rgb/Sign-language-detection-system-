import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os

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

def generate_synthetic_data(num_samples=1000):
    """
    Generates synthetic random landmarks.
    In real usage, replace this with extracted Mediapipe landmarks mapped to real gestures!
    """
    X = np.random.rand(num_samples, 126).astype(np.float32)
    y = np.random.randint(0, 5, size=(num_samples,)).astype(np.int64)
    return torch.tensor(X), torch.tensor(y)

def train():
    print("Generating synthetic data for Structural Compliant Pipeline...")
    X_train, y_train = generate_synthetic_data(5000)
    
    model = GestureNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    print("Training synthetic dummy model weights...")
    epochs = 100
    for epoch in range(epochs):
        optimizer.zero_grad()
        outputs = model(X_train)
        loss = criterion(outputs, y_train)
        loss.backward()
        optimizer.step()

        if (epoch+1) % 20 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')

    output_dir = os.path.join(os.path.dirname(__file__), 'model')
    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, 'gesture_model.pt')
    torch.save(model.state_dict(), model_path)
    
    print(f"Model successfully saved to {model_path}")
    print("WARNING: This is a randomly initialized/trained model.")
    print("Replace `generate_synthetic_data` logic with actual dataset records for accurate ML predictions.")

if __name__ == '__main__':
    train()
