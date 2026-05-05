import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import json
import os

class CustomGestureNN(nn.Module):
    def __init__(self, input_size=126, num_classes=5):
        super(CustomGestureNN, self).__init__()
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

def train_custom_model():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(base_dir, 'model')
    
    # Load dataset
    try:
        X_train = np.load(os.path.join(model_dir, 'X.npy'))
        y_train = np.load(os.path.join(model_dir, 'y.npy'))
        with open(os.path.join(model_dir, 'classes.json'), 'r') as f:
            classes = json.load(f)
    except FileNotFoundError:
        print("Dataset not found! Please run python backend/build_image_dataset.py first.")
        return

    num_classes = len(classes)
    print(f"Training on {X_train.shape[0]} samples across {num_classes} classes...")
    
    X_train_tensor = torch.tensor(X_train)
    y_train_tensor = torch.tensor(y_train)
    
    model = CustomGestureNN(input_size=126, num_classes=num_classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 100
    for epoch in range(epochs):
        optimizer.zero_grad()
        outputs = model(X_train_tensor)
        loss = criterion(outputs, y_train_tensor)
        loss.backward()
        optimizer.step()

        if (epoch+1) % 20 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')

    model_path = os.path.join(model_dir, 'gesture_model.pt')
    torch.save(model.state_dict(), model_path)
    
    print(f"Custom Model mapping to {classes} successfully saved to {model_path}!")

if __name__ == '__main__':
    train_custom_model()
