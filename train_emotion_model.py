import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import json

# Set seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Define PyTorch Dataset
class SpeechDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y.values, dtype=torch.long)
        
    def __len__(self):
        return len(self.X)
        
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# Define PyTorch Model (MLP Classifier)
class EmotionMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim1=64, hidden_dim2=32, num_classes=3):
        super(EmotionMLP, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim1),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim1, hidden_dim2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim2, num_classes)
        )
        
    def forward(self, x):
        return self.network(x)

def train_model():
    print("Loading speech emotion features...")
    df = pd.read_csv('speech_emotion_features.csv')
    
    # Feature columns (everything except label and emotion_name)
    feature_cols = [col for col in df.columns if col not in ['label', 'emotion_name']]
    X = df[feature_cols].values
    y = df['label']
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Preprocessing: Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save the scaler
    joblib.dump(scaler, 'emotion_scaler.joblib')
    print("StandardScaler saved to: emotion_scaler.joblib")
    
    # Create PyTorch datasets and loaders
    train_dataset = SpeechDataset(X_train_scaled, y_train)
    test_dataset = SpeechDataset(X_test_scaled, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    
    # Initialize model
    input_dim = len(feature_cols)
    model = EmotionMLP(input_dim=input_dim)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    
    # Training parameters
    epochs = 60
    history = {
        'train_loss': [],
        'test_loss': [],
        'test_accuracy': []
    }
    
    print("\nTraining PyTorch Deep Learning Model...")
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * batch_x.size(0)
            
        epoch_loss = running_loss / len(train_loader.dataset)
        history['train_loss'].append(epoch_loss)
        
        # Validation evaluation
        model.eval()
        test_loss = 0.0
        correct = 0
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                test_loss += loss.item() * batch_x.size(0)
                
                _, preds = torch.max(outputs, 1)
                correct += torch.sum(preds == batch_y).item()
                all_preds.extend(preds.numpy())
                all_targets.extend(batch_y.numpy())
                
        epoch_test_loss = test_loss / len(test_loader.dataset)
        epoch_test_acc = correct / len(test_loader.dataset)
        
        history['test_loss'].append(epoch_test_loss)
        history['test_accuracy'].append(epoch_test_acc)
        
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch}/{epochs} - Train Loss: {epoch_loss:.4f} - Test Loss: {epoch_test_loss:.4f} - Test Acc: {epoch_test_acc:.4f}")
            
    # Final evaluation metrics
    print("\nTraining completed. Evaluating model...")
    acc = accuracy_score(all_targets, all_preds)
    cm = confusion_matrix(all_targets, all_preds).tolist()
    report = classification_report(all_targets, all_preds, target_names=["happy", "sad", "angry"], output_dict=True)
    
    print(f"Final Test Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(all_targets, all_preds, target_names=["happy", "sad", "angry"]))
    
    # Save the PyTorch model weights
    torch.save(model.state_dict(), 'emotion_model.pth')
    print("Trained model weights saved to: emotion_model.pth")
    
    # Save metrics and history
    eval_metrics = {
        'accuracy': acc,
        'confusion_matrix': cm,
        'classification_report': report,
        'history': history
    }
    
    with open('emotion_metrics.json', 'w') as f:
        json.dump(eval_metrics, f, indent=4)
    print("Metrics and history saved to: emotion_metrics.json")

if __name__ == "__main__":
    train_model()
