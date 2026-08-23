import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import cv2
from src.models.cnn_model import MiddleZoneCNN

class SanskritDataset(Dataset):
    def __init__(self, csv_file, img_dir):
        self.data_frame = pd.read_csv(csv_file)
        self.img_dir = img_dir

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        img_name = os.path.join(self.img_dir, self.data_frame.iloc[idx, 0])
        image = cv2.imread(img_name, cv2.IMREAD_GRAYSCALE)
        image = cv2.resize(image, (64, 64))
        
        # Normalize and convert to tensor
        image = image.astype(float) / 255.0
        image = torch.tensor(image, dtype=torch.float32).unsqueeze(0)
        
        label = int(self.data_frame.iloc[idx, 1])
        return image, label

def train_custom_ocr(data_dir: str, epochs: int, batch_size: int, lr: float):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Setup Dataset and DataLoader
    train_csv = os.path.join(data_dir, "train.csv")
    val_csv = os.path.join(data_dir, "val.csv")
    img_dir = os.path.join(data_dir, "images")
    
    train_dataset = SanskritDataset(csv_file=train_csv, img_dir=img_dir)
    val_dataset = SanskritDataset(csv_file=val_csv, img_dir=img_dir)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Initialize Model, Loss, Optimizer
    model = MiddleZoneCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    os.makedirs("models/ocr", exist_ok=True)
    best_acc = 0.0
    
    print("Starting training...")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
        train_acc = 100 * correct / total
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
                
        val_acc = 100 * val_correct / val_total
        
        print(f"Epoch [{epoch+1}/{epochs}] - "
              f"Train Loss: {running_loss/len(train_loader):.4f} - Train Acc: {train_acc:.2f}% - "
              f"Val Loss: {val_loss/len(val_loader):.4f} - Val Acc: {val_acc:.2f}%")
              
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "models/ocr/middle_zone_cnn.pth")
            print(f"-> Saved new best model with Val Acc: {val_acc:.2f}%")
            
    print("Training completed.")
    print(f"Best Validation Accuracy: {best_acc:.2f}%")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/synthetic_dataset", help="Path to dataset")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()
    
    train_custom_ocr(args.data_dir, args.epochs, args.batch_size, args.lr)
