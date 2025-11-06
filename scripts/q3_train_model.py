import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import pandas as pd
import torchmetrics
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from sklearn.metrics import confusion_matrix, classification_report

# ---------------------------------------------------------
# CONFIG
# ---------------------------------------------------------
DATA_DIR = "data/rgb"
DS_DIR = "dataset"
OUT_DIR = "visualisations"
os.makedirs(OUT_DIR, exist_ok=True)

TRAIN_CSV = os.path.join(DS_DIR, "train.csv")
TEST_CSV = os.path.join(DS_DIR, "test.csv")
LOG_CSV = os.path.join(OUT_DIR, "training_log.csv")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 32
EPOCHS = 15
LR = 1e-4

# ---------------------------------------------------------
# DATASET CLASS
# ---------------------------------------------------------
class LandCoverDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.data = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform
        self.labels = sorted(self.data["land_cover_label"].unique())
        self.label_to_idx = {label: idx for idx, label in enumerate(self.labels)}

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_path = os.path.join(self.img_dir, row["image_name"])
        image = Image.open(img_path).convert("RGB")
        label = self.label_to_idx[row["land_cover_label"]]
        if self.transform:
            image = self.transform(image)
        return image, label

# ---------------------------------------------------------
# TRANSFORMS
# ---------------------------------------------------------
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------
train_dataset = LandCoverDataset(TRAIN_CSV, DATA_DIR, transform)
test_dataset = LandCoverDataset(TEST_CSV, DATA_DIR, transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
num_classes = len(train_dataset.labels)
print(f"Detected {num_classes} land cover classes.")
print("Using device:", DEVICE)

# ---------------------------------------------------------
# MODEL SETUP (ResNet18)
# ---------------------------------------------------------
model = models.resnet18(pretrained=True)
model.fc = nn.Linear(model.fc.in_features, num_classes)
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

acc_metric = torchmetrics.Accuracy(task="multiclass", num_classes=num_classes).to(DEVICE)
f1_metric = torchmetrics.F1Score(task="multiclass", num_classes=num_classes).to(DEVICE)

# ---------------------------------------------------------
# TRAINING LOOP WITH TRACKING
# ---------------------------------------------------------
train_losses, val_losses, val_accs, val_f1s = [], [], [], []
best_f1 = 0.0

with open(LOG_CSV, "w") as f:
    f.write("epoch,train_loss,val_loss,val_acc,val_f1\n")

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0

    for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    train_loss = running_loss / len(train_loader)

    # Validation
    model.eval()
    val_loss, preds, trues = 0.0, [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            preds.extend(predicted.cpu().numpy())
            trues.extend(labels.cpu().numpy())

    preds_tensor = torch.tensor(preds)
    trues_tensor = torch.tensor(trues)
    acc = acc_metric(preds_tensor.to(DEVICE), trues_tensor.to(DEVICE)).item()
    f1 = f1_metric(preds_tensor.to(DEVICE), trues_tensor.to(DEVICE)).item()

    val_loss /= len(test_loader)
    train_losses.append(train_loss)
    val_losses.append(val_loss)
    val_accs.append(acc)
    val_f1s.append(f1)

    print(f"Epoch {epoch+1}: TrainLoss={train_loss:.4f}, ValLoss={val_loss:.4f}, Acc={acc:.4f}, F1={f1:.4f}")

    with open(LOG_CSV, "a") as f:
        f.write(f"{epoch+1},{train_loss:.4f},{val_loss:.4f},{acc:.4f},{f1:.4f}\n")

    if f1 > best_f1:
        best_f1 = f1
        torch.save(model.state_dict(), os.path.join(OUT_DIR, "best_resnet18.pth"))
        print(f"✓ Saved new best model (F1={f1:.4f})")

torch.save(model.state_dict(), os.path.join(OUT_DIR, "last_resnet18.pth"))
print("Training complete.")

# ---------------------------------------------------------
# PLOT TRAINING CURVES
# ---------------------------------------------------------
plt.figure(figsize=(10, 5))
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Val Loss")
plt.title("Loss Curves")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.savefig(os.path.join(OUT_DIR, "loss_curve.png"))
plt.close()

plt.figure(figsize=(10, 5))
plt.plot(val_accs, label="Validation Accuracy")
plt.plot(val_f1s, label="Validation F1 Score")
plt.title("Accuracy and F1 Score per Epoch")
plt.xlabel("Epoch")
plt.ylabel("Score")
plt.legend()
plt.savefig(os.path.join(OUT_DIR, "metrics_curve.png"))
plt.close()

print("Saved loss_curve.png and metrics_curve.png")

# ---------------------------------------------------------
# FINAL EVALUATION
# ---------------------------------------------------------
model.eval()
preds, trues = [], []
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        preds.extend(predicted.cpu().numpy())
        trues.extend(labels.cpu().numpy())

idx_to_label = {v: k for k, v in train_dataset.label_to_idx.items()}
true_labels = [idx_to_label[i] for i in trues]
pred_labels = [idx_to_label[i] for i in preds]

# Custom F1 Implementation
def custom_f1(y_true, y_pred, num_classes):
    f1s = []
    for c in range(num_classes):
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        precision = tp / (tp + fp + 1e-9)
        recall = tp / (tp + fn + 1e-9)
        f1 = 2 * precision * recall / (precision + recall + 1e-9)
        f1s.append(f1)
    return np.mean(f1s)

custom_f1_score = custom_f1(np.array(trues), np.array(preds), num_classes)
torchmetrics_f1 = f1_metric(torch.tensor(preds).to(DEVICE), torch.tensor(trues).to(DEVICE)).item()

print(f"\nCustom F1 Score: {custom_f1_score:.4f}")
print(f"Torchmetrics F1 Score: {torchmetrics_f1:.4f}")

# Confusion Matrix
cm = confusion_matrix(trues, preds)
plt.figure(figsize=(8, 6))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.colorbar()
plt.savefig(os.path.join(OUT_DIR, "confusion_matrix.png"))
plt.close()
print("Confusion matrix saved.")

# 5 correct and 5 incorrect predictions
correct, incorrect = [], []
for i in range(len(test_dataset)):
    img, label = test_dataset[i]
    output = model(img.unsqueeze(0).to(DEVICE))
    _, pred = torch.max(output, 1)
    pred = pred.item()
    if pred == label and len(correct) < 5:
        correct.append((img, label, pred))
    elif pred != label and len(incorrect) < 5:
        incorrect.append((img, label, pred))
    if len(correct) >= 5 and len(incorrect) >= 5:
        break

def imshow(tensor, label, pred):
    img = tensor.permute(1, 2, 0).cpu().numpy()
    img = (img - img.min()) / (img.max() - img.min())
    plt.imshow(img)
    plt.title(f"T: {idx_to_label[label]}\nP: {idx_to_label[pred]}")
    plt.axis("off")

plt.figure(figsize=(10, 5))
for i, (img, label, pred) in enumerate(correct):
    plt.subplot(2, 5, i + 1)
    imshow(img, label, pred)
plt.suptitle("5 Correct Predictions")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "correct_predictions.png"))
plt.close()

plt.figure(figsize=(10, 5))
for i, (img, label, pred) in enumerate(incorrect):
    plt.subplot(2, 5, i + 1)
    imshow(img, label, pred)
plt.suptitle("5 Incorrect Predictions")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "incorrect_predictions.png"))
plt.close()

print("Saved correct_predictions.png and incorrect_predictions.png.")
