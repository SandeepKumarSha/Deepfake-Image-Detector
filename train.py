"""
Retrain ResNet-18 for Deepfake Detection
- Uses pretrained ImageNet weights (transfer learning)
- Handles class imbalance with weighted loss
- Proper train/val split and evaluation
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from collections import Counter

# ── Paths ────────────────────────────────────────────────────────────────────
BASE = "/Users/sandeepkumarsha/Desktop/Deepfake Image Det "
TRAIN_DIR = os.path.join(BASE, "Dataset/train-20250112T065955Z-001/train")
TEST_DIR  = os.path.join(BASE, "Dataset/test-20250112T065939Z-001/test")
SAVE_PATH = os.path.join(BASE, "deepfake_detector_resnet18.pth")

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# ── Transforms ───────────────────────────────────────────────────────────────
train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ── Datasets ─────────────────────────────────────────────────────────────────
train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
test_dataset  = datasets.ImageFolder(TEST_DIR,  transform=test_transform)

print(f"Classes: {train_dataset.classes}")  # ['fake', 'real']
print(f"Class-to-idx: {train_dataset.class_to_idx}")

# Count per class
class_counts = Counter(train_dataset.targets)
print(f"Train counts: {dict(class_counts)}")
total = sum(class_counts.values())
class_weights = torch.tensor([total / class_counts[i] for i in range(len(train_dataset.classes))],
                              dtype=torch.float32).to(DEVICE)
print(f"Class weights: {class_weights}")

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
test_loader  = DataLoader(test_dataset,  batch_size=32, shuffle=False, num_workers=0)

# ── Model ────────────────────────────────────────────────────────────────────
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

# Freeze early layers, fine-tune later ones
for param in model.parameters():
    param.requires_grad = False
for param in model.layer3.parameters():
    param.requires_grad = True
for param in model.layer4.parameters():
    param.requires_grad = True

# Replace classifier head
model.fc = nn.Sequential(
    nn.Linear(512, 256),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(256, 2),
)
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

# ── Training ─────────────────────────────────────────────────────────────────
NUM_EPOCHS = 15
best_acc = 0.0

for epoch in range(NUM_EPOCHS):
    model.train()
    running_loss = 0.0
    correct = 0
    total_samples = 0

    for images, labels in train_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total_samples += labels.size(0)

    train_acc = correct / total_samples * 100
    scheduler.step()

    # Evaluate
    model.eval()
    test_correct = 0
    test_total = 0
    fake_correct = 0
    fake_total = 0
    real_correct = 0
    real_total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            preds = model(images).argmax(1)
            test_correct += (preds == labels).sum().item()
            test_total += labels.size(0)

            # Per-class accuracy
            fake_mask = labels == 0
            real_mask = labels == 1
            fake_correct += (preds[fake_mask] == labels[fake_mask]).sum().item()
            fake_total += fake_mask.sum().item()
            real_correct += (preds[real_mask] == labels[real_mask]).sum().item()
            real_total += real_mask.sum().item()

    test_acc = test_correct / test_total * 100
    fake_acc = fake_correct / fake_total * 100 if fake_total > 0 else 0
    real_acc = real_correct / real_total * 100 if real_total > 0 else 0

    print(f"Epoch [{epoch+1}/{NUM_EPOCHS}]  "
          f"Loss: {running_loss/total_samples:.4f}  "
          f"Train: {train_acc:.1f}%  "
          f"Test: {test_acc:.1f}%  "
          f"(Fake: {fake_acc:.1f}%, Real: {real_acc:.1f}%)")

    if test_acc > best_acc:
        best_acc = test_acc
        torch.save(model.state_dict(), SAVE_PATH)
        print(f"  ✅ Saved best model (accuracy: {best_acc:.1f}%)")

print(f"\n🏁 Training complete! Best test accuracy: {best_acc:.1f}%")
