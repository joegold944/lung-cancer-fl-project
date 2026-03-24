import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, recall_score, f1_score

# =========================
# CBAM MODULE
# =========================

class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False)
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(x))


class CBAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.ca = ChannelAttention(channels)
        self.sa = SpatialAttention()

    def forward(self, x):
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x


# =========================
# MODIFY RESNET BLOCK
# =========================

class BasicBlockCBAM(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block
        self.cbam = CBAM(block.conv2.out_channels)

    def forward(self, x):
        out = self.block(x)
        out = self.cbam(out)
        return out


# =========================
# RESNET + FULL CBAM
# =========================

class ResNetCBAM(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = models.resnet18(weights=None)

        # Replace blocks with CBAM blocks
        backbone.layer1 = nn.Sequential(*[BasicBlockCBAM(b) for b in backbone.layer1])
        backbone.layer2 = nn.Sequential(*[BasicBlockCBAM(b) for b in backbone.layer2])
        backbone.layer3 = nn.Sequential(*[BasicBlockCBAM(b) for b in backbone.layer3])
        backbone.layer4 = nn.Sequential(*[BasicBlockCBAM(b) for b in backbone.layer4])

        backbone.fc = nn.Linear(backbone.fc.in_features, 2)

        self.model = backbone

    def forward(self, x):
        return self.model(x)


# =========================
# DEVICE
# =========================

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Using device:", device)

# =========================
# DATA
# =========================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
])

train_dir = "data/raw/LIDC_IDRI_PNG_CONV/train"
val_dir = "data/raw/LIDC_IDRI_PNG_CONV/valid"

train_dataset = datasets.ImageFolder(train_dir, transform=transform)
val_dataset = datasets.ImageFolder(val_dir, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

print("Classes:", train_dataset.classes)

# =========================
# MODEL
# =========================

model = ResNetCBAM().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)

# =========================
# TRAIN
# =========================

epochs = 10
best_recall = 0

for epoch in range(epochs):
    model.train()
    correct = 0
    total = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    train_acc = correct / total

    # Validation
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    val_acc = accuracy_score(all_labels, all_preds)
    val_recall = recall_score(all_labels, all_preds)
    val_f1 = f1_score(all_labels, all_preds)

    print(f"Epoch [{epoch+1}/{epochs}] "
          f"Train Acc: {train_acc:.4f} | "
          f"Val Acc: {val_acc:.4f} | "
          f"Recall: {val_recall:.4f} | "
          f"F1: {val_f1:.4f}")

    if val_recall > best_recall:
        best_recall = val_recall
        torch.save(model.state_dict(), "best_cbam_model.pth")
        print("🔥 Best CBAM model saved!")

print("Training Complete")
print("Best Validation Recall:", best_recall)