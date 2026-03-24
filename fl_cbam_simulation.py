import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import accuracy_score, recall_score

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
        return self.sigmoid(
            self.fc(self.avg_pool(x)) +
            self.fc(self.max_pool(x))
        )


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        max_, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg, max_], dim=1)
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
# RESNET + CBAM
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


class ResNetCBAM(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = models.resnet18(weights=None)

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

dataset = datasets.ImageFolder("data/raw/LIDC_IDRI_PNG_CONV/train", transform=transform)

# -------- NON-IID SPLIT --------
benign_idx = [i for i, (_, label) in enumerate(dataset.samples) if label == 0]
malignant_idx = [i for i, (_, label) in enumerate(dataset.samples) if label == 1]

client1_idx = benign_idx[:400] + malignant_idx[:50]
client2_idx = malignant_idx[50:450] + benign_idx[400:450]
client3_idx = benign_idx[450:] + malignant_idx[450:]

client_datasets = [
    Subset(dataset, client1_idx),
    Subset(dataset, client2_idx),
    Subset(dataset, client3_idx),
]

print("\nClient Data Distribution:")
for i, client in enumerate(client_datasets):
    labels = [dataset.samples[idx][1] for idx in client.indices]
    print(f"Client {i+1}: Benign={labels.count(0)}, Malignant={labels.count(1)}")

# Validation
val_dataset = datasets.ImageFolder("data/raw/LIDC_IDRI_PNG_CONV/valid", transform=transform)
val_loader = DataLoader(val_dataset, batch_size=32)

# =========================
# FL FUNCTIONS
# =========================

def train_local(model, loader):
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=0.00005)  # 🔥 lower LR
    criterion = nn.CrossEntropyLoss()

    for epoch in range(2):   # 🔥 local epochs
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()

    return model.state_dict()


def evaluate(model):
    model.eval()
    preds, labels_list = [], []

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            outputs = model(images)
            _, pred = torch.max(outputs, 1)

            preds.extend(pred.cpu().numpy())
            labels_list.extend(labels.numpy())

    acc = accuracy_score(labels_list, preds)
    recall = recall_score(labels_list, preds)
    return acc, recall


def average_weights(weights):
    avg = weights[0]
    for key in avg.keys():
        for i in range(1, len(weights)):
            avg[key] += weights[i][key]
        avg[key] = avg[key] / len(weights)
    return avg


# =========================
# FEDERATED TRAINING
# =========================

global_model = ResNetCBAM().to(device)

rounds = 10   # 🔥 increased rounds

for r in range(rounds):
    print(f"\n--- Federated Round {r+1} ---")

    local_weights = []

    for i, client_data in enumerate(client_datasets):
        loader = DataLoader(client_data, batch_size=32, shuffle=True)

        local_model = ResNetCBAM().to(device)
        local_model.load_state_dict(global_model.state_dict())

        w = train_local(local_model, loader)
        local_weights.append(w)

        print(f"Client {i+1} trained")

    global_weights = average_weights(local_weights)
    global_model.load_state_dict(global_weights)

    acc, recall = evaluate(global_model)
    print(f"Global Model → Acc: {acc:.4f} | Recall: {recall:.4f}")

print("\nFederated Training Complete")