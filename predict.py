import torch
import torch.nn as nn
import cv2
import numpy as np
from torchvision import transforms, models
from PIL import Image
import sys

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
        return self.sigmoid(self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x)))

class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, 7, padding=3, bias=False)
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
        return x * self.ca(x) * self.sa(x)

# =========================
# MODEL
# =========================

class BasicBlockCBAM(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block
        self.cbam = CBAM(block.conv2.out_channels)

    def forward(self, x):
        return self.cbam(self.block(x))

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
# LOAD MODEL
# =========================

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

model = ResNetCBAM().to(device)
model.load_state_dict(torch.load("best_cbam_model.pth", map_location=device))
model.eval()

# =========================
# HOOKS
# =========================

gradients = None
activations = None

def forward_hook(module, input, output):
    global activations
    activations = output

def backward_hook(module, grad_input, grad_output):
    global gradients
    gradients = grad_output[0]

target_layer = model.model.layer4
target_layer.register_forward_hook(forward_hook)
target_layer.register_backward_hook(backward_hook)

# =========================
# IMAGE
# =========================

img_path = sys.argv[1]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.GaussianBlur(3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
])

image = Image.open(img_path).convert("RGB")
input_tensor = transform(image).unsqueeze(0).to(device)

# =========================
# PREDICTION
# =========================

output = model(input_tensor)
probs = torch.softmax(output, dim=1)

prob_malignant = probs[0][1].item()

if prob_malignant > 0.65:
    prediction = "Malignant"
else:
    prediction = "Benign"

print("\nPrediction:", prediction)
print("Confidence:", prob_malignant)

# =========================
# GRADCAM
# =========================

model.zero_grad()
output[0, 1].backward()

pooled_gradients = torch.mean(gradients, dim=[0, 2, 3])

for i in range(activations.shape[1]):
    activations[:, i, :, :] *= pooled_gradients[i]

heatmap = torch.mean(activations, dim=1).squeeze().cpu().detach().numpy()
heatmap = np.maximum(heatmap, 0)

if np.max(heatmap) != 0:
    heatmap /= np.max(heatmap)

img = cv2.imread(img_path)
heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
heatmap = np.uint8(255 * heatmap)

heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
superimposed = heatmap * 0.5 + img * 0.5

cv2.imwrite("output_with_gradcam.jpg", superimposed)

print("Saved Grad-CAM → output_with_gradcam.jpg")