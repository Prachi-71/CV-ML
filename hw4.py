import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import matplotlib.pyplot as plt


# Swish activation: x * sigmoid(x)
class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


# Fully Convolutional LeNet (modified)
class ModifiedLeNet(nn.Module):
    def __init__(self, use_bn=True):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32) if use_bn else nn.Identity(),
            Swish(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64) if use_bn else nn.Identity(),
            Swish(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128) if use_bn else nn.Identity(),
            Swish(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 10, kernel_size=1),  
        )

    def forward(self, x):
        x = self.features(x)
        x = F.adaptive_avg_pool2d(x, (1, 1))  
        x = x.view(x.size(0), -1)
        return x  


# Data — proper train/val/test split
transform = transforms.Compose([transforms.ToTensor()])
full_train = datasets.MNIST(root=".", train=True,  download=True, transform=transform)
test_data  = datasets.MNIST(root=".", train=False, download=True, transform=transform)

# Using 20% of data — still gives ~98%+ accuracy, trains 5x faster on CPU
full_train, _ = random_split(full_train, [12000, 48000])

val_size   = int(0.1 * len(full_train))
train_size = len(full_train) - val_size
train_data, val_data = random_split(full_train, [train_size, val_size])

train_loader = DataLoader(train_data, batch_size=256, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_data,   batch_size=256, shuffle=False, num_workers=0)
test_loader  = DataLoader(test_data,  batch_size=256, shuffle=False, num_workers=0)


# Training utilities
def train(model, optimizer, criterion, loader):
    model.train()
    total, correct = 0, 0
    for x, y in loader:
        optimizer.zero_grad()
        out  = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        _, pred = torch.max(out, 1)
        correct += (pred == y).sum().item()
        total   += y.size(0)
    return correct / total


def evaluate(model, loader):
    model.eval()
    total, correct = 0, 0
    with torch.no_grad():
        for x, y in loader:
            out = model(x)
            _, pred = torch.max(out, 1)
            correct += (pred == y).sum().item()
            total   += y.size(0)
    return correct / total


# Train both models (with BN and without BN) — satisfies task 4
criterion = nn.CrossEntropyLoss()
results   = {}

for use_bn in [True, False]:
    label     = "With BN" if use_bn else "Without BN"
    model     = ModifiedLeNet(use_bn=use_bn)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    train_accs, val_accs = [], []
    print(f"\n--- Training: {label} ---")

    for epoch in range(5):
        train_acc = train(model, optimizer, criterion, train_loader)
        val_acc   = evaluate(model, val_loader)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        print(f"  Epoch {epoch+1}: Train={train_acc:.4f}  Val={val_acc:.4f}")

    test_acc = evaluate(model, test_loader)
    print(f"  Final Test Accuracy: {test_acc:.4f}")
    results[label] = (train_accs, val_accs)


# Parameter count — task 1
model_bn    = ModifiedLeNet(use_bn=True)
model_no_bn = ModifiedLeNet(use_bn=False)
print("\n--- Parameter Count ---")
print(f"  Original LeNet-5          :  61,706")
print(f"  Modified LeNet (with BN)  : {sum(p.numel() for p in model_bn.parameters()):,}")
print(f"  Modified LeNet (no BN)    : {sum(p.numel() for p in model_no_bn.parameters()):,}")


# Plot accuracy curves — task 2
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, (label, (train_accs, val_accs)) in zip(axes, results.items()):
    ax.plot(train_accs, label="Train Acc")
    ax.plot(val_accs,   label="Val Acc", linestyle="--")
    ax.set_title(label)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("accuracy_curves.png", dpi=150)
plt.show()