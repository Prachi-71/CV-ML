import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# Swish Activation: x * sigmoid(x)
class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)

# Fully Convolutional LeNet
class FCN_LeNet(nn.Module):
    def __init__(self, use_bn=True):
        super(FCN_LeNet, self).__init__()       
        self.net = nn.Sequential(
            # Input: 28x28
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32) if use_bn else nn.Identity(),
            Swish(),
            nn.MaxPool2d(kernel_size=2, stride=2), # Output: 14x14
            # Input: 14x14
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64) if use_bn else nn.Identity(),
            Swish(),
            nn.MaxPool2d(kernel_size=2, stride=2), # Output: 7x7
            # Input: 7x7. 
            nn.Conv2d(64, 128, kernel_size=3, padding=0),
            nn.BatchNorm2d(128) if use_bn else nn.Identity(),
            Swish(),#Output: 5x5
            # Input: 5x5.
            nn.Conv2d(128, 84, kernel_size=3, padding=0),
            nn.BatchNorm2d(84) if use_bn else nn.Identity(),
            Swish(),# Output: 3x3          
            # Input: 3x3. Output: 1x1 
            nn.Conv2d(84, 10, kernel_size=3, padding=0),
            nn.Flatten(),
            nn.LogSoftmax(dim=1)
        )

    def forward(self, x):
        return self.net(x)

# 3. Training and Evaluation Functions
def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    correct, total = 0, 0
    for data, target in loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target) 
        loss.backward()
        optimizer.step()
        
        pred = output.argmax(dim=1, keepdim=True)
        correct += pred.eq(target.view_as(pred)).sum().item()
        total += target.size(0)
    return correct / total

def eval_epoch(model, loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total += target.size(0)
    return correct / total

# 4. Main Experiment Setup
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}\n")
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)

    model_with_bn = FCN_LeNet(use_bn=True)
    fcn_params = sum(p.numel() for p in model_with_bn.parameters() if p.requires_grad)
    original_lenet_params = 61706
    print("-" * 30)
    print("PARAMETER COMPARISON")
    print("-" * 30)
    print(f"Original LeNet-5 Parameters : {original_lenet_params:,}")
    print(f"Modified FCN Parameters     : {fcn_params:,}")
    print(f"Difference                  : {original_lenet_params - fcn_params:,} parameters\n")

    epochs = 5
    criterion = nn.NLLLoss() 
    results = {}
    for use_bn in [True, False]:
        config_name = "With Batch Norm" if use_bn else "Without Batch Norm"
        print(f"--- Training {config_name} ---")

        model = FCN_LeNet(use_bn=use_bn).to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        train_acc_history, val_acc_history = [], []
        
        for epoch in range(epochs):
            train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
            val_acc = eval_epoch(model, test_loader, device)
            
            train_acc_history.append(train_acc)
            val_acc_history.append(val_acc)
            print(f"Epoch {epoch+1}/{epochs} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")
            
        results[config_name] = {'train': train_acc_history, 'val': val_acc_history}
        print()

    # plots
    plt.figure(figsize=(10, 5))
    
    plt.plot(range(1, epochs+1), results["With Batch Norm"]['train'], 'b-', label='Train (With BN)')
    plt.plot(range(1, epochs+1), results["With Batch Norm"]['val'], 'b--', label='Val (With BN)')
    
    plt.plot(range(1, epochs+1), results["Without Batch Norm"]['train'], 'r-', label='Train (No BN)')
    plt.plot(range(1, epochs+1), results["Without Batch Norm"]['val'], 'r--', label='Val (No BN)')
    
    plt.title('Training and Validation Accuracy: With vs Without Batch Norm')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    plt.savefig('accuracy_comparison.png')
    plt.show()

if __name__ == '__main__':
    main()