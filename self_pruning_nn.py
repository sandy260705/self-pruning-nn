import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import os
import shutil

# =========================
# DEVICE CONFIG
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# =========================
# FIX CORRUPTED DATASET
# =========================
def clean_dataset():
    if os.path.exists("./data"):
        print("Cleaning corrupted dataset...")
        shutil.rmtree("./data")


# =========================
# PRUNABLE LINEAR LAYER
# =========================
class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()

        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.01)
        self.bias = nn.Parameter(torch.zeros(out_features))

        self.gate_scores = nn.Parameter(torch.randn(out_features, in_features))

    def forward(self, x):
        gates = torch.sigmoid(self.gate_scores)
        pruned_weights = self.weight * gates
        return F.linear(x, pruned_weights, self.bias)


# =========================
# MODEL
# =========================
class PrunableNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.fc1 = PrunableLinear(32 * 32 * 3, 512)
        self.fc2 = PrunableLinear(512, 256)
        self.fc3 = PrunableLinear(256, 10)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


# =========================
# SPARSITY LOSS
# =========================
def sparsity_loss(model):
    loss = 0
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores)
            loss += torch.sum(gates)
    return loss


# =========================
# DATA LOADING
# =========================
def get_data():
    transform = transforms.Compose([
        transforms.ToTensor()
    ])

    try:
        trainset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
        testset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    except:
        print("Dataset corrupted. Re-downloading...")
        clean_dataset()
        trainset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
        testset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)

    trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True)
    testloader = torch.utils.data.DataLoader(testset, batch_size=64, shuffle=False)

    return trainloader, testloader


# =========================
# TRAIN
# =========================
def train_model(lambda_val, trainloader):
    model = PrunableNN().to(device)

    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(10):
        model.train()
        total_loss = 0

        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss_class = criterion(outputs, labels)
            loss_sparse = sparsity_loss(model)

            loss = loss_class + lambda_val * loss_sparse

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"[Lambda={lambda_val}] Epoch {epoch+1}, Loss: {total_loss:.4f}")

    return model


# =========================
# TEST ACCURACY
# =========================
def test_accuracy(model, testloader):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return 100 * correct / total


# =========================
# SPARSITY
# =========================
def calculate_sparsity(model):
    total = 0
    zero = 0

    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores)

            total += gates.numel()
            zero += torch.sum(gates < 1e-2).item()

    return 100 * zero / total


# =========================
# PLOT
# =========================
def plot_gates(model):
    all_gates = []

    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores).detach().cpu().numpy().flatten()
            all_gates.extend(gates)

    plt.hist(all_gates, bins=50)
    plt.title("Gate Value Distribution")
    plt.savefig("gate_distribution.png")
    plt.show()


# =========================
# MAIN
# =========================
def main():
    trainloader, testloader = get_data()

    lambda_values = [0.0001, 0.001, 0.01]
    results = []

    for lam in lambda_values:
        print("\n==============================")
        print(f"Training with lambda = {lam}")

        model = train_model(lam, trainloader)

        acc = test_accuracy(model, testloader)
        sparsity = calculate_sparsity(model)

        results.append((lam, acc, sparsity))

        print(f"Lambda: {lam} | Accuracy: {acc:.2f}% | Sparsity: {sparsity:.2f}%")

    plot_gates(model)

    print("\n===== FINAL RESULTS =====")
    for lam, acc, sp in results:
        print(f"Lambda: {lam}, Accuracy: {acc:.2f}%, Sparsity: {sp:.2f}%")


if __name__ == "__main__":
    main()