
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
import matplotlib.pyplot as plt

# 1. Load CIFAR-10 dataset
transform = T.Compose([
    T.ToTensor(),
    T.Normalize((0.5,)*3, (0.5,)*3)
])

train = torchvision.datasets.CIFAR10(
    "./data", train=True, download=True, transform=transform
)

test = torchvision.datasets.CIFAR10(
    "./data", train=False, download=True, transform=transform
)

# Smaller dataset for fast execution
train = torch.utils.data.Subset(train, range(10000))
test = torch.utils.data.Subset(test, range(2000))

train_loader = torch.utils.data.DataLoader(
    train, batch_size=64, shuffle=True
)

test_loader = torch.utils.data.DataLoader(
    test, batch_size=64
)

device = "cuda" if torch.cuda.is_available() else "cpu"

# 2. Create configurable CNN
def CNN(bn=False, dropout=False):

    return nn.Sequential(

        nn.Conv2d(3, 32, 3, padding=1),

        nn.BatchNorm2d(32) if bn else nn.Identity(),

        nn.ReLU(),
        nn.MaxPool2d(2, 2),
        nn.Flatten(),

        nn.Linear(8192, 128),

        nn.BatchNorm1d(128) if bn else nn.Identity(),

        nn.ReLU(),

        nn.Dropout(0.5) if dropout else nn.Identity(),

        nn.Linear(128, 10)
    ).to(device)

# 3. Training and evaluation function
def train_model(model):

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    losses, train_acc, val_acc = [], [], []

    for epoch in range(5):

        model.train()
        total_loss = 0
        correct = 0

        for X, y in train_loader:

            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()

            output = model(X)
            loss = criterion(output, y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(y)
            correct += (output.argmax(1) == y).sum().item()

        losses.append(total_loss / len(train))
        train_acc.append(100 * correct / len(train))

        # Evaluation
        model.eval()
        correct = 0

        with torch.no_grad():
            for X, y in test_loader:

                X, y = X.to(device), y.to(device)

                pred = model(X).argmax(1)
                correct += (pred == y).sum().item()

        accuracy = 100 * correct / len(test)
        val_acc.append(accuracy)

        print("Epoch:", epoch+1,
              "Loss:", round(losses[-1], 4),
              "Train Acc:", round(train_acc[-1], 2),
              "Val Acc:", round(accuracy, 2))

    return losses, train_acc, val_acc

# 4. Four experiments
experiments = {
    "Base": (False, False),
    "BN": (True, False),
    "Dropout": (False, True),
    "BN + Dropout": (True, True)
}

results = {}

for name, (bn, dropout) in experiments.items():

    print("\nTraining:", name)

    torch.manual_seed(42)

    model = CNN(bn, dropout)
    results[name] = train_model(model)

# 5. Plot training loss
plt.figure()

for name, (loss, tr, val) in results.items():
    plt.plot(range(1, 6), loss, label=name)

plt.title("Training Loss Comparison")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()

# 6. Plot validation accuracy
plt.figure()

for name, (loss, tr, val) in results.items():
    plt.plot(range(1, 6), val, label=name)

plt.title("Validation Accuracy Comparison")
plt.xlabel("Epochs")
plt.ylabel("Accuracy (%)")
plt.legend()

# 7. Compare training and validation accuracy
plt.figure(figsize=(10, 7))

for i, (name, (loss, tr, val)) in enumerate(results.items()):

    plt.subplot(2, 2, i+1)
    plt.plot(range(1, 6), tr, label="Training")
    plt.plot(range(1, 6), val, label="Validation")
    plt.title(name)
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy (%)")
    plt.legend()

plt.tight_layout()
plt.show()
