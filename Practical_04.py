
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
import matplotlib.pyplot as plt

# 1. Load CIFAR-10 dataset
transform = T.Compose([
    T.ToTensor(),
    T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

train = torchvision.datasets.CIFAR10(
    "./data", train=True, download=True, transform=transform
)

test = torchvision.datasets.CIFAR10(
    "./data", train=False, download=True, transform=transform
)

# Optional: Uncomment for faster practice
# train = torch.utils.data.Subset(train, range(10000))
# test = torch.utils.data.Subset(test, range(2000))

train_loader = torch.utils.data.DataLoader(
    train, batch_size=64, shuffle=True
)

test_loader = torch.utils.data.DataLoader(
    test, batch_size=64
)

# 2. Build CNN model
model = nn.Sequential(
    nn.Conv2d(3, 16, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2, 2),
    nn.Flatten(),
    nn.Linear(4096, 128),
    nn.ReLU(),
    nn.Linear(128, 10)
)

# 3. Loss function and optimizer
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

train_loss = []
val_acc = []

# 4. Training
for epoch in range(5):

    model.train()
    total_loss = 0

    for X, y in train_loader:

        X, y = X.to(device), y.to(device)

        optimizer.zero_grad()

        output = model(X)
        loss = criterion(output, y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(y)

    train_loss.append(total_loss / len(train))

    # 5. Evaluation
    model.eval()
    correct = 0

    with torch.no_grad():
        for X, y in test_loader:

            X, y = X.to(device), y.to(device)

            pred = model(X).argmax(dim=1)
            correct += (pred == y).sum().item()

    accuracy = 100 * correct / len(test)
    val_acc.append(accuracy)

    print(f"Epoch {epoch+1}/5")
    print("Training Loss:", round(train_loss[-1], 4))
    print("Validation Accuracy:", round(accuracy, 2), "%")

# 6. Plot training loss
plt.figure()
plt.plot(range(1, 6), train_loss, "g-o")
plt.title("Training Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")

# 7. Plot validation accuracy
plt.figure()
plt.plot(range(1, 6), val_acc, "b-o")
plt.title("Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy (%)")

plt.show()
