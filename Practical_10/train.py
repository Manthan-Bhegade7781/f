
import torch
import torch.nn as nn
import torchvision as tv

# 1. Load pretrained model
weights = tv.models.ResNet18_Weights.DEFAULT
model = tv.models.resnet18(weights=weights)

# 2. Freeze pretrained parameters
for p in model.parameters():
    p.requires_grad = False

# Replace output layer
model.fc = nn.Linear(model.fc.in_features, 2)

# Fine-tune the last residual block
for p in model.layer4.parameters():
    p.requires_grad = True

# 3. Load dataset
data = tv.datasets.CIFAR10(
    "./data", train=True, download=True,
    transform=weights.transforms()
)

# Select 50 cat and 50 dog images
cats = [i for i, y in enumerate(data.targets) if y == 3][:50]
dogs = [i for i, y in enumerate(data.targets) if y == 5][:50]

data = torch.utils.data.Subset(data, cats + dogs)

loader = torch.utils.data.DataLoader(
    data, batch_size=16, shuffle=True
)

# 4. Loss and optimizer
criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=0.0001
)

# 5. Train model
for epoch in range(2):

    model.eval()
    model.layer4.train()

    total_loss = 0

    for X, y in loader:

        # Cat: 3 becomes 0
        # Dog: 5 becomes 1
        y = (y == 5).long()

        optimizer.zero_grad()

        output = model(X)
        loss = criterion(output, y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print("Epoch:", epoch+1,
          "Loss:", total_loss / len(loader))

# 6. Export model
model.eval()

example = torch.randn(1, 3, 224, 224)

traced = torch.jit.trace(model, example)
traced.save("model.pt")

print("Model saved successfully!")
