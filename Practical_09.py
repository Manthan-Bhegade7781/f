
import torch
import torch.nn as nn
import torchvision as tv
import torchvision.transforms as T
import matplotlib.pyplot as plt

# 1. Load MNIST
data = tv.datasets.MNIST(
    "./data", download=True,
    transform=T.Compose([
        T.ToTensor(),
        T.Normalize((0.5,), (0.5,))
    ])
)

# Smaller dataset for fast execution
data = torch.utils.data.Subset(data, range(5000))

loader = torch.utils.data.DataLoader(
    data, batch_size=128, shuffle=True
)

device = "cuda" if torch.cuda.is_available() else "cpu"

# 2. Generator
G = nn.Sequential(
    nn.ConvTranspose2d(100, 128, 7),
    nn.BatchNorm2d(128),
    nn.ReLU(),

    nn.ConvTranspose2d(128, 64, 4, 2, 1),
    nn.BatchNorm2d(64),
    nn.ReLU(),

    nn.ConvTranspose2d(64, 1, 4, 2, 1),
    nn.Tanh()
).to(device)

# 3. Discriminator
D = nn.Sequential(
    nn.Conv2d(1, 64, 4, 2, 1),
    nn.LeakyReLU(0.2),

    nn.Conv2d(64, 128, 4, 2, 1),
    nn.BatchNorm2d(128),
    nn.LeakyReLU(0.2),

    nn.Conv2d(128, 1, 7),
    nn.Sigmoid(),
    nn.Flatten()
).to(device)

# 4. Loss and optimizers
criterion = nn.BCELoss()

optG = torch.optim.Adam(
    G.parameters(), lr=0.0002, betas=(0.5, 0.999)
)

optD = torch.optim.Adam(
    D.parameters(), lr=0.0002, betas=(0.5, 0.999)
)

g_losses = []
d_losses = []
samples = []

epochs = 5

fixed_z = torch.randn(16, 100, 1, 1, device=device)

# 5. Training
for epoch in range(epochs):

    G.train()
    D.train()

    totalG = 0
    totalD = 0

    for X, _ in loader:

        X = X.to(device)
        b = len(X)

        real = torch.ones(b, 1, device=device)
        fake = torch.zeros(b, 1, device=device)

        z = torch.randn(b, 100, 1, 1, device=device)
        images = G(z)

        # Train discriminator
        lossD = criterion(D(X), real) + \
                criterion(D(images.detach()), fake)

        optD.zero_grad()
        lossD.backward()
        optD.step()

        # Train generator
        lossG = criterion(D(images), real)

        optG.zero_grad()
        lossG.backward()
        optG.step()

        totalG += lossG.item()
        totalD += lossD.item()

    g_losses.append(totalG / len(loader))
    d_losses.append(totalD / len(loader))

    print("Epoch:", epoch+1,
          "G Loss:", round(g_losses[-1], 4),
          "D Loss:", round(d_losses[-1], 4))

    # Save generated images after every epoch
    G.eval()

    with torch.no_grad():
        samples.append(G(fixed_z).cpu())

# 6. Plot losses
plt.figure()

plt.plot(range(1, epochs+1), g_losses, label="Generator")
plt.plot(range(1, epochs+1), d_losses, label="Discriminator")

plt.title("DCGAN Loss Comparison")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()

# 7. Display generated images over epochs
plt.figure(figsize=(3*epochs, 3))

for i in range(epochs):

    grid = tv.utils.make_grid(
        samples[i], nrow=4,
        normalize=True, value_range=(-1, 1)
    )

    plt.subplot(1, epochs, i+1)
    plt.imshow(grid.permute(1, 2, 0))
    plt.title("Epoch " + str(i+1))
    plt.axis("off")

plt.tight_layout()
plt.show()
