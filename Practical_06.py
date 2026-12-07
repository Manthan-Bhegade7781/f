
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# 1. Create text dataset
text = "deep learning with recurrent neural networks and long short term memory networks " * 10

chars = sorted(set(text))

c2i = {c: i for i, c in enumerate(chars)}
i2c = {i: c for i, c in enumerate(chars)}

vocab = len(chars)
seq = 25

# Create input and target sequences
X = torch.tensor([
    [c2i[c] for c in text[i:i+seq]]
    for i in range(len(text)-seq)
])

Y = torch.tensor([
    [c2i[c] for c in text[i+1:i+seq+1]]
    for i in range(len(text)-seq)
])

# 2. Create RNN and LSTM model
class Model(nn.Module):

    def __init__(self, name):
        super().__init__()

        self.emb = nn.Embedding(vocab, 32)

        if name == "RNN":
            self.rnn = nn.RNN(32, 64, batch_first=True)
        else:
            self.rnn = nn.LSTM(32, 64, batch_first=True)

        self.fc = nn.Linear(64, vocab)

    def forward(self, x):
        x = self.emb(x)
        out, _ = self.rnn(x)
        return self.fc(out)

# 3. Training function
def train(model):

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    losses = []
    model.train()

    for epoch in range(150):

        optimizer.zero_grad()

        output = model(X)

        loss = criterion(output.transpose(1, 2), Y)

        loss.backward()
        optimizer.step()

        losses.append(loss.item())

        if (epoch+1) % 30 == 0:
            print("Epoch:", epoch+1,
                  "Loss:", round(loss.item(), 4))

    return losses

# 4. Text generation function
def generate(model):

    model.eval()
    result = "deep "

    with torch.no_grad():

        for i in range(50):

            inp = torch.tensor([
                [c2i[c] for c in result[-seq:]]
            ])

            output = model(inp)
            nxt = output[0, -1].argmax().item()

            result += i2c[nxt]

    return result

# 5. Train and compare both models
for name in ["RNN", "LSTM"]:

    torch.manual_seed(42)

    print("\nTraining", name)

    model = Model(name)
    losses = train(model)

    print(name, "Output:", generate(model))

    plt.plot(range(1, 151), losses, label=name)

# 6. Display loss comparison
plt.title("RNN vs LSTM")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid()
plt.show()
