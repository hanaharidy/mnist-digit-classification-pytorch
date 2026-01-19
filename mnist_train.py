import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam
import torchvision
import torchvision.transforms.v2 as transforms

# -------------------------
# Device
# -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------
# Data
# -------------------------
transform = transforms.Compose([
    transforms.ToTensor()
])

train_set = torchvision.datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

valid_set = torchvision.datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

batch_size = 32
train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
valid_loader = DataLoader(valid_set, batch_size=batch_size)

# -------------------------
# Model
# -------------------------
input_size = 28 * 28
n_classes = 10

model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(input_size, 512),
    nn.ReLU(),
    nn.Linear(512, 512),
    nn.ReLU(),
    nn.Linear(512, n_classes)
).to(device)

# -------------------------
# Loss & Optimizer
# -------------------------
criterion = nn.CrossEntropyLoss()
optimizer = Adam(model.parameters(), lr=1e-3)

# -------------------------
# Train / Validate
# -------------------------
def train_epoch(model, loader):
    model.train()
    total_loss, correct = 0, 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        correct += (output.argmax(1) == y).sum().item()

    accuracy = correct / len(loader.dataset)
    return total_loss, accuracy


def validate_epoch(model, loader):
    model.eval()
    total_loss, correct = 0, 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            output = model(x)
            loss = criterion(output, y)

            total_loss += loss.item()
            correct += (output.argmax(1) == y).sum().item()

    accuracy = correct / len(loader.dataset)
    return total_loss, accuracy

# -------------------------
# Training Loop
# -------------------------
epochs = 5

for epoch in range(epochs):
    train_loss, train_acc = train_epoch(model, train_loader)
    val_loss, val_acc = validate_epoch(model, valid_loader)

    print(
        f"Epoch {epoch+1}/{epochs} | "
        f"Train Acc: {train_acc:.4f} | "
        f"Valid Acc: {val_acc:.4f}"
    )

# -------------------------
# Single Prediction Example
# -------------------------
x_sample, y_sample = valid_set[0]
x_sample = x_sample.unsqueeze(0).to(device)

prediction = model(x_sample).argmax(dim=1).item()
print(f"Prediction: {prediction} | Ground Truth: {y_sample}")
