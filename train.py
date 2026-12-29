import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

EPOCHS = 10
BATCH_SIZE = 128
LR = 1e-3
IMG_SIZE = 32
SEED = 42


def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class TrafficNet(nn.Module):
    def __init__(self, n_classes=43):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32), conv_block(32, 64), conv_block(64, 128)
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train() if training else model.eval()
    total_loss, correct, count = 0.0, 0, 0

    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            count += x.size(0)

    return total_loss / count, correct / count


def main():
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    norm = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
        transforms.ToTensor(),
        norm,
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        norm,
    ])

    train_full = datasets.GTSRB("data", split="train", transform=train_tf, download=True)
    val_full = datasets.GTSRB("data", split="train", transform=eval_tf, download=True)
    test_ds = datasets.GTSRB("data", split="test", transform=eval_tf, download=True)

    n = len(train_full)
    g = torch.Generator().manual_seed(SEED)
    idx = torch.randperm(n, generator=g).tolist()
    cut = int(0.9 * n)
    train_ds, val_ds = Subset(train_full, idx[:cut]), Subset(val_full, idx[cut:])
    print(f"train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")

    train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, BATCH_SIZE, num_workers=2)
    test_loader = DataLoader(test_ds, BATCH_SIZE, num_workers=2)

    model = TrafficNet().to(device)
    print("Parameters:", sum(p.numel() for p in model.parameters()))
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val = 0.0
    os.makedirs("assets", exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, device)
        for k, v in zip(hist, (tr_loss, va_loss, tr_acc, va_acc)):
            hist[k].append(v)
        print(f"Epoch {epoch:2d}/{EPOCHS} | train loss {tr_loss:.4f} acc {tr_acc:.4f} "
              f"| val loss {va_loss:.4f} acc {va_acc:.4f}")

        if va_acc > best_val:
            best_val = va_acc
            torch.save(model.state_dict(), "best_model.pt")

    model.load_state_dict(torch.load("best_model.pt", map_location=device))
    te_loss, te_acc = run_epoch(model, test_loader, criterion, device)
    print(f"\nTEST accuracy: {te_acc * 100:.2f}%  (loss {te_loss:.4f})")

    epochs = range(1, EPOCHS + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(epochs, hist["train_loss"], label="Train")
    ax[0].plot(epochs, hist["val_loss"], label="Validation")
    ax[0].set(title="Loss", xlabel="Epoch", ylabel="Cross-entropy")
    ax[0].legend()
    ax[1].plot(epochs, hist["train_acc"], label="Train")
    ax[1].plot(epochs, hist["val_acc"], label="Validation")
    ax[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")
    ax[1].legend()
    plt.tight_layout()
    plt.savefig("assets/loss_curves.png", dpi=150)
    print("Saved assets/loss_curves.png")


if __name__ == "__main__":
    main()