import time
import tracemalloc
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

data = np.load("tensor_dataset.npz")
X_train_pad = torch.from_numpy(data["X_train_pad"])
X_train_img = torch.from_numpy(data["X_train_img"]).unsqueeze(1)
y_train = torch.from_numpy(data["y_train"]).float()

X_test_pad = torch.from_numpy(data["X_test_pad"])
X_test_img = torch.from_numpy(data["X_test_img"]).unsqueeze(1)
y_test = torch.from_numpy(data["y_test"]).float()


class TensorPaddedMLP(nn.Module):
    def __init__(self, max_particles=150):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(max_particles * 3, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class TensorJetImageCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(32 * 4 * 4, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_model(model, X_tr, X_te, name, save_path, epochs=12, lr=1e-3):
    model = model.to(device)
    print(f"\n--- Training {name} (Params: {sum(p.numel() for p in model.parameters()):,}) ---")
    train_loader = DataLoader(TensorDataset(X_tr, y_train), batch_size=256, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_te, y_test), batch_size=512, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.BCEWithLogitsLoss()

    tracemalloc.start()
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(by)

        scheduler.step()

        model.eval()
        correct = 0
        with torch.no_grad():
            for bx, by in test_loader:
                bx, by = bx.to(device), by.to(device)
                preds = (torch.sigmoid(model(bx)) > 0.5).float()
                correct += (preds == by).sum().item()

        acc = correct / len(y_test) * 100
        print(f"Epoch {epoch:02d} | Loss: {total_loss / len(y_train):.4f} | Test Acc: {acc:.2f}%", flush=True)

    elapsed = time.perf_counter() - t0
    _, peak_ram = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    torch.save(model.cpu().state_dict(), save_path)
    print(f"[{name} Summary] Total Time: {elapsed:.1f}s | Peak Python RAM: {peak_ram / 1e6:.1f} MB")


if __name__ == "__main__":
    train_model(TensorPaddedMLP(max_particles=X_train_pad.shape[1]), X_train_pad, X_test_pad, "Tensor Padded MLP", "tensor_mlp.pt")
    train_model(TensorJetImageCNN(), X_train_img, X_test_img, "Tensor 2D Image CNN", "tensor_cnn.pt")
