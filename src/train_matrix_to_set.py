import time
import tracemalloc
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

data = np.load("tensor_dataset.npz")
X_train_pad = torch.from_numpy(data["X_train_pad"])
y_train = torch.from_numpy(data["y_train"]).float()
X_test_pad = torch.from_numpy(data["X_test_pad"])
y_test = torch.from_numpy(data["y_test"]).float()


class CanonicalMatrixToSetNet(nn.Module):
    def __init__(self, max_particles=150):
        super().__init__()
        self.matrix_mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(max_particles * 3, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 1),
        )

    def forward(self, x_padded):
        pt = x_padded[:, :, 2]
        sort_idx = torch.argsort(pt, dim=1, descending=True)
        x_canonical = torch.gather(x_padded, 1, sort_idx.unsqueeze(-1).expand_as(x_padded))
        return self.matrix_mlp(x_canonical).squeeze(-1)


model = CanonicalMatrixToSetNet(max_particles=X_train_pad.shape[1]).to(device)
print(f"Matrix-to-Set Parameters: {sum(p.numel() for p in model.parameters()):,}")

train_loader = DataLoader(TensorDataset(X_train_pad, y_train), batch_size=256, shuffle=True)
test_loader = DataLoader(TensorDataset(X_test_pad, y_test), batch_size=512, shuffle=False)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
criterion = nn.BCEWithLogitsLoss()

tracemalloc.start()
t0 = time.perf_counter()

for epoch in range(1, 11):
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

torch.save(model.cpu().state_dict(), "matrix_to_set.pt")
print(f"\n[Matrix-to-Set Summary] Time: {elapsed:.1f}s | Peak Python RAM: {peak_ram / 1e6:.1f} MB")
