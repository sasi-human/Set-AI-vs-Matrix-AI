import time
import tracemalloc
import numpy as np
import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

data = np.load("set_dataset.npz")
tr_el = torch.from_numpy(data["train_elements"]).to(device)
tr_ids = torch.from_numpy(data["train_set_ids"]).to(device)
y_train = torch.from_numpy(data["y_train"]).float().to(device)

te_el = torch.from_numpy(data["test_elements"]).to(device)
te_ids = torch.from_numpy(data["test_set_ids"]).to(device)
y_test = torch.from_numpy(data["y_test"]).float().to(device)


class ParticleFlowSetNet(nn.Module):
    def __init__(self, in_dim=3, hidden_dim=128):
        super().__init__()
        self.phi = nn.Sequential(
            nn.Linear(in_dim, 64), nn.ReLU(),
            nn.Linear(64, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        self.f_net = nn.Sequential(
            nn.Linear(hidden_dim, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, elements, batch_set_ids, num_sets):
        h = self.phi(elements)
        weighted_h = h * elements[:, 2:3]  # pT weighting
        out_sets = torch.zeros((num_sets, h.size(1)), dtype=h.dtype, device=h.device)
        out_sets = out_sets.index_add(0, batch_set_ids, weighted_h)
        return self.f_net(out_sets).squeeze(-1)


model = ParticleFlowSetNet().to(device)
print(f"Native Set AI Parameters: {sum(p.numel() for p in model.parameters()):,}")

optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
criterion = nn.BCEWithLogitsLoss()

# Pre-compute slice boundaries for fast ragged batching
tr_counts = torch.bincount(tr_ids, minlength=len(y_train))
tr_offsets = torch.cat([torch.zeros(1, dtype=torch.long, device=device), tr_counts.cumsum(0)])

tracemalloc.start()
t0 = time.perf_counter()
BATCH_SIZE = 512

for epoch in range(1, 13):
    model.train()
    perm = torch.randperm(len(y_train), device=device)
    total_loss = 0.0

    for start in range(0, len(y_train), BATCH_SIZE):
        batch_jets = perm[start : start + BATCH_SIZE]
        # Gather ragged particle slices for batch_jets
        slices = [tr_el[tr_offsets[j] : tr_offsets[j + 1]] for j in batch_jets]
        b_el = torch.cat(slices, dim=0)
        b_ids = torch.repeat_interleave(
            torch.arange(len(batch_jets), device=device),
            tr_counts[batch_jets],
        )
        by = y_train[batch_jets]

        optimizer.zero_grad()
        loss = criterion(model(b_el, b_ids, len(batch_jets)), by)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(by)

    model.eval()
    with torch.no_grad():
        preds = (torch.sigmoid(model(te_el, te_ids, len(y_test))) > 0.5).float()
        acc = (preds == y_test).float().mean().item() * 100

    print(f"Epoch {epoch:02d} | Loss: {total_loss / len(y_train):.4f} | Test Acc: {acc:.2f}%", flush=True)

elapsed = time.perf_counter() - t0
_, peak_ram = tracemalloc.get_traced_memory()
tracemalloc.stop()

torch.save(model.cpu().state_dict(), "set_ai.pt")
print(f"\n[Native Set AI Summary] Time: {elapsed:.1f}s | Peak Python RAM: {peak_ram / 1e6:.1f} MB")
