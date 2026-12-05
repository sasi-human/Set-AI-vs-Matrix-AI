import time
import numpy as np
import torch
import torch.nn as nn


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
        weighted_h = h * elements[:, 2:3]
        out_sets = torch.zeros((num_sets, h.size(1)), dtype=h.dtype)
        out_sets = out_sets.index_add(0, batch_set_ids, weighted_h)
        return self.f_net(out_sets).squeeze(-1)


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


if __name__ == "__main__":
    t_data = np.load("tensor_dataset.npz")
    X_test_pad = torch.from_numpy(t_data["X_test_pad"])
    X_test_img = torch.from_numpy(t_data["X_test_img"]).unsqueeze(1)
    y_test = torch.from_numpy(t_data["y_test"]).float()

    s_data = np.load("set_dataset.npz")
    te_el = torch.from_numpy(s_data["test_elements"])
    te_ids = torch.from_numpy(s_data["test_set_ids"])

    set_ai = ParticleFlowSetNet()
    set_ai.load_state_dict(torch.load("set_ai.pt", map_location="cpu", weights_only=True))
    set_ai.eval()

    mat2set_ai = CanonicalMatrixToSetNet(max_particles=X_test_pad.shape[1])
    mat2set_ai.load_state_dict(torch.load("matrix_to_set.pt", map_location="cpu", weights_only=True))
    mat2set_ai.eval()

    raw_mlp = TensorPaddedMLP(max_particles=X_test_pad.shape[1])
    raw_mlp.load_state_dict(torch.load("tensor_mlp.pt", map_location="cpu", weights_only=True))
    raw_mlp.eval()

    cnn_ai = TensorJetImageCNN()
    cnn_ai.load_state_dict(torch.load("tensor_cnn.pt", map_location="cpu", weights_only=True))
    cnn_ai.eval()

    with torch.no_grad():
        # 1. Clean Test Accuracy & Inference Latency (20,000 Jets)
        t0 = time.perf_counter()
        p_set = torch.sigmoid(set_ai(te_el, te_ids, len(y_test)))
        t_set = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        p_m2s = torch.sigmoid(mat2set_ai(X_test_pad))
        t_m2s = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        p_mlp = torch.sigmoid(raw_mlp(X_test_pad))
        t_mlp = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        p_cnn = torch.cat([torch.sigmoid(cnn_ai(X_test_img[i : i + 512])) for i in range(0, len(X_test_img), 512)])
        t_cnn = (time.perf_counter() - t0) * 1000

        print("=== 1. TEST ACCURACY & INFERENCE LATENCY (20,000 JETS) ===")
        print(f"Native Set AI:          {((p_set > 0.5) == y_test).float().mean()*100:.2f}%  |  {t_set:7.1f} ms")
        print(f"Matrix-to-Set (Sorted): {((p_m2s > 0.5) == y_test).float().mean()*100:.2f}%  |  {t_m2s:7.1f} ms")
        print(f"Raw Matrix MLP:         {((p_mlp > 0.5) == y_test).float().mean()*100:.2f}%  |  {t_mlp:7.1f} ms")
        print(f"Raw Tensor 2D CNN:      {((p_cnn > 0.5) == y_test).float().mean()*100:.2f}%  |  {t_cnn:7.1f} ms")

        # 2. Permutation Invariance (Shuffle particle order)
        N_sub = 1000
        X_sub = X_test_pad[:N_sub].clone()
        X_shuf = X_sub.clone()
        for i in range(N_sub):
            n_real = int((X_sub[i, :, 2] > 0).sum().item())
            if n_real > 1:
                X_shuf[i, :n_real] = X_sub[i, torch.randperm(n_real)]

        mask_shuf = X_shuf[:, :, 2] > 0
        diff_set = (torch.sigmoid(set_ai(X_shuf[mask_shuf], torch.repeat_interleave(torch.arange(N_sub), mask_shuf.sum(1)), N_sub)) - p_set[:N_sub]).abs().max().item()
        diff_m2s = (torch.sigmoid(mat2set_ai(X_shuf)) - p_m2s[:N_sub]).abs().max().item()
        diff_mlp = (torch.sigmoid(raw_mlp(X_shuf)) - p_mlp[:N_sub]).abs().max().item()

        print("\n=== 2. PERMUTATION INVARIANCE (Max Probability Shift on Shuffle) ===")
        print(f"Native Set AI:          {diff_set:.8f}")
        print(f"Matrix-to-Set (Sorted): {diff_m2s:.8f}")
        print(f"Raw Matrix MLP:         {diff_mlp:.8f}")

        # 3. Collinear Particle Splitting (Physics IRC Safety)
        valid_jets = torch.where((X_test_pad[:, :, 2] > 0).sum(dim=1) < 149)[0][:500]
        X_orig = X_test_pad[valid_jets].clone()
        X_split = X_orig.clone()

        for idx in range(len(valid_jets)):
            n_real = int((X_orig[idx, :, 2] > 0).sum().item())
            top_p = torch.argmax(X_orig[idx, :n_real, 2]).item()
            X_split[idx, top_p, 2] *= 0.5
            X_split[idx, n_real] = X_split[idx, top_p]

        mask_o = X_orig[:, :, 2] > 0
        p_set_o = torch.sigmoid(set_ai(X_orig[mask_o], torch.repeat_interleave(torch.arange(len(valid_jets)), mask_o.sum(1)), len(valid_jets)))
        mask_s = X_split[:, :, 2] > 0
        p_set_s = torch.sigmoid(set_ai(X_split[mask_s], torch.repeat_interleave(torch.arange(len(valid_jets)), mask_s.sum(1)), len(valid_jets)))

        print("\n=== 3. COLLINEAR SPLITTING PHYSICS TEST (Mean Probability Drift) ===")
        print(f"Native Set AI:          {(p_set_s - p_set_o).abs().mean().item():.8f}")
        print(f"Matrix-to-Set (Sorted): {(torch.sigmoid(mat2set_ai(X_split)) - torch.sigmoid(mat2set_ai(X_orig))).abs().mean().item():.8f}")
        print(f"Raw Matrix MLP:         {(torch.sigmoid(raw_mlp(X_split)) - torch.sigmoid(raw_mlp(X_orig))).abs().mean().item():.8f}")
