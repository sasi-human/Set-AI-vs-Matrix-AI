import os
import urllib.request
import h5py
import numpy as np

# Download CERN Top Quark Tagging Reference Dataset (test/val split ~100k jets)
DATA_URL = "https://zenodo.org/record/2603256/files/test.h5"
H5_FILE = "top_tagging_100k.hdf5"

if not os.path.exists(H5_FILE):
    print("Downloading CERN Top Quark Tagging dataset...")
    urllib.request.urlretrieve(DATA_URL, H5_FILE)
    print("Download complete!")

with h5py.File(H5_FILE, "r") as f:
    table = f["table"]["table"][:100_000]

MAX_PARTICLES = 150
N = len(table)

X_pad = np.zeros((N, MAX_PARTICLES, 3), dtype=np.float32)
X_img = np.zeros((N, 32, 32), dtype=np.float32)
y = np.zeros(N, dtype=np.float32)

set_elements = []
set_ids = []

rng = np.random.default_rng(42)

for i in range(N):
    row = table[i]
    # Columns: E, px, py, pz for up to 200 particles
    four_vecs = row[1].reshape(200, 4)[:MAX_PARTICLES]
    y[i] = float(row[2])

    px, py, pz = four_vecs[:, 1], four_vecs[:, 2], four_vecs[:, 3]
    pt = np.sqrt(px**2 + py**2)
    mask = pt > 1e-4

    px, py, pz, pt = px[mask], py[mask], pz[mask], pt[mask]
    if len(pt) == 0:
        continue

    # Compute pseudorapidity (eta) and azimuthal angle (phi)
    p_mag = np.sqrt(px**2 + py**2 + pz**2)
    eta = 0.5 * np.log(np.clip((p_mag + pz) / (p_mag - pz + 1e-8), 1e-8, 1e8))
    phi = np.arctan2(py, px)

    # Center jet on pT-weighted centroid and normalize pT
    pt_sum = pt.sum()
    eta_c = eta - np.sum(pt * eta) / pt_sum
    dphi = (
