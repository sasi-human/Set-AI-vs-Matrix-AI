# Set AI vs. Matrix AI: Physics Symmetries in LHC Jet Tagging

A controlled benchmark comparing **Native Set AI**, **Canonical Matrix-to-Set AI**, and **Standard Tensor Baselines** on Large Hadron Collider (LHC) top-quark vs. QCD jet classification under a matched ~21k–33k parameter budget.

## Key Findings

| Architecture | Params | Test Accuracy | 20k-Jet Latency | Shuffle Drift (Permutation) | Collinear Split Drift (IRC Safety) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Native Set AI** (`ParticleFlowSetNet`) | 33,409 | **83.65%** | 2,441.2 ms | `0.00000018` | **`0.0228`** (4.1x steadier) |
| **Matrix-to-Set** (`CanonicalSortedMLP`) | 33,345 | **85.25%** | **87.3 ms** | `0.00000001` | `0.0929` (Fragile to splits) |
| **Raw Tensor 2D CNN** (`32x32` grid) | 21,443 | **84.94%** | 5,057.6 ms | `0.00000000` | Grid-dependent |
| **Raw Matrix MLP** (Unsorted) | 33,345 | 68.97% | **13.4 ms** | `0.8003` (Broken) | `0.0402` |

### Physics & Engineering Takeaways
1. **Symmetry Unlocks Accuracy (+16.28%):** Enforcing permutation invariance via canonical $p_T$-sorting boosts MLP accuracy from **68.97%** to **85.25%** with the exact same parameter count, while leveraging dense BLAS matrix multiplication (`87.3 ms` across 20,000 jets).
2. **Sorting Fails Infrared & Collinear (IRC) Safety:** When a leading particle splits into two collinear halves ($0.5\,p_T + 0.5\,p_T$), canonical $p_T$-sorting shifts every lower particle up a matrix slot, causing a **9.29% mean probability drift** (`0.0929`)—over **4x worse** than Native Set AI (`0.0228`).
3. **Memory Efficiency:** Native Set AI operates directly on sparse variable-length particle sets (`0.8 MB` peak Python RAM) without allocating zero-padded matrices or sparse $32 \times 32$ pixel grids.

## Quick Start

```bash
pip install torch numpy h5py
python build_files.py      # Generate set_dataset.npz and tensor_dataset.npz
python benchmark_all.py    # Run accuracy, latency, shuffle & collinear splitting tests
