```markdown
# Set AI vs. Matrix AI: Testing Physics Symmetries in LHC Jet Tagging

Most neural networks expect data to arrive in a tidy, fixed-size grid—like an image or a padded table. Particle collisions at the Large Hadron Collider don't work like that. Every collision creates a messy, unordered cloud of particles with a different size each time.

I built this project to test a simple question on 100,000 simulated top-quark and QCD jets: **what happens when you force particle data into standard tensors versus letting a network process it as a set versus tensors converted into sets?**

To keep it fair, every model was constrained to roughly the same small parameter budget (~21k–33k weights) and tested not just on raw accuracy or speed, but on whether it actually respects the physics.

## What Happened


| Paradigm / Input Type | Model | Parameters | Test Accuracy | Inference Time (20k Jets) | Shuffle Shift | Collinear Split Drift | Physics Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Native Set AI** | `ParticleFlowSetNet` | 33,409 | 83.65% | 2441.2 ms | `0.00000018` | `0.0228` | **Best physical stability & low RAM (0.8 MB)** |
| **Matrix to Set** | `CanonicalSortedMLP` | 33,345 | **85.25%** | 87.3 ms | `0.00000001` | `0.0929` | Fastest accurate model; fragile to splits |
| **Raw 2D Image** | `CNN (32x32 grid)` | 21,443 | 84.94% | 5057.6 ms | `0.00000000` | Grid-based | Accurate, but 58x slower due to empty pixels |
| **Raw Matrix** | `MLP (Unsorted)` | 33,345 | 68.97% | **13.4 ms** | `0.8003` | `0.0402` | Fails unordered set symmetry |

### A Few Takeaways From the Runs
* **Symmetry Matters:** Unsorted MLPs achieve the fastest raw inference (`13.4 ms`) but completely fail permutation invariance (`0.8003` shuffle shift), dropping accuracy to `68.97%`.
* **Speed vs. Physical Stability:** Sorting inputs (`CanonicalSortedMLP`) recovers permutation invariance and hits the highest accuracy (`85.25%`) at `87.3 ms`, though it suffers higher collinear split drift (`0.0929`) compared to native set architectures.
* **Sparsity Overhead:** Grid-based CNNs preserve spatial properties well (`84.94%` accuracy), but processing empty pixels on a 32×32 grid makes them roughly **58x slower** than the sorted MLP.
* **Best Balance for Physics:** `ParticleFlowSetNet` provides the strongest combination of permutation invariance, collinear safety (`0.0228` drift), and a tiny memory footprint (`0.8 MB`).
* **Order matters more than raw parameter count.** Feeding an unsorted particle list into a standard MLP topped out at **68.97%** because the weights kept trying to memorize row positions. Simply sorting the particles by transverse momentum ($p_T$) before feeding them into the exact same MLP jumped accuracy to **85.25%**—and ran 20,000 jets in just **87.3 ms** thanks to dense matrix math.
* **Sorting is fast, but fragile to real physics.** In quantum chromodynamics, a high-energy quark can radiate a collinear gluon and split into two particles carrying half the momentum each. When I simulated that split, the $p_T$-sorted Matrix-to-Set model shifted every lower particle up a row, causing a **9.29%** average probability swing. The Native Set AI stayed **4x steadier** (`0.0228` drift).
* **Sparsity wastes compute.** Turning jets into $32 \times 32$ images gave solid accuracy (**84.94%**), but more than 97% of the pixels were empty zeros—making the 2D CNN nearly **58x slower** on CPU than the sorted MLP. Meanwhile, the Native Set AI ran directly on the active particles using only **0.8 MB** of peak Python RAM.

## Running It Yourself

The trained `.pt` checkpoints are included directly in this repo (each is ~90–135 KB), so you can run the benchmark without retraining from scratch.

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt

```

2. **Download and preprocess the CERN Top Tagging dataset (100k jets):**
```bash
python build_files.py

```


*(This downloads the raw HDF5 file and generates `set_dataset.npz` and `tensor_dataset.npz` locally.)*
3. **Run the 4-way benchmark:**
```bash
python benchmark_all.py

```



If you want to retrain any of the models yourself, the individual training scripts (`train_set_ai.py`, `train_matrix_to_set.py`, and `train_tensor_ai.py`) are ready to run out of the box.

```

```
