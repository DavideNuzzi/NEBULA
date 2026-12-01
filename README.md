# NEBULA — NEural and Behavioral modeling through Unified LAtent dynamics

Official code, pretrained checkpoints, datasets, and figure-reproduction notebooks accompanying:

> **Generating whole-brain neural activity and behavior through unified latent dynamics**  
> Davide Nuzzi\*, Maurizio Mattia, and Giovanni Pezzulo\*  
> *Institute of Cognitive Sciences and Technologies (CNR), Rome, Italy; Istituto Superiore di Sanità, Rome, Italy*

### Interactive Virtual *C. elegans* Simulation

Explore NEBULA's autonomous neural dynamics and real-time virtual neuron silencing directly in your browser (coupled to the ElegansBot biomechanical simulator):

**[https://davidenuzzi.github.io/nebula-worm/](https://davidenuzzi.github.io/nebula-worm/)**

---

## Overview

**NEBULA** (*NEural and Behavioral modeling through Unified LAtent dynamics*) is a probabilistic variational state-space model that jointly discovers a shared low-dimensional latent dynamical manifold underlying whole-brain neural activity and behavior. It consists of three components:

- an **encoder** $q_\phi(z_t \mid x_{0:t})$ that causally filters high-dimensional neural recordings into a continuous low-dimensional latent trajectory;
- a **stochastic transition module** $p_\theta(z_{t+1} \mid z_t)$ that learns state-dependent transition rates governing forward latent evolution;
- one or more **recurrent decoders** $p_\theta(y_t \mid z_{0:t})$ projecting latent trajectories back into observed neural activity ($\Delta F/F$) and discrete behavioral states.

All components are trained jointly by maximizing an importance-weighted evidence lower bound (IWAE) with a repulsive regularizer. Once trained, the transition module can be decoupled from empirical inputs to produce long-horizon autonomous rollouts and supports *in-silico* interventions without retraining — including global/localized latent perturbations, goal-directed latent manifold steering (`SteeringField`), and closed-loop virtual silencing of identified neurons and functional ensembles (`run_closed_loop_silencing`).

---

## Repository Structure

```text
.
├── nebula/                        # Minimal core NEBULA Python package
│   ├── layers.py                  # Causal GRU encoder, bounded residual transition, recurrent decoders
│   ├── model.py                   # NEBULA model (IWAE + repulsion + transition warm-up) & build_nebula()
│   ├── interventions.py           # Latent manifold steering & closed-loop virtual neuron silencing
│   ├── data.py                    # NeuralDataset, C. elegans loader, eigenworm kinematics
│   ├── metrics.py                 # Behavioral, functional-connectivity, and statistical evaluation metrics
│   └── plotting.py                # Shared publication plotting utilities
├── checkpoints/                   # Pretrained primary model & steering field weights (state_dict)
│   ├── nebula_worm1.pt            # Primary 109-neuron, 3D-latent NEBULA checkpoint (1,306,754 params)
│   ├── steering_ventral_turn.pt   # Steering network promoting ventral turns / suppressing dorsal turns
│   └── steering_forward_slow.pt   # Steering network promoting forward & slow locomotion
├── data/
│   ├── empirical/                 # All 5 wild-type C. elegans recordings (Kato et al., 2015) & eigenworm basis
│   └── figures/                   # Precomputed datasets required to reproduce every paper figure
├── notebooks/                     # End-to-end tutorial + one self-contained notebook per main/supplementary figure
├── pyproject.toml                 # Package metadata and dependencies
└── LICENSE                        # MIT License
```

---

## System Requirements

### Operating Systems

The codebase is pure Python and platform-independent. It has been developed and tested on:

- **Ubuntu 22.04.4 LTS** (Linux)

It is expected to run on any Linux distribution, macOS, or Windows environment supporting Python ≥ 3.10 and PyTorch ≥ 2.1.

### Software Dependencies

Core dependencies are declared in [`pyproject.toml`](pyproject.toml). The exact versions tested for full execution of all 17 notebooks are:

| Package | Tested Version | Purpose |
|---|---|---|
| Python | 3.10.12 | Runtime (requires ≥ 3.10) |
| PyTorch | 2.8.0+cu128 | Model definition, training, rollouts, and interventions |
| NumPy | 2.2.6 | Array processing and packaged `.npz` datasets |
| SciPy | 1.15.3 | KDE, interpolation, exact Wilcoxon & statistical tests |
| scikit-learn | 1.7.2 | PCA and balanced accuracy |
| pandas | 2.3.3 | Summary tables (Figure 6, Table S1) |
| Matplotlib | 3.10.6 | All 2D and 3D figure panels |
| tqdm | 4.67.1 | Training progress bar |
| jupyter_client / ipykernel | 8.6.3 / 6.30.1 | Interactive notebook execution (`pip install -e ".[notebooks]"`) |

No non-standard software or compilation steps are required.

### Hardware

- **Demo & figure-reproduction notebooks**: Run smoothly on a **standard CPU-only desktop/laptop** (all 17 notebooks execute in ~10–30 s each, < 5 minutes total).
- **Full training from scratch** (`batch_size=256`, `window_len=128`, `K_samples=5`): A CUDA-capable GPU is recommended (tested on an NVIDIA RTX A6000; peak GPU memory ≈ 13 GB; scales roughly linearly with `batch_size × K_samples` for smaller GPUs). CPU-only training is supported (`device="cpu"`).
- **Disk space**: ≈ 100 MB for the repository (code, checkpoints, empirical data, and precomputed figure datasets), plus the Python/PyTorch environment.

---

## Installation Guide

```bash
git clone https://github.com/DavideNuzzi/NEBULA.git
cd NEBULA

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# Optional: install a CUDA-matched PyTorch build first from https://pytorch.org/get-started/locally/
pip install -e ".[notebooks]"
```

Verify the installation:

```bash
python -c "import torch, nebula; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available())"
```

**Typical install time on a normal desktop computer**: ≈ 1–3 minutes (dominated by downloading the PyTorch wheel; CPU-only wheels typically install in under 1 minute).

---

## Demo

### Running the End-to-End Tutorial

Launch [`notebooks/00_nebula_tutorial.ipynb`](notebooks/00_nebula_tutorial.ipynb) from the repository root:

```bash
source .venv/bin/activate
jupyter notebook notebooks/00_nebula_tutorial.ipynb
```

Running all cells in order demonstrates:
1. Loading the empirical worm 1 whole-brain recording (`data/empirical/worm_1.npz`, 3,137 frames × 109 neurons at 2.905 Hz ≈ 18 min).
2. Instantiating NEBULA (1,306,754 parameters) and running a short 20-iteration training smoke test.
3. Loading the pretrained checkpoint (`checkpoints/nebula_worm1.pt`), encoding the recording onto the 3D cyclic latent manifold, and plotting the learned transition vector field.
4. Running an autonomous 3,137-step generative rollout and verifying behavioral frequencies and functional connectivity ($r \approx 0.90$ all pairs, $r > 0.99$ across the 15 core command/premotor neurons).
5. Applying pretrained goal-directed latent steering (`checkpoints/steering_ventral_turn.pt` and `checkpoints/steering_forward_slow.pt`).
6. Running closed-loop virtual silencing of command interneuron `AVAR`.

### Expected Output & Run Time

- **Tutorial notebook (`00_nebula_tutorial.ipynb`)**: Runs in **≈ 25 seconds** on GPU (≈ 1–2 minutes on CPU), producing 4 multi-panel figures (encoded manifold & vector field, autonomous rollout validation, steered behavioral histograms, and AVAR silencing comparison) with empirical reconstruction $R^2 \approx 0.85$ and behavioral balanced accuracy $\approx 0.999$.
- **Full training from scratch** (`iterations=2000–2500`, `batch_size=256`, `window_len=128`, `K_samples=5`): **≈ 8–9 minutes** on an NVIDIA RTX A6000 (≈ 2–3 hours on CPU). Because training is stochastic, the manifold is recovered up to an arbitrary rotation/reflection while preserving cyclic topology and behavioral state segregation.
- **All 16 figure-reproduction notebooks**: **≈ 9–30 seconds each** (≈ 4.5 minutes total for all 17 notebooks).

---

## Reproducing Paper Figures

Each main and supplementary figure has its own standalone, pre-executed notebook in `notebooks/` organized with one cell per panel (or tightly coupled panel group). All required precomputed datasets are bundled under `data/figures/`.

### Tutorial

| Notebook | Description |
|---|---|
| [`notebooks/00_nebula_tutorial.ipynb`](notebooks/00_nebula_tutorial.ipynb) | End-to-end walkthrough: data loading, training demo, encoding, autonomous generation, simplified validation plots, steering, and closed-loop silencing |

### Main Figures

| Manuscript Figure | Notebook | Precomputed Data / Checkpoints Used |
|---|---|---|
| **Figure 1** — Empirical data & virtual kinematics (a–f) | [`fig01_empirical_data_and_kinematics.ipynb`](notebooks/fig01_empirical_data_and_kinematics.ipynb) | `data/empirical/worm_1.npz`, `eigenworms.txt`, `fig1_kinematic_trajectory.npz` |
| **Figure 2** — NEBULA manifold, vector field, variance & decoded traces (a–e) | [`fig02_nebula_model_and_manifold.ipynb`](notebooks/fig02_nebula_model_and_manifold.ipynb) | `checkpoints/nebula_worm1.pt`, `data/empirical/worm_1.npz`, `figS1_seeds.npz` |
| **Figure 3** — Generative validation: 30k manifold & raster, frequencies, transitions, dwell times, FC, distributions, ACF & dispersal (a–j) | [`fig03_generative_validation.ipynb`](notebooks/fig03_generative_validation.ipynb) | `fig3_generative_100x3137.npz`, `fig3_long_rollout_30k.npz`, `fig3_worm_snapshots.npz` |
| **Figure 4** — Robustness to global and localized latent noise (a–d) | [`fig04_noise_robustness.ipynb`](notebooks/fig04_noise_robustness.ipynb) | `fig4_noise_perturbations.npz` |
| **Figure 5** — Goal-directed latent manifold steering (a–l) | [`fig05_latent_steering.ipynb`](notebooks/fig05_latent_steering.ipynb) | `fig5_steering_manifolds.npz`, `fig5_steering_rollouts.npz`, `fig5_steering_worm_snapshots.npz`, `checkpoints/nebula_worm1.pt` |
| **Figure 6** — Closed-loop virtual silencing of single neurons & functional ensembles (a–e) | [`fig06_virtual_neuron_silencing.ipynb`](notebooks/fig06_virtual_neuron_silencing.ipynb) | `fig6_silencing_effects.npz`, `fig6_silencing_worms.npz` |

### Supplementary Figures & Table

| Supplementary Item | Notebook | Precomputed Data Used |
|---|---|---|
| **Figure S1** — Reproducibility across 20 random seeds (a–c) | [`figS01_random_seeds.ipynb`](notebooks/figS01_random_seeds.ipynb) | `figS1_seeds.npz` |
| **Figure S2** — Encoding of 19 held-out 10% temporal blocks | [`figS02_heldout_manifolds.ipynb`](notebooks/figS02_heldout_manifolds.ipynb) | `figS2_S3_heldout.npz` |
| **Figure S3** — Decoding of held-out temporal blocks (a–c) | [`figS03_heldout_decoding.ipynb`](notebooks/figS03_heldout_decoding.ipynb) | `figS2_S3_heldout.npz` |
| **Figure S4** — Latent dimensionality ablation $D \in \{2,3,5,8,16,32\}$ (a–c) | [`figS04_latent_dimension_ablation.ipynb`](notebooks/figS04_latent_dimension_ablation.ipynb) | `figS4_S5_ablations.npz` |
| **Figure S5** — Temporal window ablation $T \in \{2,\dots,256\}$ (a–c) | [`figS05_temporal_window_ablation.ipynb`](notebooks/figS05_temporal_window_ablation.ipynb) | `figS4_S5_ablations.npz` |
| **Figure S6** — Generalization across all 5 individual worms (a–e) | [`figS06_cross_worm_generalization.ipynb`](notebooks/figS06_cross_worm_generalization.ipynb) | `figS6_cross_worm.npz` |
| **Figure S7 & Table S1** — Comparison across 10 dynamical models (a–c, Table S1) | [`figS07_baseline_model_comparison.ipynb`](notebooks/figS07_baseline_model_comparison.ipynb) | `figS7_model_comparison.npz` |
| **Figure S8** — Dependence on training recording length (a–b) | [`figS08_training_data_length.ipynb`](notebooks/figS08_training_data_length.ipynb) | `figS8_data_length.npz`, `data/empirical/worm_1.npz` |
| **Figure S9** — Population-wide & per-neuron temporal autocorrelation (a–b) | [`figS09_temporal_autocorrelation.ipynb`](notebooks/figS09_temporal_autocorrelation.ipynb) | `fig3_generative_100x3137.npz` |
| **Figure S10** — Long-horizon statistical stationarity over 30,000 timesteps (a–f) | [`figS10_long_rollout_validation.ipynb`](notebooks/figS10_long_rollout_validation.ipynb) | `fig3_long_rollout_30k.npz`, `data/empirical/worm_1.npz` |

---

## Instructions for Use (Your Own Data)

NEBULA applies directly to any continuous multivariate neural recording `(T, C)`, optionally paired with per-frame discrete behavioral labels `(T,)` (or any additional continuous/discrete target modalities):

```python
import torch
from nebula import NeuralDataset, build_nebula, SteeringField, generate_steered, run_closed_loop_silencing

# 1. Build a dataset from your own arrays (or use load_celegans(worm=1))
neural = torch.as_tensor(my_traces, dtype=torch.float32)  # (T, C)
labels = torch.as_tensor(my_labels, dtype=torch.long)     # (T,) class indices
dataset = NeuralDataset(
    neural=neural,
    target_labels={"behavior": labels, "neural": neural},
    device="cuda",  # or "cpu"
)

# 2. Instantiate and train NEBULA
model = build_nebula(num_neurons=neural.shape[1], num_classes=int(labels.max()) + 1, latent_dim=3, device="cuda")
history = model.fit(dataset, iterations=2000, batch_size=256, window_len=128, K_samples=5, transition_warmup=500)
model.save("nebula_custom.pt")

# 3. Encode the recording and synthesize autonomous rollouts
z_enc, mu_enc, logvar_enc = model.encode(dataset.neural.data)
torch.manual_seed(0)
rollout = model.generate(x0=dataset.neural.data[0], num_steps=5000)
gen_neural = rollout["target_preds"]["neural"]               # (5001, C)
gen_behavior = rollout["target_preds"]["behavior"].argmax(-1) # (5001,)
```

For *C. elegans* kinematic visualization, eigenworm posture reconstruction (`behavior_to_kymogram`, `reconstruct_angles`, `compute_segment_positions`) is provided in [`nebula/data.py`](nebula/data.py). Conversion of curvature kymograms into 2D spatial trajectories uses the external [ElegansBot](https://github.com/tha-kim/ElegansBot) biomechanical simulator (Chung et al., 2024), which is not redistributed here.

---

## Data Availability

Empirical whole-brain calcium imaging recordings and fictive locomotor annotations of wild-type immobilized *C. elegans* are from [Kato et al., *Cell* **163**(3):656–669 (2015)](https://doi.org/10.1016/j.cell.2015.09.034), publicly available via the Open Science Framework at [https://osf.io/2395t/](https://osf.io/2395t/) (`WT_NoStim.mat`), and bundled in compressed `.npz` format under `data/empirical/` (all five worms). Eigenworm basis vectors follow Stephens et al. (2008).

---

## Citation

If you use NEBULA or this repository in your research, please cite:

```bibtex
@article{nuzzi2026nebula,
  title   = {Generating whole-brain neural activity and behavior through unified latent dynamics},
  author  = {Nuzzi, Davide and Mattia, Maurizio and Pezzulo, Giovanni},
  year    = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE).

## Contact

- **Davide Nuzzi** — `davide.nuzzi@istc.cnr.it`
- **Giovanni Pezzulo** — `giovanni.pezzulo@istc.cnr.it`
