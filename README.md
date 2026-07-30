# NEBULA — NEural and Behavioral modeling through Unified LAtent dynamics

Reference implementation accompanying the manuscript:

> D. Nuzzi, M. Mattia, G. Pezzulo. *Generating whole-brain neural activity and behavior through unified latent dynamics.*

NEBULA is a probabilistic deep generative framework (a variational state-space model) that jointly
models whole-brain neural activity and behavior within a single, low-dimensional latent space.
It consists of three components:

* an **encoder** `q(z_t | x_{0:t})` that compresses the causal history of high-dimensional neural
  activity into a continuous low-dimensional latent trajectory;
* a **stochastic transition module** `p(z_{t+1} | z_t)` that learns state-dependent transition rates
  governing the forward evolution of the latent state;
* one or more **decoders** `p(y_t | z_{0:t})` that project the latent trajectory back into the
  observed data spaces (here: continuous neural activity and discrete behavioral states).

All components are trained jointly by maximizing an importance-weighted evidence lower bound (IWAE).
Once trained, the transition module can be decoupled from the data to produce long-horizon
autonomous rollouts of coupled neural and behavioral dynamics.

---

## Repository contents

```
models/
  nebula.py            NEBULA model: IWAE objective, training loop (fit), generative rollout (generate)
  layers.py            Encoders, transition module, decoders, Gaussian layer, residual blocks
data/
  dataset.py           NeuralDataset: holds full time-series, builds windowed mini-batches
  timeseries.py        Timeseries container (continuous / discrete, dtype and shape handling)
  utils.py             Windowing and device helpers
  datasets/
    celegans.py        C. elegans loader + behavior-to-posture (eigenworm/kymogram) reconstruction
    lorenz.py          Lorenz-system generator (synthetic sanity-check dataset)
    CElegans/          Demo data: 5 worms from Kato et al. (2015), CSV format
utils/
  plotting.py          3D latent-trajectory plotting used in the demo
example_C_elegans.ipynb  Demo notebook: loads worm 1, trains NEBULA, plots the latent manifold
requirements.txt
```

---

## System requirements

### Operating systems

The code is pure Python and platform-independent. It has been developed and tested on:

* **Ubuntu 22.04.4 LTS** (kernel 5.15.0), NVIDIA driver 535.309.01.

It is expected to run on any Linux distribution, macOS, or Windows for which the listed PyTorch
version is available. Only Ubuntu 22.04 has been explicitly tested.

### Software dependencies

| Software | Tested version | Notes |
|---|---|---|
| Python | 3.10.12 | ≥ 3.9 expected to work (the code uses `X \| Y` type syntax at runtime) |
| PyTorch | 2.5.1+cu121 | core dependency; CUDA build 12.1 |
| NumPy | 2.2.6 | |
| Matplotlib | 3.10.9 | plotting only |
| tqdm | 4.68.1 | training progress bar |
| ipykernel / Jupyter | 8.9.0 (jupyter_client), 7.2.0 (ipykernel) | to run the demo notebook |
| SciPy | ≥ 1.10 | required **only** by `data/datasets/celegans.py` (posture reconstruction) and `data/datasets/lorenz.py`; not needed for the demo notebook |

No other non-standard software is required. Exact versions are pinned in `requirements.txt`.

### Hardware

No non-standard hardware is required.

* **Recommended:** any CUDA-capable NVIDIA GPU. Tested on an **NVIDIA RTX A6000 (48 GB)**.
  The demo configuration (`batch_size=256`, `window_len=128`, `K_samples=5`) has a measured peak
  allocation of **≈13 GB of GPU memory**. On smaller GPUs, reduce `batch_size` and/or `K_samples`:
  memory scales approximately linearly with their product (e.g. `batch_size=64` peaks at ≈3.3 GB).
* **CPU-only execution is supported** (set `device = 'cpu'` in the notebook) but is roughly
  20× slower — see run times below.
* Disk: ≈120 MB for the bundled dataset and code, plus ≈3 GB for the PyTorch installation.

---

## Installation guide

```bash
git clone <repository-url> NEBULA
cd NEBULA

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 1) PyTorch — pick the build matching your CUDA driver (CUDA 12.1 used here).
#    For a CPU-only machine, drop the --index-url line.
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121

# 2) Remaining dependencies
pip install -r requirements.txt
```

Verify the installation:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# expected (GPU machine): 2.5.1+cu121 True
```

No compilation or build step is needed; the package is used directly from the repository root
(all imports are relative to it, e.g. `from models.nebula import NEBULA`).

**Typical install time on a normal desktop computer: ≈2–3 minutes** (measured: 2 min 15 s on a
100 Mbit/s connection). The time is dominated by downloading the ≈2.5 GB CUDA-enabled PyTorch
wheel and may reach ≈10 minutes on a slower connection. The CPU-only PyTorch wheel (≈200 MB)
installs in well under a minute.

---

## Demo

### Data

The repository ships with the complete demo dataset in `data/datasets/CElegans/`: whole-brain
calcium-imaging recordings of five immobilized *C. elegans* from
[Kato et al., *Cell* **163**, 656–669 (2015)](https://doi.org/10.1016/j.cell.2015.09.034),
in plain CSV format. The demo uses **worm 1**:

| File | Shape | Content |
|---|---|---|
| `original_data_neural.csv` | 3137 × 109 | ΔF/F₀ calcium traces, one column per neuron (used by the demo) |
| `original_data.csv` | 3137 × 109 | time-derivative version of the same traces |
| `behavioural_state.csv` | 3137 | per-frame behavioral label: `fwd`, `slow`, `rev1`, `rev2`, `revsus`, `dt`, `vt`, `nostate` |
| `timestamps.csv` | 3137 | acquisition time of each frame (s) |
| `fps.csv` | scalar | sampling rate (2.905 Hz for worm 1) |
| `input.csv`, `output.csv` | 3136 × 5 | one-step-ahead pairs of the first 5 principal components of `original_data.csv` (legacy files, unused by the demo) |

Worm 1 therefore contains 3137 frames of 109 neurons at 2.905 Hz, i.e. an ≈18-minute recording.
The other four worms (`worm_2` … `worm_5`, 125–135 neurons each) have identical structure and can
be selected by changing the folder name in the first cells of the notebook.

### Instructions to run

```bash
source .venv/bin/activate
jupyter notebook example_C_elegans.ipynb      # or open it in VS Code / JupyterLab
```

Run the cells in order. The notebook is self-contained and must be launched **from the repository
root**, since the data path is resolved relative to the working directory. The five cells:

1. Imports and device selection — set `device = 'cuda'` or `device = 'cpu'` here.
2. Loads worm 1 (neural traces + behavioral labels) into a `NeuralDataset`. Both the neural traces
   and the behavioral labels are registered as decoding targets.
3. Builds the model: 3-dimensional latent space, 128-unit GRU encoder + residual MLP body,
   bounded-residual stochastic transition, one recurrent continuous decoder (109 neural channels)
   and one recurrent discrete decoder (8 behavioral classes).
4. Trains for 2500 iterations (`batch_size=256`, `window_len=128`, `K_samples=5`, AdamW, lr 3e-4
   with cosine annealing).
5. Encodes the full recording and plots the learned latent manifold from two viewpoints.

### Expected output

Cell 2 prints the dataset summary:

```
NeuralDataset
  - Timepoints          : 3137
  - Device              : cuda
  - Dataset on device?  : True
  - Neural timeseries
	neural (continuous, shape=(3137, 109), multivariate=True)
  - Target labels timeseries
	behavior (discrete, shape=(3137, 1), multivariate=False)
	neural (continuous, shape=(3137, 109), multivariate=True)
```

Cell 3 prints the parameter count of the model (1,306,754 parameters in total):

```
Module         Parameters
------------------------------
Encoder        507526
Transition     399751
Decoders       399477
-neural        347373
-behavior      52104
------------------------------
Total          1306754
```

Cell 4 shows a live progress bar with the total loss and its individual terms (IWAE bound,
prior, transition, per-target decoding losses, repulsion term). Losses decrease monotonically apart
from stochastic fluctuation; a converged run ends around `total_loss ≈ 1.1`, `loss_targets_neural ≈ 0.11`,
`loss_targets_behavior ≈ 0.09`.

Cell 5 produces the main qualitative result: a two-panel 3D scatter/line plot of the encoded latent
trajectory `mu_latent` (3137 points), colored by the behavioral state decoded at the same time step.
The expected output is a **structured, continuous manifold organized into distinct cyclic lobes**,
each associated with one locomotor state. Because training is stochastic, the manifold is recovered up to an arbitrary rotation/reflection of the latent axes and its exact shape varies slightly between runs; the segregation of behavioral states and the cyclic topology are the reproducible features.

### Expected run time for the demo

Measured end-to-end, on the tested workstation (RTX A6000, Intel Xeon Gold 6338):

| Step | GPU (RTX A6000) | CPU only |
|---|---|---|
| Data loading + model construction | < 10 s | < 10 s |
| Training, 2500 iterations (cells 4) | **≈8–9 min** | ≈3 h (≈4.1 s/iteration) |
| Encoding + plotting (cell 5) | < 5 s | ≈10 s |
| **Total** | **≈9 minutes** | ≈3 hours |

For a quick smoke test, reduce `iterations` to 100–200 in cell 4 (≈30 s on GPU); the loss curve will
drop but the latent manifold will not yet be organized.

---

## Running the software on your own data

The demo experiment *is* the full pipeline; applying NEBULA to another dataset requires only
replacing the input arrays in cells 2–3 of the notebook. Any recording that can be expressed as a
`(T, C)` matrix of continuous channels, optionally accompanied by per-frame labels, is supported.

**1. Build a dataset.** `NeuralDataset` takes the neural time-series plus a dictionary of decoding
targets; every target must have the same number of time points `T` as the neural data. Continuous
targets must be float arrays `(T, D)`, discrete targets integer arrays `(T,)` of class indices.

```python
import torch
from data.dataset import NeuralDataset

neural = torch.as_tensor(my_traces, dtype=torch.float32)      # (T, C)
labels = torch.as_tensor(my_labels, dtype=torch.long)         # (T,) class indices

dataset = NeuralDataset(
    neural=neural,
    target_labels={'behavior': labels, 'neural': neural},     # reconstruct both modalities
    device='cuda',                                            # or 'cpu'
)
```

Data should be on a comparable scale across channels (the bundled ΔF/F₀ traces are already
normalized); `data/datasets/celegans.py` exposes a `standardize=True` option that z-scores each
channel, which is a reasonable default for raw recordings.

**2. Build the model.** Copy cell 3 and adjust `features_num` (number of input channels),
`num_classes` (number of discrete behavioral classes, if any), `latent_dim` and `hidden_dim`.
`latent_dim=3` was sufficient for *C. elegans* and has the advantage of being directly plottable;
richer repertoires may require a larger latent space. Decoders are supplied as a dictionary, so any
number of simultaneous modalities can be decoded from the same latent state — add a
`RecurrentContinuousDecoder` per additional continuous modality, or a `RecurrentDiscreteDecoder`
per additional categorical one.

**3. Train.**

```python
history = model.fit(dataset, iterations=2500, batch_size=256,
                    window_len=128, K_samples=5, optimizer=optimizer)
```

`window_len` sets the length of the temporal windows over which the transition prior is unrolled and
should cover at least one characteristic cycle of the dynamics (128 frames ≈ 44 s at 2.9 Hz);
`K_samples` is the number of importance samples of the IWAE bound. Both increase GPU memory
roughly linearly. `fit` returns the per-iteration history of every loss term for diagnostics, and
`model.save(path)` / `model.load(path)` persist the trained weights.

**4. Encode and generate.** Encoding maps data onto the learned manifold; `generate` runs the
autonomous rollout used for all generative results in the manuscript:

```python
# Encode the full recording onto the latent manifold
z, mu, logvar = model.encoder(dataset.neural.data.unsqueeze(0).unsqueeze(0))

# Autonomous rollout seeded by the first empirical sample
out = model.generate(num_steps=30000, x0=dataset.neural.data[0])
z_traj   = out['z_sequence']                        # (num_steps+1, latent_dim)
neural   = out['target_preds']['neural']            # (num_steps+1, C)
behavior = out['target_preds']['behavior'].argmax(-1)   # (num_steps+1,)
```

A 30,000-step rollout (≈168 min of simulated activity at the recording's sampling rate) takes well
under a minute on GPU. The returned `mu_sequence` and `logvar_sequence` give the mean and
log-variance of the transition rates along the trajectory, from which the vector field and the
state-dependent uncertainty maps of the manuscript are computed.

The behavior-to-posture reconstruction used to turn decoded behavioral states into body kinematics
is provided in `data/datasets/celegans.py` (`behavior_to_kymogram`, `reconstruct_angles`,
`compute_segment_positions`, `position_to_kymogram`). It maps a sequence of behavioral labels onto
eigenworm amplitudes and then onto a 25-segment curvature kymogram. Conversion of these kymograms
into absolute 2D spatial trajectories is performed with the external
[ElegansBot](https://github.com/tha-kim/ElegansBot) biomechanical simulator
(Chung et al., 2024), which is not redistributed here.

---

## Data availability

The whole-brain imaging data bundled in `data/datasets/CElegans/` are derived from the publicly
available recordings of Kato et al., *Cell* **163**, 656–669 (2015), reformatted as CSV. Please cite
the original study when using them.

## Citation

If you use this code, please cite:

> D. Nuzzi, M. Mattia, G. Pezzulo. *Generating whole-brain neural activity and behavior through
> unified latent dynamics.*

## License

MIT

## Contact

Davide Nuzzi — davide.nuzzi@istc.cnr.it
Giovanni Pezzulo — giovanni.pezzulo@istc.cnr.it
