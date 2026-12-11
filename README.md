# SER-RS: Selection-Evidence Recycling for Randomized Smoothing

**Jong-Ik Park, Shreyas Chaudhari, José M. F. Moura, Carlee Joe-Wong**
Carnegie Mellon University

[Paper (arXiv:2612.15797)](https://arxiv.org/abs/2612.15797) · [Code](https://github.com/jongikp-hue/ser-rs) · [Citation](#citation)

Randomized smoothing certifies that a classifier's prediction cannot change within an ℓ₂ radius, at the price of many forward passes on Gaussian-noisy copies of the input. The standard procedure uses one set of noisy predictions to **select** a class and a fresh set to **certify** it, and discards the selection set. **SER-RS** keeps it. For a target radius fixed in advance, it accumulates evidence that stays valid at every sample size, corrects that evidence for the choice of class by a factor that depends only on the number of classes, and stops as soon as it can claim that the radius is certified or that it cannot be. A false claim has probability at most α for any selection rule, and the certificate is unchanged.

This repository contains the SER-RS decision rule, a sequential certification runner, and the training code for the paper's 33 base classifiers (CIFAR-10, Speech Commands, ESC-50). Everything runs on CPU, CUDA GPUs and **AWS Trainium2**.

## How SER-RS works

<p align="center"><img src="docs/procedure.png" width="92%" alt="SER-RS procedure"></p>

* The first n₀ noisy predictions select the class A.
* **Pooled evidence** uses all n₀ + t samples and is divided by d₊ = K for *Certified* (K classes) and by d₋ = 1 for *Below Target*: at most one class can have probability above τ > ½, so the negative claim needs no correction.
* **Restart evidence** uses only the t samples drawn after selection.
* SER-RS averages the two with weight ½ and makes a claim the first time the average reaches 2/α. Weight 0 gives *Restart* (selection samples discarded), weight 1 gives *Pooled-only*; any weight fixed before sampling keeps the guarantee.

## Results from the paper

Mean forward passes per input at the target radius R₀ = σ (n₀ = 100, budget n = 10⁵, α = 10⁻³). All methods use the same noisy predictions, the same selected class and the same sample order, so the differences come from the statistical test alone.

| Dataset | σ | Certified acc. (%) | CP | RS-CS | Restart (w=0) | Pooled-only (w=1) | **SER-RS** (w=½) |
|---|---|---|---|---|---|---|---|
| CIFAR-10 | 0.25 | 65.6 | 100,100 | 1,920 | 1,921 | 1,936 | **1,881** |
| | 0.5 | 45.2 | 100,100 | 2,701 | 2,631 | 2,745 | **2,625** |
| | 1.0 | 22.8 | 100,100 | 2,404 | 2,335 | 2,397 | **2,312** |
| Speech Commands | 0.00125 | 97.1 | 100,100 | 304 | 304 | 256 | **248** |
| | 0.0025 | 97.3 | 100,100 | 341 | 343 | 287 | **286** |
| | 0.005 | 96.6 | 100,100 | 188 | 190 | 135 | **133** |
| ESC-50 | 0.00125 | 65.8 | 100,100 | 406 | 489 | 373 | **353** |
| | 0.0025 | 63.6 | 100,100 | 674 | 636 | 692 | **607** |
| | 0.005 | 63.0 | 100,100 | 1,048 | 1,052 | 1,004 | **997** |

<p align="center"><img src="docs/savings_vs_restart.png" width="80%" alt="Forward passes saved relative to Restart"></p>

SER-RS uses 0.2–29.7% fewer forward passes than Restart, 2.0–29.2% fewer than RS-CS and 0.2–12.3% fewer than Pooled-only, with 99.97% of outcomes identical to Restart. The paper's experiments were run on NVIDIA GPUs; this repository reproduces the pipeline on Trainium2 (see below).

## Installation

```bash
git clone https://github.com/jongikp-hue/ser-rs.git
cd ser-rs
pip install -r requirements.txt      # CPU or CUDA
python -m pytest -q                  # 37 tests, about 2 minutes on CPU
```

On a Trainium instance, use the PyTorch Neuron virtual environment that ships with the AWS Deep Learning AMI for Neuron and add the few extra packages:

```bash
source /opt/aws_neuronx_venv_torch_neuronx_*/bin/activate
pip install scipy torchvision pytest
```

## Quick start

```bash
# 1. Download the datasets and build the tensors used in the paper (deterministic splits).
python scripts/prepare_data.py --dataset cifar10        # or speech_commands, esc50, all

# 2. Train a base classifier with Gaussian noise augmentation (see configs/jobs.json).
python scripts/train.py --list
python scripts/train.py --job 0                          # CIFAR-10, σ = 0.25, seed 2027

# 3. Certify the class-balanced test inputs with SER-RS, Restart and Pooled-only.
python scripts/certify.py --job 0 --limit 100

# 4. Summarize like Table 1.
python scripts/summarize.py results/job_000.jsonl
```

The decision rule can also be used on its own:

```python
import numpy as np
from serrs import decide

# 100 selection samples, 93 of them for the selected class A; then hits of A after selection
verdict = decide(selection_hits=93, post_hits=np.ones(500, dtype=int), n0=100,
                 radius_ratio=1.0, num_classes=10, alpha=1e-3, weight=0.5)
print(verdict.claim, verdict.cost(n0=100, cap=100_000))   # Certified 160
```

## Running on AWS Trainium2

All scripts take `--device neuron` (or `auto`, which picks Neuron when a NeuronCore is present). The code was tested on a **trn2.3xlarge** (one Trainium2 chip, 4 NeuronCores) with the Neuron SDK PyTorch 2.14 environment.

| | What the port does |
|---|---|
| Static shapes | Every batch has the same size (512 / 128 / 16 for CIFAR-10 / Speech Commands / ESC-50); the last batch is padded. Neuron compiles one graph per shape and caches it. |
| Complex numbers | The audio front end computes the STFT power spectrum with a strided real convolution (`LogMelFrontend(backend="conv")`) instead of `torch.stft`; the two agree to about 10⁻⁶ and load the same checkpoints. |
| Recurrent layer | The Neuron compiler has no fused GRU kernel, so the ESC-50 model uses `UnrolledGRU`, a hand-written bidirectional GRU with the same equations and parameter names as `nn.GRU`. It loads the same checkpoints and agrees with `nn.GRU` to about 10⁻⁶. |
| Strided slicing | The ResNet-20 shortcut is written with reshape/select and concatenation instead of a strided slice and `pad`; the values are bit-identical, and the gradient compiles on Neuron. |
| Noise | Gaussian noise is drawn on the host from a per-input seed, so a given seed gives the same noisy inputs on CPU, GPU and Trainium. |
| Batches | The rest of the batch that holds the selection samples is used as the first post-selection samples. `cost` (n₀ + t, as in the paper) and `drawn` (forward passes actually run) are reported separately. |

Measured on trn2.3xlarge, one NeuronCore, float32:

| Model | Batch | Max logit difference vs. CPU | Same label as CPU | Noisy samples / s | First compile |
|---|---|---|---|---|---|
| ResNet-20 (CIFAR-10) | 512 | 5.7 × 10⁻⁶ | 100% | 1,832 | 15 min |
| CNN (Speech Commands) | 128 | 1.5 × 10⁻⁵ | 100% | 695 | 23 min |
| CRNN with `UnrolledGRU` (ESC-50) | 16 | 4.3 × 10⁻⁶ | 100% | 275 | 1 min |

Training also runs on one NeuronCore: `scripts/train.py --job 0 --device neuron --epochs 2` (ResNet-20, CIFAR-10, batch 128, noise-augmented) took 172 s for the first epoch including compilation and 49 s for the second (about 920 images/s with host-side augmentation), reaching 45.6% smoothed validation accuracy after two epochs. The full 200-epoch schedule takes about 3 hours per model.

Compiled graphs are cached, so later runs start immediately. An end-to-end run of `scripts/certify.py --job 0 --device neuron` (CIFAR-10, 50 inputs, SER-RS, Restart and Pooled-only) takes 0.3–1.5 s per input.

The first call compiles the model with `neuronx-cc`; later runs reuse the compiled graph from the Neuron cache. To use all four NeuronCores, run one process per core, e.g. `NEURON_RT_VISIBLE_CORES=0 python scripts/certify.py --job 0 ...` and so on for cores 1–3.

## Reproducing the paper

* `configs/jobs.json` lists the 33 models: CIFAR-10 and Speech Commands at three noise levels × three seeds, and ESC-50 at three noise levels × five folds.
* `scripts/prepare_data.py` rebuilds the paper's splits and class-balanced certification inputs (1,000 / 600 / 100 per model).
* `tests/test_evidence.py` replays 25 prediction streams recorded in the paper's experiments and checks that SER-RS, Restart and Pooled-only give exactly the stored claims and forward-pass counts.

Retrained models and new noise draws give results that are statistically equivalent to, but not bit-identical with, the paper's GPU runs.

## Repository layout

```
serrs/evidence.py   anytime-valid evidence, SER-RS / Restart / Pooled-only rule, CP bound
serrs/certify.py    sequential runner: draws noisy batches until every claim is made
serrs/models.py     ResNet-20, Speech Commands CNN, ESC-50 CRNN
serrs/audio.py      log-mel front end (torch.stft or Neuron-friendly convolution)
serrs/train.py      noise-augmented training with smoothed-accuracy checkpoint selection
serrs/prepare.py    dataset manifests and tensor bundles
serrs/device.py     CPU / CUDA / Neuron selection and compilation
scripts/            prepare_data, train, certify, summarize
tests/              unit tests and the paper-replay fixture
```

## Citation

```bibtex
@article{park2026serrs,
  title   = {{SER-RS}: Selection-Evidence Recycling for Randomized Smoothing},
  author  = {Park, Jong-Ik and Chaudhari, Shreyas and Moura, Jos{\'e} M. F. and Joe-Wong, Carlee},
  journal = {arXiv preprint arXiv:2612.15797},
  year    = {2026},
  eprint  = {2612.15797},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url     = {https://arxiv.org/abs/2612.15797}
}
```

## Acknowledgments

This work was supported by the [AWS Build on Trainium](https://aws.amazon.com/ai/machine-learning/trainium/research/) program and used Amazon EC2 trn2.3xlarge instances.

## License

The code is released under the [MIT License](LICENSE). The datasets keep their own terms: CIFAR-10 (University of Toronto), Speech Commands v0.02 (CC BY 4.0) and ESC-50 (CC BY-NC 3.0, non-commercial use only).
