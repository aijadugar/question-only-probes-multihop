# question-only-probes-multihop

## Project Overview

This repository implements **question-only probes** for multi-hop reasoning over language models. It provides tools to generate probes, analyze signals, and evaluate performance on multi-hop question answering tasks.

## Setup & Installation

```bash
# Clone the repository
git clone https://github.com/your-org/question-only-probes-multihop.git
cd question-only-probes-multihop

# Create a conda environment (recommended)
conda create -n qprobe python=3.10 -y
conda activate qprobe

# Install dependencies
pip install -r requirements.txt
# optional: Kaggle-specific dependencies
pip install -r requirements-kaggle.txt
```

## Running on Kaggle with Tesla T4x2 GPU

Below is a bash script you can use to launch the training/inference pipeline on a Kaggle notebook with a Tesla T4x2 GPU.

```bash
#!/usr/bin/env bash
# ==============================================================================
# Kaggle T4x2 GPU launch script for question-only-probes-multihop
# ==============================================================================

# Ensure we are using the GPU-accelerated runtime
echo "Checking for GPU..."
nvidia-smi

# Install dependencies (if not already)
pip install -r requirements-kaggle.txt

# Optional: set up environment variables
export CUDA_VISIBLE_DEVICES=0,1   # use both T4 GPUs

# Run the main pipeline script
python -m qprobe.scripts.run_stage \
    --config configs/models.yaml \
    --data configs/default.yaml \
    --output ./results \
    --seed 42
```

Make the script executable:

```bash
chmod +x run_kaggle.sh
./run_kaggle.sh
```

## Usage

```bash
# Example: Train a probe on a multi-hop dataset
python -m qprobe.scripts.run_stage --config configs/models.yaml

# Example: Generate probes and evaluate
python -m qprobe.generate --help
```

## Mathematical Formulas

The core probe scoring function is defined as:

$$
S(q, d) = \sum_{i=1}^{N} w_i \cdot \phi_i(q, d)
$$

where $q$ is the question, $d$ is the document passage, $w_i$ are learned weights, and $\phi_i$ are feature functions.

Attention-based hidden state aggregation:

$$
h = \sum_{t=1}^{T} \alpha_t \cdot h_t, \quad \alpha_t = \frac{\exp(e_t)}{\sum_{j=1}^{T} \exp(e_j)}
$$

with $e_t = v^\top \tanh(W h_{t-1} + U x_t)$.

## Diagrams & Figures

Below is a placeholder for the architecture diagram. Add your own SVG/PNG figures in the `figures/` directory and reference them in the docs.

![Architecture Diagram](figures/architecture.svg)

## Generated Values

- Probe scores are logged per layer and head.
- Metrics (accuracy, F1) are stored in `results/metrics.json`.
- Sample output:

```json
{
  "accuracy": 0.78,
  "f1": 0.71,
  "loss": 0.45
}
```

## Contributing

1. Fork the repo.
2. Create a new branch (`git checkout -b feature/xyz`).
3. Commit your changes (`git commit -m 'Add feature xyz'`).
4. Push the branch (`git push origin feature/xyz`).
5. Open a Pull Request.

## License

This project is licensed under the MIT License - see the `LICENSE` file for details.