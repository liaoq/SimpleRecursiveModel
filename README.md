# Simple Recursive Model (SRM)

This repository contains the implementation of the Simple Recursive Model (SRM), a simplified recursive reasoning architecture that achieves comparable performance to hierarchical reasoning models (HRM/TRM) with a simpler design.

## Overview

The Simple Recursive Model (SRM) simplifies the hierarchical architecture of HRM/TRM by replacing dual states with a single state augmented with skip connections. The "S" in SRM can be interpreted as both "Simple" and "Skip-connection/Single-state".

### Key Features

- **Single State Architecture**: SRM maintains only one state `z`, eliminating the need for separate high-level and low-level modules used in HRM/TRM
- **Skip Connections**: Uses skip connections from earlier timesteps to access information across different timescales, replacing the hierarchical cycles of HRM/TRM
- **Truncated Backpropagation**: Enables efficient training with many iterations by only computing gradients through the last few iterations
- **Simplified Design**: Reduces architectural complexity while maintaining core recursive reasoning capability

## Motivation

Hierarchical Reasoning Models (HRM) and Tiny Recursive Models (TRM) achieve strong performance on challenging reasoning tasks by maintaining two separate carryover states (`z_L` and `z_H`) that operate at different timescales. However, the necessity of this dual-state architecture remains unclear.

SRM is based on the hypothesis that the benefit of `z_H` in HRM/TRM stems not from representing fundamentally different information, but rather from providing access to information from earlier timesteps—a function that can be equivalently achieved through skip connections. By replacing the hierarchical architecture with skip connections, SRM achieves comparable performance with a simpler design.

## How SRM Works

SRM maintains a single state `z` and performs `N` iterations of a recursive core function `f`. At each iteration, the model computes a context vector from an earlier state (typically the initial state `z^0`), which is then added to the input before applying the recursive core:

```
context = f(z^0)  or  f_new(z^0)  (transformed skip connection)
z^i = f(z^{i-1}, input + context)
```

The model uses truncated backpropagation, where the first `(N - T)` iterations run without gradients, and only the last `T` iterations have gradients enabled. This approach:
- Reduces memory requirements from `O(N)` to `O(T)`
- Allows training with many iterations while maintaining computational efficiency
- Empirically works well even with very small `T` (e.g., `T = 2` or `T = 3`)

### Architecture Components

1. **Input Embedding Network** `f_I(·)`: Projects inputs into a working representation
2. **Recursive Core Function** `f(·)`: Updates the state (implemented as a transformer or MLP block)
3. **Output Head** `f_O(·)`: Produces predictions from the final state

### Context Types

SRM supports different context computation strategies:
- `context_zL0`: Uses initial `z_L` state
- `context_fzL0`: Uses `f(z_L0)` - transformed initial `z_L`
- `context_zH0`: Uses initial `z_H` state (for equivalence with TRM H_cycles=1)
- `context_fzH0`: Uses `f(z_H0)` - transformed initial `z_H`

## Key Differences from TRM

1. **Single vs. Dual State**: SRM maintains only one state `z`, while TRM maintains both `z_L` and `z_H`
2. **Skip Connections vs. Hierarchical Cycles**: SRM uses skip connections to access earlier states, while TRM uses high-level cycles where `z_H` is updated less frequently
3. **No H_cycles**: SRM only uses L_cycles iterations, eliminating the nested H/L loop structure
4. **Simplified Forward Pass**: Single loop structure instead of nested loops

## Requirements

- Python 3.10 (or similar)
- CUDA 12.6.0 (or similar)

```bash
pip install --upgrade pip wheel setuptools
pip install --pre --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu126
pip install -r requirements.txt
pip install --no-cache-dir --no-build-isolation adam-atan2
wandb login YOUR-LOGIN  # Optional: for Weights & Biases logging
```

## Dataset Preparation

```bash
# ARC-AGI-1
python -m dataset.build_arc_dataset \
  --input-file-prefix kaggle/combined/arc-agi \
  --output-dir data/arc1concept-aug-1000 \
  --subsets training evaluation concept \
  --test-set-name evaluation

# ARC-AGI-2
python -m dataset.build_arc_dataset \
  --input-file-prefix kaggle/combined/arc-agi \
  --output-dir data/arc2concept-aug-1000 \
  --subsets training2 evaluation2 concept \
  --test-set-name evaluation2

# Sudoku-Extreme
python dataset/build_sudoku_dataset.py \
  --output-dir data/sudoku-extreme-1k-aug-1000 \
  --subsample-size 1000 \
  --num-aug 1000

# Maze-Hard
python dataset/build_maze_dataset.py
```

## Usage

The SRM model can be configured with additional parameters compared to TRM:

```python
config = {
    # Standard configuration
    "L_cycles": 3,  # Number of recursive iterations
    "context_type": "context_zH0",  # Context computation strategy
    "carry_type": "zH_final_feat",  # How to handle z_H
    "truncBP_n": 2,  # Number of iterations with gradients enabled
    # ... other standard config parameters ...
}
```

## Experiments

Example training command for Sudoku-Extreme:

```bash
run_name="pretrain_srm_sudoku"
python pretrain.py \
  arch=srm \
  data_paths="[data/sudoku-extreme-1k-aug-1000]" \
  evaluators="[]" \
  epochs=50000 \
  eval_interval=5000 \
  lr=1e-4 \
  puzzle_emb_lr=1e-4 \
  weight_decay=1.0 \
  puzzle_emb_weight_decay=1.0 \
  arch.L_layers=2 \
  arch.L_cycles=6 \
  arch.context_type=context_fzL0 \
  arch.truncBP_n=2 \
  +run_name=${run_name} \
  ema=True
```

## Results

Experiments on Sudoku solving demonstrate that:
- Skip connections with transformed states (via `f(z)` or `f_new(z)`) can match TRM baseline performance
- Truncated backpropagation through just 2-3 iterations is sufficient for effective training
- The simplified architecture maintains core recursive reasoning capability while reducing complexity

## Implementation Notes

The SRM implementation is located in `models/recursive_reasoning/srm.py`. For detailed implementation notes and equivalence with TRM, see the code comments and documentation.

## References

This codebase is adapted from Tiny Recursive Models (TRM). If you find this work useful, please consider citing the relevant papers:

- Simple Recursive Model (SRM) - [Simple Recursive Model: Simplified, Single-State Reasoning with Skip Connections](https://osf.io/h2xm7)
- Tiny Recursive Model (TRM): [Less is More: Recursive Reasoning with Tiny Networks](https://arxiv.org/abs/2510.04871)
- Hierarchical Reasoning Model (HRM): [Hierarchical Reasoning Model](https://arxiv.org/abs/2506.21734)

## License

See LICENSE file for details.
