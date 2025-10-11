# BCH(63) Training Module Guide

## Overview
This module serves a dual purpose:
1. Optimizes the standard parity-check matrix into a reduced-density redundant matrix
2. Optimizes the single parameter of Normalized Min-Sum (NMS) decoding

## Configuration

### Command Line Arguments (Line 14 of `BCH_63_training.py`)
```python
sys.argv = "python 2.6 2.6 100 100 4 BCH_63_45_3_strip.alist NMS-1".split()
```

### Argument Details
- **SNR**: 2.6-2.6 dB (single point)
- **Batch Configuration**: 100 batches with mini-batch size 100
- **Maximum Iterations**: 4
- **NMS Type**: NMS-1 (single parameter training)

### Matrix Optimization Parameters (`fill_matrix_info.py`)
```python
initial_temp = 1000      # Simulated annealing initial temperature
cooling_rate = 0.995     # Cooling rate
num_iterations = 3000    # Iteration count
beta = 1                 # Balance factor between 4-cycles and row weight variation
```

### Matrix Optimization Switches (`globalmap.py`)
```python
set_map('regular_matrix', False)
set_map('generate_extended_parity_check_matrix', True)  # Turn OFF after optimization
```

## Features
- **Revised NMS-1** in `ms_decoder_dense.py` uses three automorphism permutations
- Inputs are packed and unpacked after each iteration for hard-decision making

## Execution
1. Click **Run** in `BCH_63_training.py`
2. Optimizes parity-check matrix first (if configured)
3. Then optimizes NMS-1 parameters
4. Saves iterative decoding trajectories of failed NMS decodings

## Output
- Optimized parity-check matrix for other modules
- Failed decoding records for DIA neural network training