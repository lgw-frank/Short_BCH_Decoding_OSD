# DL Training Module Guide

## Overview
Optimizes the Decoding Information Aggregation (DIA) neural network model.

## Configuration

### Matrix Settings (`globalmap.py`)
```python
set_map('regular_matrix', True)
set_map('generate_extended_parity_check_matrix', False)  # Use standard parity-check matrix
```

### Training Hyperparameters (`globalmap.py`)
```python
set_map('initial_learning_rate', 0.001)
set_map('decay_rate', 0.95)
set_map('decay_step', 500)
set_map('termination_step', 2000)
```

## Execution
1. Click **Run** in `Main_DL.py`
2. Optimizes the DIA model
3. Saves the trained model
4. Prints effect on erroneous bits distribution in Most Reliable Basis (MRB)

## Output
- Trained DIA model for testing module
- Analysis of MRB error distribution improvements