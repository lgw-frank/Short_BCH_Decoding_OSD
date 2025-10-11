# Training Data Generation Module Guide

## Overview
Generates training data using standard parity-check matrix.

## Configuration

### Command Line Arguments (Line 17 of `Main_train.py`)
```python
sys.argv = "python 2.6 2.6 100 100 BCH_63_45_3_strip.alist".split()
```

### Codeword Settings (Line 30)
```python
GL.set_map('ALL_ZEROS_CODEWORD_TRAINING', False)
```

## Parameter Details
- **SNR**: 2.6-2.6 dB (single point)
- **Batch Configuration**: 100 batches with mini-batch size 100
- **Matrix**: Standard (non-optimized) parity-check matrix
- **Codewords**: Various non-allzero codewords with AWGN channel noise

## Execution
1. Click **Run** in `Main_train.py`
2. Generates training data using generator matrix inferred from parity-check matrix
3. Stores named training data in designated directory

## Features
- Uses generator matrix to encode non-zero messages
- Applies AWGN channel noise simulation
- Arguments can be customized as needed