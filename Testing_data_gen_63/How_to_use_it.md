# Testing Data Generation Module Guide

## Overview
Generates testing data files across multiple SNR points.

## Configuration

### Command Line Arguments (Line 23 of `Main_test.py`)
```python
sys.argv = "python 0.0 3.5 8 100 100 BCH_63_45_3_strip.alist".split()
```

### Data Distribution (Line 51)
```python
GL.set_map('portion_dis', '0.1 0.1 0.3 0.3 0.3 0.5 0.5 0.5 0.6 0.6 0.75 0.75 1')
```

## Parameter Details
- **SNR Range**: 0.0-3.5 dB across 8 evenly distributed points
- **Batch Configuration**: 100 batches with mini-batch size 100 at 3.5 dB
- **Proportional Sizing**: Data sizes for other SNR points follow `portion_dis` ratios

## Execution
1. Click **Run** in `Main_test.py`
2. Generates testing data files
3. Stores files in designated directory

## Output
- Multiple testing data files for different SNR points
- Files sized proportionally according to distribution settings