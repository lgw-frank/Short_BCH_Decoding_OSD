# BCH(63) Testing Module Guide

## Overview
This module performs NMS-1 decoding on test data and collects decoding failures for subsequent post-processing.

## Configuration

### Key Parameters (Lines 36-38 of `bch_63_testing.py`)
```python
GL.set_map('decoding_threshold', 3000)        # Maximum decoding errors to collect
GL.set_map('regular_matrix', False)           # Use existing optimized parity-check matrix
GL.set_map('generate_extended_parity_check_matrix', False)
```

### Parameter Details
- **`decoding_threshold`**: Stops collection after 3000 decoding errors
- **`regular_matrix`**: Uses pre-optimized parity-check matrix for NMS-1 decoding
- **Optimized NMS parameter** is inherited from the corresponding training module

## Execution
1. Click the **Run** button in `bch_63_testing.py`
2. The module sequentially decodes each data file
3. Failed decoding sequences are saved in designated files for post-processing

## Output
- Files containing failed decoding sequences for downstream modules