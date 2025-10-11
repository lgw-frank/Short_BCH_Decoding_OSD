# DL OSD Testing Module Guide

## Overview
Processes failed NMS decoding sequences from the BCH_63_testing module using DIA-enhanced OSD.

## Configuration

### Command Line Arguments (Line 13 of `Main_DL_OSD.py`)
```python
sys.argv = "python 0.0 3.5 8 100 4 BCH_63_45_3_strip.alist NMS-1".split()
```

### DIA Model Switch (Line 17)
```python
DIA = True  # Enables DIA model for enhanced reliability metrics
```

### OSD Order Parameter (`globalmap.py` Line 49)
```python
set_map('threshold_order', 1)  # Order p for OSD
```

## Parameter Details
- **SNR Range**: 0.0-3.5 dB across 8 points
- **DIA Switch**: Toggle to identify DIA model effectiveness
- **OSD Order**: Higher values increase complexity due to more error patterns

## Execution
1. Run `Main_DL_OSD.py`
2. Processes failed NMS sequences sequentially
3. Applies DIA model and conventional OSD

## Notes
- Set `DIA = False` to feed original inputs directly to OSD
- Higher `threshold_order` significantly increases computational complexity