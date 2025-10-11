# Short BCH Decoding with OSD

A comprehensive framework for parallel decoding of Normalized Min-Sum (NMS) algorithms applied to BCH codes, featuring hybrid NMS+DIA+OSD architecture.

## 📚 Related Publications

### BCH Codes with NMS Decoding
**Effective Application of Normalized Min-Sum Decoding for BCH Codes**  
[arXiv:2412.20828](https://arxiv.org/abs/2412.20828)

### Hybrid Architecture
**Iterative Decoding of Short BCH Codes and its Post-processing**  
[arXiv:2411.13876](https://arxiv.org/abs/2411.13876)

## 🏗️ Project Structure

### Supported Code Lengths
- **BCH(63)**: Primary implementation
- **BCH(127)**: Extensible configuration

### Core Modules

#### For BCH(63):
```
Training_data_gen_63/     # Training data generation
Testing_data_gen_63/      # Testing data generation  
BCH_63_training/          # NMS parameter optimization
BCH_63_testing/           # NMS decoding testing
```

#### For BCH(127):
Simply replace '63' with '127' in directory names and update corresponding arguments and parity-check matrices.

## 🔄 Workflow Pipeline

### Training Route
1. **`Training_data_gen_63`** → Generates initial training data files
2. **`BCH_63_training`** → Optimizes NMS parameters and generates DIA training data
3. **`DL_Training`** → Trains DIA model using output from step 2

### Testing Route
4. **`Testing_data_gen_63`** → Generates testing data across multiple SNR points
5. **`BCH_63_testing`** → Produces testing results and captures NMS decoding failures
6. **`DL_OSD_Testing`** → Applies trained DIA model and OSD post-processing to decoding failures

## ✨ Key Features

- **Hybrid Architecture**: NMS + DIA + OSD integration
- **Low Complexity**: Efficient decoding with minimal computational overhead
- **Low Latency**: Optimized for real-time applications
- **High Performance**: Enhanced decoding capability
- **Noise Variance Independence**: Robust performance across varying channel conditions

## 🛠️ Installation & Requirements

### Required Packages
```bash
galois
pickle
collections
tensorflow 2.X
```

### Environment
- **IDE**: Spyder 5.2.2
- **Python**: 3.7
- **TensorFlow**: 2.X

## 🚀 Quick Start

### For BCH(63)
1. Navigate to respective modules in order
2. Execute modules following the workflow pipeline
3. Ensure proper file dependencies between modules

### For BCH(127)
1. Update directory names (replace '63' with '127')
2. Modify arguments to match BCH(127) specifications
3. Substitute corresponding parity-check matrices
4. Execute using the same codebase

## 📝 Notes

- Code modifications are not required when switching between BCH(63) and BCH(127)
- Ensure proper parity-check matrix files are provided for each code length
- Module execution order is critical for proper data flow
- All modules include detailed usage instructions in their respective directories

## 🔧 Configuration

Each module contains configuration files for:
- SNR point settings
- Batch size parameters
- Training iterations
- Model parameters

Refer to individual module documentation for specific configuration details.

