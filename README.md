# Short BCH Decoding with OSD

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![arXiv](https://img.shields.io/badge/arXiv-2412.20828-b31b1b.svg)](https://arxiv.org/abs/2412.20828)
[![Python 3.7](https://img.shields.io/badge/Python-3.7-blue.svg)](https://www.python.org/)
[![TensorFlow 2.X](https://img.shields.io/badge/TensorFlow-2.X-FF6F00.svg)](https://www.tensorflow.org/)

A comprehensive framework for parallel decoding of Normalized Min-Sum (NMS) algorithms applied to BCH codes, featuring a hybrid NMS + DIA + OSD architecture.

> **📋 Usage Recommendation**
>
> Strongly recommend reading `How_to_use_it.md` in each module/package to understand the inputs, outputs, and main functionality.

---

## ⚖️ License and Patent Notice

This project is released under the **MIT License**. However, please note that specific algorithmic implementations within the codebase are protected by Chinese Patent:

- **ZL 2024 1 1666758.9**

The open-source license **does not grant** rights for commercial use of these patented technologies. Separate commercial licensing is required.

> 本项目基于 **MIT 许可证**开源。请注意，代码中的特定算法实现受中国专利保护：
> - **ZL 2024 1 1666758.9**
>
> 开源许可证**未授予**这些专利技术的商业使用权。商业用途需要单独授权。

**For details, please see:** [`LICENSE`](LICENSE) and [`PATENT`](PATENT)  
**详情请参阅：** [`LICENSE`](LICENSE.zh-CN) 和 [`PATENT`](PATENT.zh-CN) 文件

---

## 📚 Related Publications

This implementation accompanies the research published in **IEEE Communications Letters**:

### Journal Publication
- **Paper**: [Effective Application of Normalized Min-Sum Decoding for Short BCH Codes](https://ieeexplore.ieee.org/abstract/document/11048551/)
- **Journal**: IEEE Communications Letters

### Preprints
- **BCH Codes with NMS Decoding**: [Effective Application of Normalized Min-Sum Decoding for BCH Codes](https://arxiv.org/abs/2412.20828)
- **Hybrid Architecture**: [Iterative Decoding of Short BCH Codes and its Post-processing](https://arxiv.org/abs/2411.13876)

---

## 🏗️ Project Structure

### Supported Code Lengths
- **BCH(63)**: Primary implementation with complete workflow
- **BCH(127)**: Extensible configuration with parameter adjustments

### Core Modules

#### For BCH(63):
```
Training_data_gen_63/     # Training data generation
Testing_data_gen_63/      # Testing data generation  
BCH_63_training/          # NMS parameter optimization & matrix enhancement
BCH_63_testing/           # NMS decoding testing & failure collection
DL_Training/              # DIA neural network model training
DL_OSD_Testing/           # OSD post-processing with DIA enhancement
```

#### For BCH(127):
Simply replace '63' with '127' in directory names and update corresponding arguments and parity-check matrices. No code modifications required.

---

## 🔄 Workflow Pipeline

### Training Route
1. **`Training_data_gen_63`** → Generates initial training data files with AWGN channel simulation
2. **`BCH_63_training`** → Optimizes NMS parameters and parity-check matrix; generates DIA training data
3. **`DL_Training`** → Trains DIA model using iterative decoding trajectories from step 2

### Testing Route
4. **`Testing_data_gen_63`** → Generates testing data across multiple SNR points with proportional sizing
5. **`BCH_63_testing`** → Produces testing results and captures NMS decoding failures
6. **`DL_OSD_Testing`** → Applies trained DIA model and OSD post-processing to decoding failures

---

## ✨ Key Features

- **🧠 Hybrid Architecture**: Seamless NMS + DIA + OSD integration
- **⚡ Low Complexity**: Efficient decoding with minimal computational overhead
- **🚀 Low Latency**: Optimized for real-time applications
- **🎯 High Performance**: Enhanced decoding capability through learned reliability metrics
- **🌊 Noise Variance Independence**: Robust performance across varying channel conditions

---

## 🛠️ Installation & Requirements

### Required Python Packages
```bash
galois
pickle
collections
tensorflow>=2.0.0
```

### Development Environment
- **IDE**: Spyder 5.2.2 (recommended)
- **Python**: 3.7
- **TensorFlow**: 2.X
- **Platform**: Windows 10 with Anaconda

---

## 🚀 Quick Start

### For BCH(63) Implementation
1. **Navigate to respective modules** in the specified order
2. **Execute modules sequentially** following the workflow pipeline
3. **Ensure file dependencies** are maintained between modules
4. **Check individual module documentation** for specific configuration requirements

### For BCH(127) Adaptation
1. **Update directory names** (replace '63' with '127')
2. **Modify command-line arguments** to match BCH(127) specifications
3. **Substitute corresponding parity-check matrices**
4. **Execute using the same codebase** without modifications

---

## ⚙️ Configuration

Each module contains dedicated configuration files for:

- **SNR point settings** and distributions
- **Batch size parameters** and data proportions
- **Training iterations** and termination criteria
- **Model parameters** and optimization settings
- **Matrix optimization** hyperparameters

Refer to individual module documentation in each directory for specific configuration details.

---

## 📝 Important Notes

- **🔧 No Code Changes**: Seamless switching between BCH(63) and BCH(127) without code modifications
- **📁 Matrix Files**: Ensure proper parity-check matrix files are provided for each code length
- **⏱️ Execution Order**: Module execution sequence is critical for proper data flow
- **📊 Documentation**: All modules include detailed `How_to_use_it.md` instructions
- **🔍 Parameter Tuning**: Hyperparameters can be adjusted based on specific requirements

---

## 🤝 Contributing

For bug reports, feature requests, or contributions, please open an issue or submit a pull request following the project's guidelines.

## 📧 Contact

For technical questions regarding the implementation, please refer to the documentation in each module. For patent licensing inquiries, please contact the authors directly.
