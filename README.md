# Decoupling Scale and Pattern: A Unified Framework for Time Series Forecasting

This repository contains the official implementation of **Decoupling Scale and Pattern Forecasting (DSPF)**, a novel unified framework for time series forecasting that explicitly separates the pattern forecasting and scale forecasting using separated specialized modules.

## 📖 Paper

**Title:** [Decoupling Scale and Pattern: A Unified Framework for Time Series Forecasting](figures/DSPF%20paper.pdf)  
**Conference:** 2025 International Conference on Advanced Mechatronic Systems (ICAMechS)  
**Authors:** Shangjiong Wang, Zhihong Man, Zhenwei Cao, Jinchuan Zheng, Zhikang Ge

## 🎯 Key Contributions
- **Theoretical Analysis**: A comprehensive theoretical analysis of RevIN and its variants, revealing the problematic coupling between scale and pattern prediction in existing methods and its limitations.
- **Unified Framework**: Proposes a unified framework to decouple scale and pattern prediction in time series forecasting.
- **Multiple Normalization Strategies**: Implements and compares our proposed DSPF with various RevIN variants including SIN.
- **Comprehensive Evaluation**: Extensive experiments on multiple datasets demonstrating superior performance
- **Modular Architecture**: Clean, well-organized codebase with separate layer implementations for different normalization strategies.

## 🏗️ Framework Overview

The pictures below are extracted from our [Presentation slides](figures/DSPF_Shangjiong%20Wang_0919.pdf).

![DSPF Framework](figures/DSPF.jpeg)

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- PyTorch 2.3.1+
- CUDA 12.1.0+ (optional, for GPU acceleration)

Match CUDA/PyTorch versions per your environment.
### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/swang-song/DSPF.git

   cd DSPF
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **For detailed pytorch environment setup**, please refer to [EnvironmentSetup.md](https://github.com/swang-song/VE/blob/main/EnvironmentSetup.md)

### Data Preparation

Download the datasets from [Google Drive](https://drive.google.com/file/d/1l51QsKvQPcqILT3DwfjCgx8Dsg2rpjot/view?usp=drive_link) and organize them as follows:

```
dataset/
├── Solar/
│   └── solar_AL.txt
└── weather/
    └── weather.csv
```

### Model Training

Run the code to train the models:

```bash
bash ./scripts/iTransformer_decouple_plot.sh
```

## 📊 Model Comparison and Visualization

### Download Pre-trained Models

Download the [trained models](https://drive.google.com/file/d/1HLLIMpUgkuuS6Wzd4XxhzwjN9Emb4t4S/view?usp=drive_link) and organize them as follows:

```
results/
└── checkpoints/
    ├── solar_96_720_Decouple_mlp3_norm0_time1_ve1_dim256_0/
    ├── solar_96_720_RevIN_mean_only_0/
    ├── solar_96_720_RevIN_no_affine_0/
    ├── solar_96_720_RevIN_with_affine_0/
    ├── solar_96_720_SIN_0/
    ├── weather_96_720_Decouple_mlp4_norm1_time1_ve1_dim256_0/
    ├── weather_96_720_RevIN_mean_only_0/
    ├── weather_96_720_RevIN_no_affine_0/
    ├── weather_96_720_RevIN_with_affine_0/
    └── weather_96_720_SIN_0/
```

### Generate Visualization Results

1. **Modify the training flag** in the **3rd** line of `scripts/iTransformer_decouple_plot.sh`:
   ```bash
   is_training=0  # Change from 1 to 0
   ```

2. **Run the visualization script:**
   ```bash
   bash ./scripts/iTransformer_decouple_plot.sh
   ```

This will generate comparison plots showing the performance between our DSPF and other RevIN strategies.

## 🧪 Available Normalization Strategies

Our code supports multiple normalization strategies, including several RevIN variants and our DSPF.

- **RevIN (Reversible Instance Normalization)**
  - [`RevIN_no_affine`](https://arxiv.org/pdf/2205.14415): Without learnable affine parameters
  - [`RevIN_with_affine`](https://openreview.net/pdf?id=cGDAkQo1C0p): With learnable affine parameters  
  - [`RevIN_mean_only`](https://arxiv.org/pdf/2405.00946): Only mean normalization

- **[SIN](https://openreview.net/pdf?id=cUMOVfOIve) (Selective Instance Normalization)**
  - Advanced RevIN_mean_only variant with selective component selection

- **[DecoupleScalePattern](figures/DSPF%20paper.pdf) (Our Proposed DSPF Method)**
  - Novel approach that explicitly decouples scale and pattern information
  - Configurable MLP layers and embedding dimensions




## 📁 Project Structure
Our DSPF layer is implemented at
```
DSPF/
├── layers/
│   ├── DecoupleScalePattern.py  # Our proposed layer
│   └── ...
```


## 📞 Contact

If you have any questions or suggestions, feel free to contact:
- **Shangjiong Wang** (shangjiongwang@swin.edu.au)

## 🙏 Acknowledgments

We appreciate the useful code provided by the following GitHub repository:
- [iTransformer](https://github.com/thuml/iTransformer) - The base implementation for our framework

## 📚 Citation

If you find this repository useful, please cite our paper:

```bibtex
@inproceedings{wang2025decoupling,
  title = {Decoupling Scale and Pattern: A Unified Framework for Time Series Forecasting},
  author = {Wang, Shangjiong and Man, Zhihong and Cao, Zhenwei and Zheng, Jinchuan and Ge, Zhikang},
  booktitle={2025 International Conference on Advanced Mechatronic Systems (ICAMechS)},
  pages={126--131},
  year={2025}
}
```