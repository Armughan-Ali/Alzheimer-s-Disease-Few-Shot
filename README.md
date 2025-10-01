
# Hierarchical Attention-Guided Few-Shot Learning for Alzheimer's Disease Classification

This repository contains an implementation of the paper **"A Hierarchical Attention-Guided Few-Shot Learning Framework for Alzheimer's Disease Classification"**. The proposed framework addresses challenges in Alzheimer’s Disease (AD) classification from MRI scans, using hierarchical attention mechanisms combined with few-shot learning to improve the accuracy of AD diagnosis, especially under limited data conditions.

## Table of Contents

- [Installation](#installation)
- [Project Structure](#project-structure)
- [Usage](#usage)
  - [Preprocessing](#preprocessing)
  - [Attention-Guided Feature Representation](#attention-guided-feature-representation)
  - [Few-Shot Learning](#few-shot-learning)
  - [Model Training and Evaluation](#model-training-and-evaluation)
  - [Visualization](#visualization)
- [Example](#example)
- [Conclusion](#conclusion)

## Installation

Clone the repository and install the required dependencies.

```bash
git clone https://github.com/yourusername/alzheimers-disease-classification.git
cd alzheimers-disease-classification
```

Create a virtual environment (optional but recommended):

```bash
python3 -m venv venv
source venv/bin/activate  # On Windows use `venv\Scriptsctivate`
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

### Requirements

- Python 3.8+
- PyTorch 2.1.0 (with CUDA support)
- scikit-learn
- imbalanced-learn
- OpenCV
- numpy
- matplotlib

## Project Structure

```plaintext
project/
│
├── preprocessing/
│   ├── skull_stripping.py            # Skull stripping to isolate brain regions
│   ├── gaussian_filtering.py         # Gaussian filtering for noise reduction
│   └── smote_enn.py                 # SMOTE-ENN for class balancing
│
├── attention/
│   ├── region_specific_attention_block.py    # RSAB for region-specific attention
│   ├── channel_recalibration_block.py        # CRB for channel recalibration
│   └── hierarchical_fusion_block.py           # HFB for fusion of RSAB and CRB
│
├── few_shot_learning/
│   └── few_shot_setup.py              # Few-shot learning setup with episodic training
│
├── model_training/
│   └── train_model.py                # Training and evaluation of the model
│
├── visualization/
│   └── grad_cam.py                   # Grad-CAM for visualizing model's attention
│
└── main.py                           # Main script to run the entire pipeline
```

## Usage

### 1. **Preprocessing MRI Data**

The preprocessing module includes the following steps:

- **Skull Stripping**: Removes the skull and non-brain regions from MRI scans using an adaptive median-Otsu thresholding method. 
- **Noise Reduction**: A Gaussian filter is applied to smooth the MRI images and reduce noise.
- **Class Balancing**: The SMOTE-ENN algorithm is used to balance class distributions, especially for underrepresented classes like "Moderate Dementia".

Example usage for skull stripping:

```bash
python preprocessing/skull_stripping.py
```

### 2. **Attention-Guided Feature Representation**

This step focuses on enhancing feature extraction using attention mechanisms:

- **Region-Specific Attention Block (RSAB)**: Applied to focus on spatially important brain regions.
- **Channel Recalibration Block (CRB)**: Used to refine the channel-wise features to emphasize disease-relevant biomarkers.
- **Hierarchical Fusion Block (HFB)**: Fuses features from both RSAB and CRB to capture comprehensive representations.

Run the following command to test the RSAB and CRB blocks:

```bash
python attention/region_specific_attention_block.py
```

### 3. **Few-Shot Learning**

We implement a few-shot learning framework, where the model is trained on a small number of examples per class. This approach mimics real-world clinical scenarios where labeled data is scarce.

To create an episodic setup for few-shot learning:

```bash
python few_shot_learning/few_shot_setup.py
```

### 4. **Model Training and Evaluation**

This step involves training the model using the preprocessed data and attention-guided feature representations. You can train the model using the following script:

```bash
python model_training/train_model.py
```

### 5. **Visualization**

Grad-CAM is used to visualize the model's attention on the MRI scans. The attention maps help identify which regions of the brain are contributing to the classification decision.

Run the following command to generate Grad-CAM visualizations:

```bash
python visualization/grad_cam.py
```

---

## Example

To run the entire pipeline, use the following script:

```bash
python main.py
```

This will execute the preprocessing, model training, and evaluation steps in sequence.

## Conclusion

This project provides a robust framework for Alzheimer's disease classification using MRI scans. By leveraging hierarchical attention-guided feature representations and few-shot learning, the model performs well even under limited data conditions, making it suitable for real-world clinical deployment.




