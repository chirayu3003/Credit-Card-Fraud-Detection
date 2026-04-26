<div align="center">
  <h1>💳 Advanced Credit Card Fraud Detection</h1>
  <p><strong>A Hybrid Machine Learning & Deep Learning Anomaly Detection Pipeline</strong></p>
  
  <p>
    <img src="https://img.shields.io/badge/Python-3.8+-blue.svg" alt="Python">
    <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-orange.svg" alt="PyTorch">
    <img src="https://img.shields.io/badge/scikit--learn-Machine%20Learning-yellow.svg" alt="scikit-learn">
    <img src="https://img.shields.io/badge/Status-Complete-brightgreen.svg" alt="Status">
  </p>
</div>

---

## 📖 Overview
This repository presents a robust, end-to-end machine learning pipeline for detecting credit card fraud. The pipeline is designed to handle highly imbalanced fraud datasets by combining anomaly detection with supervised learning. It implements an advanced **Hybrid Modeling Approach**, combining traditional tree-based ensemble methods (Primary Models) with deep learning anomaly detection architectures (Secondary Models).

The pipeline evaluates **25 distinct hybrid combinations** across 5 datasets, applying rigorous statistical significance testing (McNemar Test, Iman-Davenport extension of the Friedman Test) to provide a comparative performance evaluation between hybrid approaches and standalone baseline models.

## ✨ Key Features
* **Hybrid ML + Deep Learning Architecture:** Merges unsupervised anomaly detection with supervised classification.
* **25 Model Combinations:** Extensive empirical testing across various algorithm pairings.
* **5 Distinct Datasets:** Evaluated on multiple real-world and synthetic financial scenarios.
* **Statistical Validation:** Pairwise (McNemar) and global (Friedman) statistical testing.
* **Advanced Evaluation Metrics:** Expected Calibration Error (ECE), Matthews Correlation Coefficient (MCC), KS Statistic, Brier Score, and more.

## 🛠️ Tech Stack
* **Python**
* **PyTorch**
* **Scikit-learn**
* **NumPy, Pandas**
* **Matplotlib / Seaborn**

## 🏗️ Architecture & Methodology
* **Deep Learning Anomaly Detection (Secondary Models):** Utilizes PyTorch implementations of Autoencoders (AE), Variational Autoencoders (VAE), Deep Autoencoding Gaussian Mixture Models (DAGMM), and Deep SVDD.
* **Ensemble Classifiers (Primary Models):** Leverages HistGradientBoosting, ExtraTrees, GradientBoosting, and RandomForests for primary classification.
* **Hybrid Fusion:** The pipeline extracts anomaly scores from the deep learning models and seamlessly incorporates them as engineered features into the tree-based ensembles, allowing the final classifier to recognize complex fraud patterns more effectively.

## 🏆 Key Results

* **Best Overall Model (Across All Datasets):** M4 (Random Forest) + M6 (Isolation Forest)  
* **Average Rank:** 4.9 (Rank 1 out of 25 combinations)  

* **Best Model on Dataset 1 (ROC):** M3 + M8  

* **Friedman Test P-Value:** `0.1178`  

* **Conclusion:** While the Friedman test indicates no statistically significant difference across all algorithms globally (p > 0.05), the hybrid models consistently demonstrated strong empirical performance and top-tier rankings across multiple datasets. This is particularly important in fraud detection, where small improvements in ranking can significantly impact real-world financial risk.

## 📊 Datasets Evaluated
To ensure robustness across varied real-world scenarios, the pipeline was benchmarked against 5 distinct credit card fraud datasets. 

| Dataset | Description | Transactions | Source Link |
|---------|-------------|--------------|-------------|
| **Dataset 1** | Synthetic Fraud Transactions | ~6.3M | [Kaggle Link](https://www.kaggle.com/datasets/dylanmoraes/credit-card-fraud-dataset) |
| **Dataset 2** | Imbalanced Fraud Transactions | 10k | [Kaggle Link](https://www.kaggle.com/datasets/miadul/credit-card-fraud-detection-dataset) |
| **Dataset 3** | 2023 European Cardholders | ~550k | [Kaggle Link](https://www.kaggle.com/datasets/nelgiriyewithana/credit-card-fraud-detection-dataset-2023) |
| **Dataset 4** | 2013 European Cardholders | ~284k | [Kaggle Link](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) |
| **Dataset 5** | Simulated 2019-2020 Transactions | ~1.8M | [Kaggle Link](https://www.kaggle.com/datasets/kartik2112/fraud-detection) |

> *Note: The raw data files are excluded from this repository due to GitHub size constraints. To run the pipeline locally, download the data from the links above and place them in respective `data set X/` folders.*

## 📈 Evaluation & Statistical Testing
Comprehensive model evaluation involves rigorous performance quantification and statistical validation:
- **Advanced Metrics:** Computes Expected Calibration Error (ECE), Brier Score, KS Statistic, AUC, F1-Score, MCC, and custom Cost/Profit matrices.
- **McNemar's Test:** Pairwise contingency testing for prediction significance.
- **Iman-Davenport / Friedman Test:** Global ranking and statistical significance testing of the 25 models across all 5 datasets to establish algorithmic performance hierarchies.

## 📸 Visualizations
*(Below are placeholders for sample visualizations generated by the pipeline)*

| Receiver Operating Characteristic (ROC) | Precision-Recall (PR) Curve |
| :---: | :---: |
|<img width="1974" height="1525" alt="roc_curve_dataset1" src="https://github.com/user-attachments/assets/ec0250ab-ccf1-4e8c-99bf-a71e3dac8017" />
 | <img width="2434" height="1515" alt="pr_curves_all_datasets" src="https://github.com/user-attachments/assets/1f38f150-af5a-4cfb-b06e-de2a07daa5a0" />
 |

| Confusion Matrix |
| :---: |
| <img width="2879" height="632" alt="confusion_matrix_best_model" src="https://github.com/user-attachments/assets/4fe4314f-1b9e-4689-b758-2e1d585de6ce" />
 |

## 📂 Project Structure
```text
├── preprocess_datasets.py        # Data cleaning, normalization, and splits
├── hybrid_model_pipeline.py      # Core deep learning and ensemble architectures
├── compute_metrics.py            # Global metric evaluation & Friedman Testing
├── recompute_mcnemar.py          # Pairwise McNemar significance testing
├── generate_roc_curves.py        # ROC Curve visualizations
├── generate_pr_curves.py         # Precision-Recall visualizations
├── generate_confusion_matrices.py# Hit/miss classification analysis
└── requirements.txt              # Dependency management
```

## 🚀 Quick Start

**1. Clone the repository & install dependencies**
```bash
git clone https://github.com/your-username/credit-card-fraud-detection.git
cd credit-card-fraud-detection
pip install -r requirements.txt
```

**2. Setup Data**
Download the datasets from the links provided above and place them into folders named `data set 1/`, `data set 2/`, etc.

**3. Run the Pipeline**
```bash
python preprocess_datasets.py
python hybrid_model_pipeline.py
python compute_metrics.py
```
