
# Credit Card Fraud Detection
### The credit_card_fraud_final_report.pdf contains more details for the project
## Project Overview

This project evaluates machine learning algorithms for credit card fraud detection, with a focus on class imbalance, model generalization, and differential privacy.

We reproduce selected machine learning experiments from an existing research paper and extend the analysis by implementing class balancing techniques, optimizing decision thresholds, and evaluating model performance under privacy-preserving feature perturbation.

## Reference Paper

**Credit Card Fraud Detection Using State-of-the-Art Machine Learning and Deep Learning Algorithms**

Alarfaj et al., IEEE Access, 2022.

[Read the original paper](https://doi.org/10.1109/ACCESS.2022.3166891)

Our reproduction focuses on four machine learning algorithms evaluated in the original paper:

- Logistic Regression (LR)
- K-Nearest Neighbors (KNN)
- Decision Tree (DT)
- Random Forest (RF)

### Reference GitHub Repository

The following repository was used as a reference for the baseline implementation:

[Credit Card Fraud Detection Repository](https://github.com/G5Vicky/Credit_card_fraud_detection_repo)

## Datasets

This project uses two fraud detection datasets to evaluate model performance and generalization across different data distributions.

### 1. European Credit Card Fraud Dataset (ULB)

[Download the ULB dataset from Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/data)

Download the CSV file and place it in `data/ulb/`. Retain its original filename:

- `creditcard.csv`

### 2. IEEE-CIS Fraud Detection Dataset

[Download the IEEE-CIS dataset from Kaggle](https://www.kaggle.com/competitions/ieee-fraud-detection/data)

Download the two training CSV files and place them in `data/ieee/`. Retain their original filenames:

- `train_identity.csv`
- `train_transaction.csv`

### Data Directory Structure

Create the following directory structure locally after downloading the datasets:

```text
data/
├── ulb/
│   └── creditcard.csv
└── ieee/
    ├── train_identity.csv
    └── train_transaction.csv
```

The datasets must be downloaded separately and are not included in the repository.

## Project Extensions

### Extension 1: Class Balancing Techniques

Credit card fraud detection is a highly imbalanced classification problem because fraudulent transactions represent only a small proportion of all transactions.

To address this challenge, we implement and evaluate three class balancing techniques:

- **Random Undersampling (RUS):** Reduces the number of majority-class training samples to improve class balance.
- **Synthetic Minority Oversampling Technique (SMOTE):** Generates synthetic minority-class training samples.
- **Class Weighting:** Assigns greater importance to minority-class samples during model training or prediction.

We also investigate decision threshold optimization to improve the balance between precision and recall.

#### Key Findings

- **Largest improvement from class weighting:** Decision Tree.
- **Best F1-score in the ULB class-weighting experiments:** Random Forest.

### Extension 2: Differential Privacy

We investigate the privacy-utility trade-off by introducing Gaussian noise into training features while preserving the original class labels.

Model performance is evaluated across four privacy budget values:

- ε = 0.1
- ε = 1
- ε = 5
- ε = 10

A clipped control without Gaussian noise is included to distinguish the effects of feature clipping from those of privacy perturbation.

#### Key Findings

- **Greatest resilience to privacy perturbation:** Logistic Regression.

This experiment focuses on feature-level privacy perturbation rather than establishing an end-to-end differential privacy guarantee for the entire training pipeline.

## Evaluation Metrics

Model performance is evaluated using the following metrics:

- **Accuracy:** Proportion of correctly classified transactions.
- **Precision:** Proportion of predicted fraudulent transactions that are actually fraudulent.
- **Recall:** Proportion of actual fraudulent transactions correctly identified by the model.
- **F1-score:** Harmonic mean of precision and recall.
- **Average Precision (AP):** Summarizes precision-recall performance across classification thresholds.
- **ROC-AUC:** Measures the model's ability to distinguish between fraudulent and legitimate transactions across classification thresholds.
- **Confusion Matrix:** Displays true positives, true negatives, false positives, and false negatives.

Given the highly imbalanced nature of fraud detection, particular emphasis is placed on precision, recall, F1-score, and Average Precision rather than accuracy alone.

## Repository Structure

```text
bdap/
├── final_notebooks/
│   ├── ULB_classweighting_dp.ipynb
│   ├── ieee_classweighting.ipynb
│   ├── ieee_smote.ipynb
│   ├── rus_ieee_Update.ipynb
│   ├── rus_ulb_Update.ipynb
│   └── ulb_smote.ipynb
├── src/
│   └── ieee_data.py
├── .gitignore
└── README.md
```

## Navigating the Repository

### `final_notebooks/`

Contains the final Jupyter notebooks used for our experiments on the European (ULB) and IEEE-CIS datasets.

| Notebook | Description |
| --- | --- |
| `ULB_classweighting_dp.ipynb` | Class weighting, differential privacy, and threshold optimization on the ULB dataset |
| `ieee_classweighting.ipynb` | Class weighting and threshold optimization on the IEEE-CIS dataset |
| `ieee_smote.ipynb` | SMOTE experiments on the IEEE-CIS dataset |
| `rus_ieee_Update.ipynb` | Random undersampling experiments on the IEEE-CIS dataset |
| `rus_ulb_Update.ipynb` | Random undersampling experiments on the ULB dataset |
| `ulb_smote.ipynb` | SMOTE experiments on the ULB dataset |

### `src/`

Contains supporting Python modules used by the notebooks.

- `ieee_data.py`: Utility functions for loading and merging the IEEE-CIS transaction and identity datasets.

### `data/`

Local directory for storing the downloaded datasets. Follow the dataset download instructions above to create the required directory structure.

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/Aghumman/bdap.git
cd bdap
```

### 2. Download the Datasets

Download both datasets from Kaggle and place them in their respective directories as described in the Datasets section.

### 3. Install Dependencies

Install the Python libraries required by the selected notebook. Common dependencies include:

- NumPy
- Pandas
- Scikit-learn
- Imbalanced-learn
- Matplotlib
- Seaborn
- Diffprivlib
- Jupyter Notebook

```bash
pip install numpy pandas scikit-learn imbalanced-learn matplotlib seaborn diffprivlib notebook
```

### 4. Run the Notebooks

Launch Jupyter Notebook from the repository root:

```bash
jupyter notebook
```

Navigate to `final_notebooks/`, open the desired notebook, and execute its cells sequentially.

Check the dataset paths and experiment configurations before running each notebook. Some experiments, particularly those involving the IEEE-CIS dataset, may require substantial computational resources.

## Conclusion

This project extends existing credit card fraud detection research by examining how class balancing, decision threshold optimization, and privacy perturbation affect machine learning performance.

Our findings highlight the importance of considering the trade-offs between fraud detection effectiveness, false positives, model interpretability, computational efficiency, and data privacy when developing practical fraud detection systems.

Future research could incorporate cost-sensitive evaluation to better account for financial losses, customer inconvenience, and operational costs.
