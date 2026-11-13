# Credit Card Fraud Detection Using KNN

## Project Overview

Our goal is to build and evaluate K-Nearest Neighbors (KNN) classification models and investigate how different resampling techniques affect fraud detection performance on a realistic fraud/legit transaction dataset. 
We used the the IEEE-CIS Fraud Detection dataset.

The project compares:

1. **KNN Baseline:** A KNN classifier trained on the original imbalanced dataset.
2. **Random Oversampling (ROS) + KNN:** A KNN classifier trained after duplicating fraud data samples.
3. **SMOTE + KNN:** A KNN classifier trained using synthetic minority-class (fraud data) samples generated with SMOTE.
4. **SMOTE + Random Undersampling + KNN:** A KNN classifier trained using a combination of synthetic minority-class generation and under sampling majority-class (legit transactions).

Model performance is evaluated using predicted labels, prediction probabilities, and ROC curves.

---

## Dataset

I used the IEEE-CIS Fraud Detection dataset, which contains transaction information and corresponding identity information.

The dataset includes two primary files:

- `train_transaction.csv`: Transaction-level information, including the fraud label (`isFraud`).
- `train_identity.csv`: Additional identity-related information associated with transactions.

The two files are connected using `TransactionID`.

### Loading and Merging the Data

Load both CSV files into pandas DataFrames:

```python
train_transaction = pd.read_csv('train_transaction.csv')
train_identity = pd.read_csv('train_identity.csv')
```

Merge the transaction and identity datasets using a left join:

```python
fraud_df = train_transaction.merge(
    train_identity,
    on='TransactionID',
    how='left'
)
```

A left join preserves all transactions from the transaction dataset, including transactions without corresponding identity records.

### Removing Irrelevant Columns

The initial preprocessing removes columns beginning with `V` and `id_`.

```python
columns_to_drop = [
    col for col in fraud_df.columns
    if col.startswith('V') or col.startswith('id_')
]

fraud_df = fraud_df.drop(columns=columns_to_drop)
```

These columns are excluded from the initial modeling experiments to reduce the feature set.

`TransactionID` is retained separately as a transaction identifier, instead of being used as a predictive feature.

---

## Preparing the Data

### Shuffling and Splitting the Dataset

The dataset is shuffled before being divided into training, validation, and testing sets.

```python
shuffled_df = fraud_df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)
```

The dataset is divided into:

- 80% Training data
- 10% Validation data
- 10% Testing data

```python
train_idx = int(0.8 * len(shuffled_df))
val_idx = int(0.9 * len(shuffled_df))

train_df = shuffled_df.iloc[:train_idx]
valid_df = shuffled_df.iloc[train_idx:val_idx]
test_df = shuffled_df.iloc[val_idx:]
```

### Separating Features and Labels

The target variable is `isFraud`, which indicates whether a transaction is fraudulent.

```python
x_train = train_df.drop(columns=['isFraud'])
y_train = train_df['isFraud']

x_valid = valid_df.drop(columns=['isFraud'])
y_valid = valid_df['isFraud']

x_test = test_df.drop(columns=['isFraud'])
y_test = test_df['isFraud']
```

The feature sets (`X`) contain the transaction information used for prediction, while the labels (`y`) contain the actual fraud classifications.

### Feature Preprocessing

Numerical and categorical features are processed separately using a `ColumnTransformer`.

- **Numerical features:** Missing values are replaced using the median, followed by standardization using `StandardScaler`.
- **Categorical features:** Missing values are replaced using the most frequent value, followed by one-hot encoding using `OneHotEncoder`.

The preprocessing transformations are fitted only on the training data to prevent information from the validation and test sets from leaking into the training process.

```python
x_train_scaled = preprocessor.fit_transform(x_train)

x_validate_scaled = preprocessor.transform(x_valid)

x_test_scaled = preprocessor.transform(x_test)
```

The resulting feature matrices use sparse storage to reduce memory consumption.

---

## Model Development

All models use K-Nearest Neighbors with `n_neighbors=5`.

### 1. KNN Baseline

The baseline model is trained using the original training data without applying any resampling technique.

```python
knn_baseline = KNeighborsClassifier(n_neighbors=5)

knn_baseline.fit(x_train_scaled, y_train)

y_predict_baseline = knn_baseline.predict(x_validate_scaled)
```

This model provides a reference point for evaluating the impact of different resampling techniques.

### 2. Random Oversampling (ROS) + KNN

Random oversampling addresses class imbalance by randomly duplicating existing minority-class (fraud) samples.

The oversampler is applied only to the training data.

```python
ros = RandomOverSampler(random_state=42)

x_train_ros, y_train_ros = ros.fit_resample(
    x_train_scaled,
    y_train
)
```

Train the KNN classifier using the resampled data:

```python
knn_ros = KNeighborsClassifier(n_neighbors=5)

knn_ros.fit(x_train_ros, y_train_ros)

y_predict_ros = knn_ros.predict(x_validate_scaled)
```

The validation data remains unchanged so that model performance can be evaluated against the original class distribution.

### 3. SMOTE + KNN

Synthetic Minority Over-sampling Technique (SMOTE) generates new minority-class samples by interpolating between existing minority-class observations and their nearest neighbors.

Instead of duplicating existing fraud transactions, SMOTE creates synthetic examples based on the feature differences between neighboring minority-class samples.

A custom SMOTE function is implemented to:

1. Separate minority and majority class samples.
2. Identify the nearest neighbors of minority-class samples.
3. Randomly select a minority-class observation and one of its neighbors.
4. Generate a synthetic observation by interpolating between the two samples.
5. Append the synthetic observations and their corresponding fraud labels to the original training data.

The custom SMOTE function is applied to the training data:

```python
x_train_smote, y_train_smote = SMOTE(
    x_train_scaled,
    y_train,
    100,
    5
)
```

The `100` parameter specifies that the function generates synthetic samples equal to 100% of the original minority-class count. The `5` parameter specifies the number of nearest neighbors considered.

Train the KNN model:

```python
knn_smote = KNeighborsClassifier(n_neighbors=5)

knn_smote.fit(x_train_smote, y_train_smote)

y_predict_smote = knn_smote.predict(x_validate_scaled)
```

### 4. SMOTE + Random Undersampling + KNN

This experiment combines SMOTE with random undersampling.

After generating synthetic minority-class samples, random undersampling reduces the number of majority-class samples by randomly removing observations.

```python
rus = RandomUnderSampler(random_state=42)

x_train_smote_rus, y_train_smote_rus = rus.fit_resample(
    x_train_smote,
    y_train_smote
)
```

The resulting dataset is used to train another KNN classifier:

```python
knn_smote_rus = KNeighborsClassifier(n_neighbors=5)

knn_smote_rus.fit(x_train_smote_rus, y_train_smote_rus)

y_predict_smote_rus = knn_smote_rus.predict(x_validate_scaled)
```

This experiment investigates whether combining minority-class generation and majority-class reduction improves the model's ability to identify fraudulent transactions.

---

## Prediction Probabilities

In addition to predicting class labels, each trained model generates prediction probabilities using `predict_proba()`.

```python
y_score_baseline = knn_baseline.predict_proba(x_validate_scaled)[:, 1]

y_score_ros = knn_ros.predict_proba(x_validate_scaled)[:, 1]

y_score_smote = knn_smote.predict_proba(x_validate_scaled)[:, 1]

y_score_smote_rus = knn_smote_rus.predict_proba(x_validate_scaled)[:, 1]
```

The `[:, 1]` selection retrieves the predicted probability of class `1`, representing fraud.

These probability scores are used to construct ROC curves and evaluate model performance across different classification thresholds.

---

## ROC Curve Evaluation

A Receiver Operating Characteristic (ROC) curve evaluates the trade-off between the True Positive Rate (TPR) and False Positive Rate (FPR) at different classification thresholds.

- **True Positive Rate:** The proportion of actual fraudulent transactions correctly identified.
- **False Positive Rate:** The proportion of legitimate transactions incorrectly classified as fraudulent.
- **Area Under the Curve (AUC):** Measures how well the model distinguishes between fraudulent and legitimate transactions across classification thresholds.

The ROC curves are generated using the validation labels and prediction probabilities.

```python
from sklearn.metrics import roc_curve, roc_auc_score
```

Calculate the false positive rates, true positive rates, and AUC scores:

```python
fpr_baseline, tpr_baseline, _ = roc_curve(
    y_valid, y_score_baseline
)

fpr_ros, tpr_ros, _ = roc_curve(
    y_valid, y_score_ros
)

fpr_smote, tpr_smote, _ = roc_curve(
    y_valid, y_score_smote
)

fpr_smote_rus, tpr_smote_rus, _ = roc_curve(
    y_valid, y_score_smote_rus
)
```

Calculate AUC:

```python
auc_baseline = roc_auc_score(y_valid, y_score_baseline)

auc_ros = roc_auc_score(y_valid, y_score_ros)

auc_smote = roc_auc_score(y_valid, y_score_smote)

auc_smote_rus = roc_auc_score(y_valid, y_score_smote_rus)
```

Plot the ROC curves to compare the four models:

```python
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 6))

plt.plot(
    fpr_baseline,
    tpr_baseline,
    label=f'KNN Baseline (AUC = {auc_baseline:.3f})'
)

plt.plot(
    fpr_ros,
    tpr_ros,
    label=f'ROS + KNN (AUC = {auc_ros:.3f})'
)

plt.plot(
    fpr_smote,
    tpr_smote,
    label=f'SMOTE + KNN (AUC = {auc_smote:.3f})'
)

plt.plot(
    fpr_smote_rus,
    tpr_smote_rus,
    label=f'SMOTE + RUS + KNN (AUC = {auc_smote_rus:.3f})'
)

plt.plot([0, 1], [0, 1], linestyle='--', label='Random Guess')

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves: KNN Fraud Detection Models')

plt.legend()
plt.grid()
plt.show()
```

The ROC curves and AUC scores allow the performance of the different resampling approaches to be compared using the same validation dataset.

---

## Project Workflow Summary

1. Load the IEEE-CIS transaction and identity datasets.
2. Merge the datasets using `TransactionID`.
3. Remove selected irrelevant columns.
4. Shuffle and split the dataset into training, validation, and testing sets.
5. Separate predictive features from the fraud label.
6. Preprocess numerical and categorical features.
7. Train the baseline KNN classifier.
8. Train KNN classifiers using Random Oversampling, SMOTE, and SMOTE with Random Undersampling.
9. Generate predicted labels and fraud probabilities.
10. Compare model performance using ROC curves and AUC scores.

## Next steps
Test different SMOTE percentages to find out beneficial oversampling is. Each percent involves:
1. Generate synthetic training samples.
2. Train a KNN model using the resampled data.
3. Predict on the same untouched validation set.
4. Calculate AUC and other evaluation metrics.
5.Compare the results.

Visualize the resules using:
X-axis: SMOTE percentage
Y-axis: AUC score

## Technologies Used

Python and these libraries:
- Pandas
- NumPy
- Scikit-learn
- Imbalanced-learn
- SciPy
- Matplotlib

algorithms for testing: 
- K-Nearest Neighbors (KNN)
- Random Oversampling (ROS)
- Synthetic Minority Over-sampling Technique (SMOTE)
- Random Undersampling (RUS)
