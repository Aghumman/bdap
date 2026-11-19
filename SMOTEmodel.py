# Loading the data
import kagglehub
# Loading the data
import zipfile
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt 

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split 
from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from scipy import sparse 

from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score, precision_score, recall_score, f1_score

# Extract both datasets
zip_files = [
    "credit-card-fraud-detection-dataset.zip",
    "ieee-fraud-detection.zip"
]

for file in zip_files:
    if os.path.exists(file):
        print(f"Extracting {file}...")
        with zipfile.ZipFile(file, 'r') as zip_ref:
            zip_ref.extractall('.')
        print(f"{file} extracted successfully!")
    else:
        print(f"File not found: {file}")

# Print available files
print("\nAvailable files in workspace:")
print(os.listdir('.'))

print("done")

#merge the datasets together
euro_df = pd.read_csv("creditcard.csv")
train_identity = pd.read_csv('train_identity.csv')
drop_identity_cols = [col for col in train_identity.columns if col.startswith('id_')]
train_identity = train_identity.drop(columns=drop_identity_cols)

train_transaction = pd.read_csv('train_transaction.csv')
drop_transaction_cols = [col for col in train_transaction.columns if col.startswith('V')]
train_transaction = train_transaction.drop(columns=drop_transaction_cols)
#merge into master dataset

fraud_df = pd.merge(train_transaction, train_identity, on='TransactionID', how='left')
fraud_df = fraud_df.drop(columns='TransactionID')

print(fraud_df['ProductCD'].isna().mean() * 100)
print(fraud_df.groupby(fraud_df['ProductCD'].isna()
    )['isFraud'].mean()
)
print(fraud_df['ProductCD'].value_counts(dropna=False))

# Shuffle the entire datasets 
shuffled_df = fraud_df.sample(frac=1, random_state=42).reset_index(drop=True)

# ieee split 
x = shuffled_df.drop(columns=['isFraud'])
x = shuffled_df.drop(columns=['isFraud'])
y = shuffled_df['isFraud']

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

#euro split 
euro_x = euro_df.drop(columns=['Class'])
euro_y = euro_df['Class']

euro_x_train, euro_x_test, euro_y_train, euro_y_test = train_test_split(
    euro_x, euro_y,
    test_size=0.2,
    random_state=42,
    stratify=euro_y
)

#fit on training data
#features
numeric_features = x_train.select_dtypes(include=['int64', 'float64']).columns
categorical_features = x_train.select_dtypes(include=['object', 'category', 'bool']).columns

#european dataset
numeric_euro_features = euro_x_train.select_dtypes(include=['int64', 'float64']).columns
categorical_euro_features = euro_x_train.select_dtypes(include=['object', 'category', 'bool']).columns

#pipeline for both 
numeric_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
categorical_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='most_frequent')), ('encoder', OneHotEncoder(handle_unknown='ignore'))])

#preprocess
preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])

# European preprocessor
euro_preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_euro_features),
    ('cat', categorical_transformer, categorical_euro_features)
])

#fit training data
x_train_scaled = preprocessor.fit_transform(x_train)
euro_x_train_scaled = euro_preprocessor.fit_transform(euro_x_train)

#transform validate and test data
x_test_scaled = preprocessor.transform(x_test)
euro_x_test_scaled =euro_preprocessor.fit_transform(euro_x_test)

# Keep processed data in CSR sparse format
x_train_scaled = sparse.csr_matrix(x_train_scaled)
x_test_scaled = sparse.csr_matrix(x_test_scaled)

#euro 
euro_x_scaled = sparse.csr_matrix(euro_x_train_scaled)
euro_x_tested = sparse.csr_matrix(euro_x_test_scaled)

#Random Oversampling w/ KNN (ieee)
ros = RandomOverSampler(sampling_strategy="not majority", random_state=42)
x_train_ros, y_train_ros = ros.fit_resample(x_train_scaled, y_train)
knn_ros = KNeighborsClassifier()
knn_ros.fit(x_train_ros, y_train_ros)

#european 
# European ROS
euro_ros = RandomOverSampler(
    sampling_strategy="not majority",
    random_state=42
)

euro_x_train_ros, euro_y_train_ros = euro_ros.fit_resample(
    euro_x_train_scaled,
    euro_y_train
)

euro_knn_ros = KNeighborsClassifier()
euro_knn_ros.fit(euro_x_train_ros, euro_y_train_ros)

#baseline KNN (iee)
knn_baseline = KNeighborsClassifier(n_neighbors=5, n_jobs=10)
knn_baseline.fit(x_train_scaled, y_train)
y_predict_baseline = knn_baseline.predict(x_test_scaled)

#european
euro_knn_baseline = KNeighborsClassifier(n_neighbors=5, n_jobs = 10)
euro_knn_baseline.fit(euro_x_train_scaled, euro_y_train)

euro_y_predict_baseline = euro_knn_baseline.predict(euro_x_test_scaled)

#SMOTE

#experiemnt set up 
#predicting the labels
y_predict_ros = knn_ros.predict(x_test_scaled)
euro_y_predict_ros = euro_knn_ros.predict(euro_x_test_scaled)

#3. get stats from each model. use the training, validate and test data for this
device_types = x_train['DeviceType'].value_counts()  #different device types
print("device types are:", device_types)

transaction_median = x_train['TransactionAmt'].median()
print("median amount", transaction_median)

transaction_average = x_train['TransactionAmt'].mean()
print("mean amount", transaction_average)

transaction_std = x_train['TransactionAmt'].std()
print("standard deviation:", transaction_std)

#4: test noise amount: pick gamma value
noise_levels = [10, 25, 30, 75, 100]
for noise in noise_levels:
    noise_amount = (x_train['TransactionAmt'] + np.random.normal(0, noise, len(x_train)))

    noise_amount = noise_amount.clip(lower = 0)
    print(f'\nNoise standard deviation: ${noise}')
    print(f'Mean: {noise_amount.mean():.2f}')
    print(f'Median: {noise_amount.median():.2f}')
    print(f'Standard deviation: {noise_amount.std():.2f}')

#adding noise
original_transaction_amount = x_train['TransactionAmt']
transaction_with_noise = original_transaction_amount + np.random.normal(0, 25, len(original_transaction_amount))

transaction_with_noise = transaction_with_noise.clip(lower=0)
print("original:", original_transaction_amount.quantile([0.25, 0.50, 0.75, 0.90, 0.95]))
print("\nNoisy quantiles:", transaction_with_noise.quantile([0.25, 0.50, 0.75, 0.90, 0.95]))

#5: create "fake" data point. Use alogirhtm
def SMOTE(training_features, training_labels, percent_smote, k_neighbors):
    #get minority class rows
    training_features = sparse.csr_matrix(training_features)
    training_labels = np.asarray(training_labels).ravel()

    fraud_data = training_features[training_labels == 1]
    legit_data = training_features[training_labels == 0]

    #find amounts for each class
    minority_class_amount = fraud_data.shape[0]
    majority_class_amount = legit_data.shape[0]
    amount_to_add = int((minority_class_amount) * (percent_smote/100))

    synthetic_fraud_data = []
    #find distance for k nearest neighbors
    current_data = NearestNeighbors(n_neighbors=k_neighbors + 1)
    current_data.fit(fraud_data)

    if amount_to_add <= 0:
        return training_features.copy(), training_labels.copy()

    #loop through data to add
    for i in range(amount_to_add):
        current_index = np.random.choice(minority_class_amount)
        current_features = fraud_data.getrow(current_index)

        distances, indices = current_data.kneighbors(current_features)
        random_neighbor_index = np.random.choice(indices[0][1:])

        #get a neighbor from original data
        random_neighbor = fraud_data.getrow(random_neighbor_index)

        #neighbor features
        random_neighbor_features = random_neighbor

        #distance
        current_distance = random_neighbor_features - current_features

        #create point at original place + distance
        random_gap = np.random.random()
        new_data_point = current_features + (random_gap * current_distance)

        #add to transaction
        synthetic_fraud_data.append(new_data_point)

    #turn synthetc
    synthetic_fraud_matrix = sparse.vstack(synthetic_fraud_data)

    #features for fake data
    new_training_features = sparse.vstack([training_features, synthetic_fraud_matrix])
    synthetic_label = np.ones(synthetic_fraud_matrix.shape[0])

    new_training_labels = np.concatenate([training_labels, synthetic_label])
    return new_training_features, new_training_labels

#check amount of fraud and legit transactions
legit_count = (y_train == 0).sum()
fraud_count = (y_train == 1).sum()

print(legit_count)
print(fraud_count)

#european
euro_legit_count = (euro_y_train == 0).sum()
euro_fraud_count = (euro_y_train == 1).sum()


#train smote (using knn)
#ieee
x_train_smote, y_train_smote = SMOTE(x_train_scaled, y_train, 100, 5)

knn_smote = KNeighborsClassifier(n_neighbors = 5)
knn_smote.fit(x_train_smote, y_train_smote)
y_predict_smote = knn_smote.predict(x_test_scaled)

#european
euro_x_train_smote, euro_y_train_smote = SMOTE(euro_x_train_scaled, euro_y_train, 100, 5)
euro_knn_smote = KNeighborsClassifier(n_neighbors = 5)
euro_knn_smote.fit(euro_x_train_smote, euro_y_train_smote)

euro_y_predict_smote = euro_knn_smote.predict(euro_x_test_scaled)

#before training vs afer training
#ieee
legit_smote_count = (y_train_smote == 0).sum()
print(legit_smote_count)
fraud_smote_count = (y_train_smote == 1).sum()
print(fraud_smote_count)

#european
euro_legit_smote_count = (euro_y_train_smote == 0).sum()
print(euro_legit_smote_count)
euro_fraud_smote_count = (euro_y_train_smote == 1).sum()
print(euro_fraud_smote_count)

#feature changes
print(x_train_scaled.shape)
print(x_train_smote.shape)

print("synthetic training features w/ smote", x_train_smote[:5].toarray())
print("original training features", x_train_scaled[5:6].toarray())

#european
print(euro_x_train_scaled.shape)
print(euro_x_train_smote.shape)

print("synthetic training features w/ smote", euro_x_train_smote[:5].toarray())
print("original training features", euro_x_train_scaled[5:6].toarray())

#class distribution
print(pd.Series(y_train).value_counts())
print(pd.Series(y_train_smote).value_counts())

#european
print(pd.Series(euro_y_train).value_counts())
print(pd.Series(euro_y_train_smote).value_counts())

rus = RandomUnderSampler(random_state = 42)
x_train_combined, y_train_combined = rus.fit_resample(x_train_smote, y_train_smote)
euro_x_train_combined, euro_y_train_combined = rus.fit_resample(euro_x_train_smote, euro_y_train_smote)

#train smote rus majority on undersample majority data
knn_smote_rus = KNeighborsClassifier(n_neighbors = 5)
knn_smote_rus.fit(x_train_combined, y_train_combined)
y_predict_smote_rus = knn_smote_rus.predict(x_test_scaled)

#european
euro_knn_smote_rus = KNeighborsClassifier(n_neighbors = 5)
euro_knn_smote_rus.fit(euro_x_train_combined, euro_y_train_combined)
euro_y_predict_smote_rus = euro_knn_smote_rus.predict(euro_x_test_scaled)

#experiment metrics
#1: find nearest neighbor for k points. use Euclidean distance to find this
baseline_distances, indices = knn_baseline.kneighbors(x_test_scaled.getrow(0))
print("distances for baseline:", baseline_distances)

#euro 
euro_baseline_distances, euro_indices = euro_knn_baseline.kneighbors(euro_x_test_scaled.getrow(0))
print("distances for baseline:", euro_baseline_distances)

ros_distances, indices = knn_ros.kneighbors(x_test_scaled[0:1])
print("distances for ros:", ros_distances)

#euro 
euro_ros_distances, euro_indices = euro_knn_ros.kneighbors(euro_x_test_scaled[0:1])
print("distances for ros:", euro_ros_distances)

smote_distances, indices = knn_smote.kneighbors(x_test_scaled[0:1])
print("distances for knn smote:", smote_distances)

#euro
euro_smote_distances, euro_indices = euro_knn_smote.kneighbors(euro_x_test_scaled[0:1])
print("distances for knn smote:", euro_smote_distances)

smote_rus_distances, indices = knn_smote_rus.kneighbors(x_test_scaled[0:1])
print("distances for knn smote w/ rus legit transactions:", smote_rus_distances)

#euro
euro_smote_rus_distances, euro_indices = euro_knn_smote_rus.kneighbors(euro_x_test_scaled[0:1])
print("distances for knn smote w/ rus legit transactions:", euro_smote_rus_distances)

#2: pick closest neighbor
baseline_nearest_neighbor = baseline_distances[0]
print("knn distance:", baseline_nearest_neighbor)

euro_baseline_nearest_neighbor = euro_baseline_distances[0]
print("knn distance:", euro_baseline_nearest_neighbor)

ros_nearest_neighbor = ros_distances[0]
print("distance between new transaction + training", ros_nearest_neighbor)

euro_ros_nearest_neighbor = euro_ros_distances[0]
print("distance between new transaction + training", euro_ros_nearest_neighbor)

smote_nearest_neighbor = smote_distances[0]
print("distance between minority class:", smote_nearest_neighbor)

euro_smote_nearest_neighbor = euro_smote_distances[0]
print("distance between minority class:", euro_smote_nearest_neighbor)

smote_rus_nearest_neighbor = smote_rus_distances[0]
print("distance between minority class:", smote_rus_nearest_neighbor)

euro_smote_rus_nearest_neighbor = euro_smote_rus_distances[0]
print("distance between minority class:", euro_smote_rus_nearest_neighbor)

#experiment 
#ieee
cm_baseline = confusion_matrix(y_test, y_predict_baseline)
cm_ros = confusion_matrix(y_test, y_predict_ros)
cm_smote = confusion_matrix(y_test, y_predict_smote)
cm_smote_rus = confusion_matrix(y_test, y_predict_smote_rus)

print("Baseline:\n", cm_baseline)
print("ROS:\n", cm_ros)
print("SMOTE:\n", cm_smote)
print("SMOTE + RUS:\n", cm_smote_rus)

#prediction probabilies
y_score_baseline = knn_baseline.predict_proba(x_test_scaled)[:, 1]
y_score_ros = knn_ros.predict_proba(x_test_scaled)[:, 1]
y_score_smote = knn_smote.predict_proba(x_test_scaled)[:,1]
y_score_smote_rus = knn_smote_rus.predict_proba(x_test_scaled)[:, 1]

#roc 
fpr_baseline, tpr_baseline, baseline_threshold = roc_curve(y_test, y_score_baseline)
fpr_ros, tpr_ros, ros_threshold = roc_curve(y_test, y_score_ros)
fpr_smote, tpr_smote, smote_threshold = roc_curve(y_test, y_score_smote)
fpr_smote_rus, tpr_smote_rus, smote_rus_threshold = roc_curve(y_test, y_score_smote_rus)

#auc
auc_baseline = roc_auc_score(y_test, y_score_baseline)
auc_ros = roc_auc_score(y_test, y_score_ros)
auc_smote = roc_auc_score(y_test, y_score_smote)
auc_smote_rus = roc_auc_score(y_test, y_score_smote_rus)

#roc curve
plt.figure(figsize=(8, 6))

plt.plot(fpr_baseline, tpr_baseline, label=f'KNN Baseline (AUC = {auc_baseline:.3f})')
plt.plot(fpr_ros, tpr_ros, label=f'Random Oversampling (AUC = {auc_ros:.3f})')
plt.plot(fpr_smote, tpr_smote, label=f'SMOTE (AUC = {auc_smote:.3f})')
plt.plot(fpr_smote_rus, tpr_smote_rus, label=f'SMOTE w/ undersample legit transaction class (AUC = {auc_smote_rus:.3f})')

# Random guessing reference line
plt.plot([0, 1], [0, 1], linestyle='--', label='Random Guess')

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves: KNN Models')
plt.legend()
plt.grid()
plt.show()

#european dataset experiement 
euro_cm_baseline = confusion_matrix(euro_y_test, euro_y_predict_baseline)
euro_cm_ros = confusion_matrix(euro_y_test, euro_y_predict_ros)
euro_cm_smote = confusion_matrix(euro_y_test, euro_y_predict_smote)
euro_cm_smote_rus = confusion_matrix(euro_y_test, euro_y_predict_smote_rus)

#prediction probabilies
euro_y_score_baseline = euro_knn_baseline.predict_proba(euro_x_test_scaled)[:, 1]
euro_y_score_ros = euro_knn_ros.predict_proba(euro_x_test_scaled)[:, 1]
euro_y_score_smote = euro_knn_smote.predict_proba(euro_x_test_scaled)[:,1]
euro_y_score_smote_rus = euro_knn_smote_rus.predict_proba(euro_x_test_scaled)[:, 1]

#roc 
euro_fpr_baseline, euro_tpr_baseline, euro_baseline_threshold = roc_curve(euro_y_test, euro_y_score_baseline)
euro_fpr_ros, euro_tpr_ros, euro_ros_threshold = roc_curve(euro_y_test, euro_y_score_ros)
euro_fpr_smote, euro_tpr_smote, euro_smote_threshold = roc_curve(euro_y_test, euro_y_score_smote)
euro_fpr_smote_rus, euro_tpr_smote_rus, euro_smote_rus_threshold = roc_curve(euro_y_test, euro_y_score_smote_rus)

#auc
euro_auc_baseline = roc_auc_score(euro_y_test, euro_y_score_baseline)
euro_auc_ros = roc_auc_score(euro_y_test, euro_y_score_ros)
euro_auc_smote = roc_auc_score(euro_y_test, euro_y_score_smote)
euro_auc_smote_rus = roc_auc_score(euro_y_test, euro_y_score_smote_rus)

#roc curve
plt.figure(figsize=(8, 6))

plt.plot(euro_fpr_baseline, euro_tpr_baseline, label=f'KNN Baseline (AUC = {euro_auc_baseline:.3f})')
plt.plot(euro_fpr_ros, euro_tpr_ros, label=f'Random Oversampling (AUC = {euro_auc_ros:.3f})')
plt.plot(euro_fpr_smote, euro_tpr_smote, label=f'SMOTE (AUC = {euro_auc_smote:.3f})')
plt.plot(euro_fpr_smote_rus, euro_tpr_smote_rus, label=f'SMOTE w/ undersample legit transaction class (AUC = {euro_auc_smote_rus:.3f})')

# Random guessing reference line
plt.plot([0, 1], [0, 1], linestyle='--', label='Random Guess')

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves: KNN Models')
plt.legend()
plt.grid()
plt.show()

# Verify dataset splits

print("===== IEEE-CIS =====")
print("Training:", x_train_scaled.shape)
print("Testing:", x_test_scaled.shape)
print("Training labels:", y_train.shape)
print("Testing labels:", y_test.shape)
print("Fraud rate in training:", y_train.mean() * 100, "%")
print("Fraud rate in testing:", y_test.mean() * 100, "%")

print("\n===== European Credit Card =====")
print("Training:", euro_x_train_scaled.shape)
print("Testing:", euro_x_test_scaled.shape)
print("Training labels:", euro_y_train.shape)
print("Testing labels:", euro_y_test.shape)
print("Fraud rate in training:", euro_y_train.mean() * 100, "%")
print("Fraud rate in testing:", euro_y_test.mean() * 100, "%")

#SMOTE + KNN experiment
#iee
#ieee: 100, 200, 300, 400, 500 
percentages = [100, 200, 300, 400, 500]
iee_smote_results = []
for percent in percentages:
    #apply smote model
    x_train_smote, y_train_smote = SMOTE(x_train_scaled, y_train, percent, 5)

    #train knn
    knn_model = KNeighborsClassifier(n_neighbors=5)
    knn_model.fit(x_train_smote, y_train_smote)

    #predict w/ test data
    y_prediction = knn_model.predict(x_test_scaled)
    y_probability = knn_model.predict_proba(x_test_scaled)[:, 1]

    iee_smote_results.append({
        "SMOTE Percentage": percent,
        "Method": "SMOTE + KNN",
        "Precision": precision_score(y_test, y_prediction),
        "Recall": recall_score(y_test, y_prediction),
        "ROC-AUC": roc_auc_score(y_test, y_probability),
        "F1": f1_score(y_test, y_prediction)
    })

iee_smote_results_df = pd.DataFrame(iee_smote_results)
print(iee_smote_results_df)

#european
percentages = [100, 200, 300, 400, 500]
euro_smote_results = []
for percent in percentages:
    euro_x_train_smote, euro_y_train_smote = SMOTE(euro_x_train_scaled, euro_y_train, percent, 5)

    #knn 
    knn_model = KNeighborsClassifier(n_neighbors = 5)
    knn_model.fit(euro_x_train_smote, euro_y_train_smote)

    #predict
    euro_y_prediction = knn_model.predict(euro_x_test_scaled)
    euro_y_probability = knn_model.predict_proba(euro_x_test_scaled)[:, 1]
    euro_smote_results.append({
        "SMOTE Percentage": percent,
        "Method": "SMOTE + KNN",
        "Precision": precision_score(euro_y_test, euro_y_prediction),
        "Recall": recall_score(euro_y_test, euro_y_prediction),
        "ROC-AUC": roc_auc_score(euro_y_test, euro_y_probability),
        "F1": f1_score(euro_y_test, euro_y_prediction)
    })

euro_smote_results_df = pd.DataFrame(euro_smote_results)
print(euro_smote_results_df)

#smote = rus + knn
percentages = [100, 200, 300, 400, 500]
iee_results_rus = []
for percent in percentages:
    #smote to get resampled training data + labels
    x_train_smote, y_train_smote = SMOTE(x_train_scaled, y_train, percent, 5)

    #rus
    rus_sampler = RandomUnderSampler(random_state=42)
    x_train_combined, y_train_combined = rus_sampler.fit_resample(x_train_smote, y_train_smote)
    
    #knn
    knn_model = KNeighborsClassifier(n_neighbors=5)
    knn_model.fit(x_train_smote, y_train_smote)
    knn_prediction = knn_model.predict(x_test_scaled)
    
    knn_probability= knn_model.predict_proba(x_test_scaled)[:, 1]

    #get results 
    iee_results_rus.append({
        "SMOTE Percentage": percent,
        "Method": "SMOTE + RUS + KNN",
        "Precision": precision_score(y_test, knn_prediction),
        "Recall": recall_score(y_test, knn_prediction),
        "ROC-AUC": roc_auc_score(y_test, y_probability),
        "F1": f1_score(y_test, knn_prediction) 
    })
iee_results_rus_df = pd.DataFrame(iee_results_rus)
print(iee_results_rus_df)

#euro
percentages = [100, 200, 300, 400, 500]
euro_results_rus = []

for percent in percentages:
    #smote 
    euro_x_train_combined, euro_y_train_combined = SMOTE(euro_x_train_scaled, euro_y_train, percent, 5)
    
    #rus
    rus_sampler = RandomUnderSampler(random_state=42)
    rus_sampler.fit_resample(euro_x_train_combined, euro_y_train_combined)

    #knn and its model
    knn_model = KNeighborsClassifier(n_neighbors = 5)
    knn_model.fit(euro_x_train_combined, euro_y_train_combined)

    #prediction 
    knn_prediction = knn_model.predict(euro_x_test_scaled)

    #probability
    knn_probability = knn_model.predict_proba(euro_x_test_scaled)[:, 1]

    euro_results_rus.append({
        "SMOTE Percentage": percent,
        "Method": "SMOTE + RUS + KNN",
        "Precision": precision_score(y_test, knn_prediction),
        "Recall": recall_score(y_test, knn_prediction),
        "ROC-AUC": roc_auc_score(y_test, knn_probability),
        "F1": f1_score(y_test, knn_prediction)    
    })
euro_results_rus_df = pd.DataFrame(euro_results_rus)
print(euro_results_rus_df)

def plot_smote_comparison(smote_df, rus_df, metric, dataset_name):
    plt.figure(figsize=(9, 6))

    plt.plot(
        smote_df["SMOTE Percentage"],
        smote_df[metric],
        marker="o",
        label="SMOTE + KNN"
    )

    plt.plot(
        rus_df["SMOTE Percentage"],
        rus_df[metric],
        marker="o",
        label="SMOTE + RUS + KNN"
    )

    plt.xlabel("SMOTE Oversampling Percentage")
    plt.ylabel(metric)
    plt.title(f"{dataset_name}: {metric} Comparison")

    plt.xticks([100, 200, 300, 400, 500])
    plt.legend()
    plt.grid(True)
    plt.show()

#load results of experiment
#SMOTE percent vs ROC-AUC
metrics = ["Precision", "Recall", "F1", "ROC-AUC"]

for metric in metrics:
    plot_smote_comparison(iee_smote_results_df, euro_smote_results_df, metric, 'IEEE-CIS')
    plot_smote_comparison(euro_smote_results_df, euro_results_rus_df, metric, "European Credit Card")
