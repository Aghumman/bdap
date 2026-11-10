# Loading the data
import zipfile
import os
import pandas as pd
import numpy as np 

from sklearn.neighbors import NearestNeighbors
from scipy.sparse import issparse
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import RandomOverSampler, SMOTE
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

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

# Shuffle the entire dataset
shuffled_df = fraud_df.sample(frac=1, random_state=42).reset_index(drop=True)

# Features
x = shuffled_df.drop(columns=['isFraud'])
x_shuffled = x

# Label
y = shuffled_df['isFraud']
y_shuffled = y 

# Split into train (80%), validate (10%), test (10%)
train_idx = int(0.8 * len(fraud_df))
val_idx = int(0.9 * len(fraud_df))

#split into train, validate, test
#split into train, validate, test
x_train = x.iloc[:train_idx]
x_valid = x.iloc[train_idx:val_idx]
x_test = x.iloc[val_idx:]

y_train = y.iloc[:train_idx]
y_valid = y.iloc[train_idx:val_idx]
y_test = y.iloc[val_idx:]

#fit on training data
#features
numeric_features = x_train.select_dtypes(include=['int64', 'float64']).columns
categorical_features = x_train.select_dtypes(include=['object', 'category', 'bool']).columns

numeric_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
categorical_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='most_frequent')), ('encoder', OneHotEncoder(handle_unknown='ignore'))])

#preprocess
preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])

#fit training data
x_train_scaled = preprocessor.fit_transform(x_train)

#transform validate and test data
x_validate_scaled = preprocessor.transform(x_valid)
x_test_scaled = preprocessor.transform(x_test)

# Convert sparse matrices to dense arrays
if issparse(x_train_scaled):
    x_train_scaled = x_train_scaled.toarray()

if issparse(x_validate_scaled):
    x_validate_scaled = x_validate_scaled.toarray()

if issparse(x_test_scaled):
    x_test_scaled = x_test_scaled.toarray()

#Random Oversampling w/ KNN
ros = RandomOverSampler(sampling_strategy="not majority", random_state=42)
x_train_ros, y_train_ros = ros.fit_resample(x_train_scaled, y_train)
knn_ros = KNeighborsClassifier()
knn_ros.fit(x_train_ros, y_train_ros)

#baseline KNN
knn_baseline = KNeighborsClassifier(n_neighbors=5, n_jobs=10)
knn_baseline.fit(x_train_scaled, y_train)

#SMOTE w/ KNN
smote = SMOTE(random_state=42)
x_train_smote, y_train_smote = smote.fit_resample(x_train_scaled, y_train)

knn_smote = KNeighborsClassifier()
knn_smote.fit(x_train_smote, y_train_smote)

#experiemnt set up 
#predicting the labels
y_predict_baseline = knn_baseline.predict(x_validate_scaled[:100])
y_predict_ros = knn_ros.predict(x_validate_scaled[:100])
y_predict_smote = knn_smote.predict(x_validate_scaled[:100])

#1: find nearest neighbor for k points. use Euclidean distance to find this
baseline_distances, indices = knn_baseline.kneighbors(x_validate_scaled[0:1])
print("distances for baseline:", baseline_distances)

ros_distances, indices = knn_ros.kneighbors(x_validate_scaled[0:1])
print("distances for ros:", ros_distances)

smote_distances, indices = knn_smote.kneighbors(x_validate_scaled[0:1])
print("distances for knn smote:", smote_distances)

#2: pick closest neighbor
baseline_nearest_neighbor = baseline_distances[0]
print("knn distance:", baseline_nearest_neighbor)

ros_nearest_neighbor = ros_distances[0]
print("distance between new transaction + training", ros_nearest_neighbor)

smote_nearest_neighbor = smote_distances[0]
print("distance between minority class:", smote_nearest_neighbor)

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
def SMOTE(training_features, training_labels, k_neighbors):
    #get minority class rows
    fraud_data = training_features[training_labels == 1]
    legit_data = training_features[training_labels == 0]

    #find amounts for each class
    minority_class_amount = len(fraud_data)
    majority_class_amount = len(legit_data)
    amount_to_add = majority_class_amount - minority_class_amount

    synthetic_fraud_data = []

    #loop through data to add
    for i in range(amount_to_add):
        current_features = fraud_data.random.choice(amount_to_add)

        random_fraud_transaction_data_index = np.random.choice(minority_class_amount)
        random_fraud = fraud_data.iloc[random_fraud_transaction_data_index]
        random_fraud_data = random_fraud.fit(training_features, 1)

        #find distance for k nearest neighbors
        current_data = random_fraud.NearestNeighbors()
        current_data = current_data.fit(training_features, training_labels)

        distances, indices = current_data.kneighbors.iloc[i]
        random_neighbor_index = np.random.choice(indices[0])

        #get a neighbor from original data
        random_neighbor = fraud_data.iloc[random_neighbor_index]

        #neighbor features
        random_neighbor_features = random_neighbor

        #distance
        current_distance = random_neighbor_features - current_features

        #create point at original place + distance
        random_gap = np.random.random()
        new_data_point = current_features + (random_gap * current_distance)

        #add to transaction
        synthetic_fraud_data.append(new_data_point)
        synthetic_fraud_df = pd.DataFrame(synthetic_fraud_data, columns=training_features.columns)

        #features for fake data
        new_training_features = pd.concat([training_features, synthetic_fraud_df], ignore_index=True)
        synethetic_label = pd.Series([1] * len(synthetic_fraud_df))
        new_training_labels = pd.concat([training_labels.reset_index(drop=True), synethetic_label], ignore_index=True)

        return new_training_features, new_training_labels
