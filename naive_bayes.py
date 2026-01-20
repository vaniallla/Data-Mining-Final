from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import KFold
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Fetch the Adult dataset
adult = fetch_ucirepo(id=2)

# Extract features (X) and target labels (y)
X = adult.data.features
y = adult.data.targets.squeeze()

# Check for missing values
print("Missing values in dataset:\n", X.isnull().sum())

# Handle missing values (e.g., impute or drop rows with missing data)
X = X.dropna()  # Drop rows with missing values
y = y[X.index]  # Ensure target labels match the filtered rows

# Encode categorical variables in features
X_encoded = pd.get_dummies(X, drop_first=True)

# Encode target variable if it is categorical
if y.dtype == 'object' or y.dtype.name == 'category':
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
else:
    y_encoded = y

# Define the number of splits (for 10-fold cross-validation)
kf = KFold(n_splits=10, shuffle=True, random_state=42)

# Store results
accuracies = []
fold_results = []  

# Loop through each fold
for fold, (train_index, test_index) in enumerate(kf.split(X_encoded), 1):
    # Split data into training and testing based on the current fold
    X_train, X_test = X_encoded.iloc[train_index], X_encoded.iloc[test_index]
    y_train, y_test = y_encoded[train_index], y_encoded[test_index]
    
    # Initialize and train the Naïve Bayes model
    nb_clf = GaussianNB()
    nb_clf.fit(X_train, y_train)
    
    # Make predictions
    y_pred = nb_clf.predict(X_test)
    
    # Calculate and store accuracy for this fold
    accuracy = accuracy_score(y_test, y_pred)
    accuracies.append(accuracy)
    
    # Calculate confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    TP = cm[1, 1]
    TN = cm[0, 0]
    FP = cm[0, 1]
    FN = cm[1, 0]
    
    # Manually calculate additional metrics
    FPR = FP / (FP + TN)  # False Positive Rate
    FNR = FN / (FN + TP)  # False Negative Rate
    TSS = (TP / (TP + FN)) - (FP / (FP + TN))  # True Skill Statistic
    HSS = 2 * (TP * TN - FP * FN) / ((TP + FP) * (FP + TN) + (TP + FN) * (TN + FN))  # Heidke Skill Score
    
    # Collect fold results
    fold_results.append({
        "Fold": fold,
        "Accuracy": accuracy,
        "FPR": FPR,
        "FNR": FNR,
        "TSS": TSS,
        "HSS": HSS
    })
    
    # Print classification report and confusion matrix for each fold
    print(f"Fold {fold}:")
    print("Accuracy:", accuracy)
    print("Classification Report:\n", classification_report(y_test, y_pred, zero_division=0))
    print("Confusion Matrix:\n", cm)
    print("-" * 50)

# After all folds, calculate average accuracy
average_accuracy = np.mean(accuracies)
print("\nAverage Accuracy after 10-fold CV:", average_accuracy)

# Convert fold results to a DataFrame and save to CSV
fold_results_df = pd.DataFrame(fold_results)
fold_results_df.to_csv("naive_bayes_classification_metrics.csv", index=False)

# Optionally, display the result in tabular format
import pandas as pd
print(fold_results_df)

# Load the results from the CSV files
nb_results = pd.read_csv("naive_bayes_classification_metrics.csv")  # Assuming you named it similarly

# display Naïve Bayes results
print("Naïve Bayes Metrics")
print(nb_results)
