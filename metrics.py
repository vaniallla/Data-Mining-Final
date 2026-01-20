import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix

def calculate_metrics(conf_matrix):
    num_classes = conf_matrix.shape[0]
    precision = []
    recall = []
    f1_score = []
    accuracy = np.sum(np.diag(conf_matrix)) / np.sum(conf_matrix)

    for i in range(num_classes):
        TP = conf_matrix[i, i]
        FP = np.sum(conf_matrix[:, i]) - TP
        FN = np.sum(conf_matrix[i, :]) - TP
        TN = np.sum(conf_matrix) - (TP + FP + FN)

        precision.append(TP / (TP + FP) if TP + FP > 0 else 0)
        recall.append(TP / (TP + FN) if TP + FN > 0 else 0)
        f1_score.append(2 * (precision[i] * recall[i]) / (precision[i] + recall[i]) if precision[i] + recall[i] > 0 else 0)

    return accuracy, precision, recall, f1_score

# List to store results for each fold
fold_results = []

# KFold cross-validation
from sklearn.model_selection import KFold

kf = KFold(n_splits=10, shuffle=True, random_state=42)

for fold, (train_index, test_index) in enumerate(kf.split(X_encoded), 1):
    X_train, X_test = X_encoded[train_index], X_encoded[test_index]
    y_train, y_test = y_encoded[train_index], y_encoded[test_index]

    # Train the model
    rf_clf.fit(X_train, y_train)
    y_pred = rf_clf.predict(X_test)

    # Calculate confusion matrix and metrics
    conf_matrix = confusion_matrix(y_test, y_pred)
    accuracy, precision, recall, f1_score = calculate_metrics(conf_matrix)

    # Append fold results
    fold_results.append({
        'Fold': fold,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1_score
    })

# Create DataFrame for easier visualization
results_df = pd.DataFrame(fold_results)

# Calculate average metrics
average_results = {
    'Fold': 'Average',
    'Accuracy': results_df['Accuracy'].mean(),
    'Precision': np.mean(results_df['Precision'].tolist(), axis=0),
    'Recall': np.mean(results_df['Recall'].tolist(), axis=0),
    'F1-Score': np.mean(results_df['F1-Score'].tolist(), axis=0)
}

# Append average results to the DataFrame
results_df = results_df.append(average_results, ignore_index=True)

# Display results in tabular format
print(results_df)
