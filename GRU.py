from ucimlrepo import fetch_ucirepo
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

# Fetch the Adult dataset (or any other dataset)
adult = fetch_ucirepo(id=2)

# Extract features (X) and target labels (y)
X = adult.data.features
y = adult.data.targets.squeeze()

# Handle missing values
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

# Scale features for neural network compatibility
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X_encoded)

# Convert to torch tensors
X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
y_tensor = torch.tensor(y_encoded, dtype=torch.long)

# Define the GRU model
class GRUNet(nn.Module):
    def __init__(self, input_size, num_classes=4):
        super(GRUNet, self).__init__()
        self.gru = nn.GRU(input_size, hidden_size=50, batch_first=True)
        self.fc = nn.Linear(50, num_classes)

    def forward(self, x):
        x = x.unsqueeze(1)
        _, h = self.gru(x)
        out = self.fc(h[-1])
        return out

# Define number of splits for 10-fold cross-validation
kf = KFold(n_splits=10, shuffle=True, random_state=42)

# Store results
accuracies = []
fold_results = []

# Loop through each fold
for fold, (train_index, test_index) in enumerate(kf.split(X_tensor), 1):
    # Split data into training and testing based on the current fold
    X_train, X_test = X_tensor[train_index], X_tensor[test_index]
    y_train, y_test = y_tensor[train_index], y_tensor[test_index]
    
    # Initialize the model, loss function, and optimizer
    input_size = X_train.shape[1]
    model = GRUNet(input_size)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Loss function with class weights (CrossEntropyLoss for multi-class classification)
    class_weights = compute_class_weight(class_weight='balanced', classes=np.unique(y_train.numpy()), y=y_train.numpy())
    class_weights = torch.tensor(class_weights, dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Train the model
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()

    # Evaluate the model
    model.eval()
    with torch.no_grad():
        outputs = model(X_test)
        _, predicted_classes = torch.max(outputs, 1)  # Get the class with the highest score

    # Calculate accuracy for this fold and store it
    accuracy = (predicted_classes == y_test).float().mean().item()
    accuracies.append(accuracy)

    # Calculate confusion matrix
    cm = confusion_matrix(y_test.numpy(), predicted_classes.numpy())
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
    print("Confusion Matrix:\n", cm)
    print("-" * 50)

# After all folds, calculate average accuracy
average_accuracy = np.mean(accuracies)
print("\nAverage Accuracy after 10-fold CV:", average_accuracy)

# Convert fold results to a DataFrame and save to CSV
fold_results_df = pd.DataFrame(fold_results)
fold_results_df.to_csv("gru_classification_metrics.csv", index=False)

# Optionally, display the result in tabular format
import pandas as pd
print(fold_results_df)

# Load the results from the CSV files
gru_results = pd.read_csv("gru_classification_metrics.csv")

# Display GRU results
print("GRU Metrics")
print(gru_results)

