import pandas as pd
import subprocess

def run_algorithm(script_name):
    try:
        subprocess.run(["python", script_name], check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error running {script_name}: {e}")
    print(f"Finished running {script_name}")

# Run each algorithm's script
print("Running Random Forest...")
run_algorithm("random_forest.py")

print("Running GRU...")
run_algorithm("GRU.py")

print("Running Naïve Bayes...")
run_algorithm("naive_bayes.py")

# Load metrics from CSV files
rf_results = pd.read_csv("random_forest_classification_metrics.csv")
gru_results = pd.read_csv("gru_classification_metrics.csv")
nb_results = pd.read_csv("naive_bayes_classification_metrics.csv")

# Display individual metrics in the notebook
print("\nRandom Forest Metrics:")
print(rf_results)

print("\nGRU Metrics:")
print(gru_results)

print("\nNaïve Bayes Metrics:")
print(nb_results)

# Calculate average metrics for comparison
rf_avg = rf_results.mean()
gru_avg = gru_results.mean()
nb_avg = nb_results.mean()

# Create comparison table
comparison_df = pd.DataFrame({
    "Metric": ["Accuracy", "FPR", "FNR", "TSS", "HSS"],
    "Random Forest": [rf_avg["Accuracy"], rf_avg["FPR"], rf_avg["FNR"], rf_avg["TSS"], rf_avg["HSS"]],
    "GRU": [gru_avg["Accuracy"], gru_avg["FPR"], gru_avg["FNR"], gru_avg["TSS"], gru_avg["HSS"]],
    "Naïve Bayes": [nb_avg["Accuracy"], nb_avg["FPR"], nb_avg["FNR"], nb_avg["TSS"], nb_avg["HSS"]]
})

# Display the comparison table
print("\nComparison of Metrics Across Algorithms:")
print(comparison_df)

# Save comparison table to CSV
comparison_df.to_csv("algorithm_comparison_metrics.csv", index=False)
print("\nComparison metrics saved to 'algorithm_comparison_metrics.csv'.")
