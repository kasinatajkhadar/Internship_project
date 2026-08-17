import os
import urllib.request
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

def download_dataset():
    """Downloads the AI4I 2020 Predictive Maintenance Dataset from UCI if it doesn't exist."""
    dataset_dir = "dataset"
    os.makedirs(dataset_dir, exist_ok=True)
    dataset_path = os.path.join(dataset_dir, "ai4i2020.csv")
    
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"
    
    if not os.path.exists(dataset_path):
        print(f"Dataset not found locally. Downloading from: {url}...")
        try:
            # Use a User-Agent header in case archive.ics.uci.edu blocks standard python urllib requests
            req = urllib.request.Request(
                url, 
                headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
            )
            with urllib.request.urlopen(req) as response, open(dataset_path, 'wb') as out_file:
                out_file.write(response.read())
            print(f"Dataset downloaded successfully and saved to {dataset_path}")
        except Exception as e:
            print(f"Error downloading dataset: {e}")
            raise e
    else:
        print(f"Dataset already exists at {dataset_path}")
    return dataset_path

def perform_eda(df):
    """Generates and saves exploratory data analysis plots."""
    print("Performing Exploratory Data Analysis (EDA)...")
    plots_dir = os.path.join("reports", "plots")
    os.makedirs(plots_dir, exist_ok=True)
    
    # 1. Machine Failure Distribution
    plt.figure(figsize=(6, 5))
    counts = df['Machine failure'].value_counts()
    plt.bar(['Normal Operation (0)', 'Machine Failure (1)'], counts, color=['#4CAF50', '#F44336'])
    plt.title('Machine Failure Class Distribution')
    plt.ylabel('Count')
    for i, count in enumerate(counts):
        plt.text(i, count + 100, f"{count} ({count/len(df)*100:.2f}%)", ha='center', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'machine_failure_dist.png'), dpi=150)
    plt.close()
    
    # Define features to plot
    numeric_features = {
        'Air temperature [K]': 'Air Temperature Distribution',
        'Process temperature [K]': 'Process Temperature Distribution',
        'Rotational speed [rpm]': 'Rotational Speed Distribution',
        'Torque [Nm]': 'Torque Distribution',
        'Tool wear [min]': 'Tool Wear Distribution'
    }
    
    # 2-6. Individual Numeric Feature Distributions
    for col, title in numeric_features.items():
        plt.figure(figsize=(7, 4))
        sns.histplot(data=df, x=col, hue='Machine failure', kde=True, bins=30, palette={0: '#4CAF50', 1: '#F44336'}, alpha=0.6)
        plt.title(title)
        plt.xlabel(col)
        plt.ylabel('Density')
        plt.tight_layout()
        # Make a safe filename
        safe_name = col.lower().replace('[k]', 'temp').replace('[rpm]', 'speed').replace('[nm]', 'torque').replace('[min]', 'wear').replace(' ', '_')
        plt.savefig(os.path.join(plots_dir, f'{safe_name}_dist.png'), dpi=150)
        plt.close()
        
    # 7. Correlation Heatmap (only numerical features and target)
    plt.figure(figsize=(8, 6))
    num_cols = list(numeric_features.keys()) + ['Machine failure']
    corr_matrix = df[num_cols].corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
    plt.title('Correlation Heatmap of Sensor Metrics')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'correlation_heatmap.png'), dpi=150)
    plt.close()
    
    # 8. Feature vs Failure Boxplots (Combined Analysis)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    for i, col in enumerate(numeric_features.keys()):
        sns.boxplot(data=df, x='Machine failure', y=col, hue='Machine failure', ax=axes[i], palette={0: '#4CAF50', 1: '#F44336'}, legend=False)
        axes[i].set_title(f'{col} vs Failure')
        axes[i].set_xticklabels(['Normal (0)', 'Fail (1)'])
    # Hide the empty 6th subplot
    axes[5].set_visible(False)
    plt.suptitle('Sensor Measurements for Normal vs Failed Operations', fontsize=16, y=0.98)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'features_vs_failure.png'), dpi=150)
    plt.close()
    
    print(f"EDA plots saved successfully in {plots_dir}")

def train_and_evaluate():
    # 1. Download and load data
    dataset_path = download_dataset()
    df = pd.read_csv(dataset_path)
    
    print("\nDataset Info:")
    print(f"Shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print("\nMissing values:")
    print(df.isnull().sum())
    
    # Verify binary target distribution
    if 'Machine failure' not in df.columns:
        raise ValueError("Target column 'Machine failure' not found in dataset.")
        
    # 2. Perform EDA
    perform_eda(df)
    
    # 3. Clean dataset & Extract Features
    # Dropping identifier columns: 'UDI', 'Product ID'
    # Dropping secondary failure columns: 'TWF', 'HDF', 'PWF', 'OSF', 'RNF' to avoid target leakage
    leakage_cols = ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']
    cols_to_drop = ['UDI', 'Product ID'] + [col for col in leakage_cols if col in df.columns]
    
    print(f"\nDropping columns: {cols_to_drop}")
    X = df.drop(columns=cols_to_drop + ['Machine failure'], errors='ignore')
    y = df['Machine failure']
    
    print(f"Features: {X.columns.tolist()}")
    print(f"Target: Machine failure")
    
    # Identify numerical and categorical columns
    num_cols = ['Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
    cat_cols = ['Type']
    
    # Validate columns exist in X
    for col in num_cols + cat_cols:
        if col not in X.columns:
            raise ValueError(f"Required column '{col}' is missing from the features.")
            
    # 4. Preprocessing setup
    # Standard scaler for numerical features, OneHotEncoder for categorical
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), cat_cols)
        ]
    )
    
    # 5. Split train/test (80/20 split, stratified because of target imbalance)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nTraining set size: {X_train.shape}")
    print(f"Testing set size: {X_test.shape}")
    print(f"Train Class Ratio: {np.bincount(y_train)}")
    print(f"Test Class Ratio: {np.bincount(y_test)}")
    
    # 6. Define candidate classifiers
    # Predictive maintenance targets are highly imbalanced, so class_weight='balanced' helps
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced'),
        'Decision Tree': DecisionTreeClassifier(max_depth=5, random_state=42, class_weight='balanced'),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42, class_weight='balanced')
    }
    
    results = []
    trained_pipelines = {}
    
    # 7. Train and evaluate each model
    print("\nTraining and evaluating models...")
    for name, clf in models.items():
        # Create pipeline including preprocessing and classifier
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', clf)
        ])
        
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        
        # Check if probability prediction is supported
        if hasattr(pipeline, "predict_proba"):
            y_prob = pipeline.predict_proba(X_test)[:, 1]
        else:
            y_prob = np.zeros(len(y_pred))
            
        # Calculate metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        
        print(f"\n--- {name} ---")
        print(classification_report(y_test, y_pred))
        print("Confusion Matrix:")
        print(cm)
        
        results.append({
            'Model': name,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1,
            'TN': cm[0, 0],
            'FP': cm[0, 1],
            'FN': cm[1, 0],
            'TP': cm[1, 1]
        })
        
        trained_pipelines[name] = pipeline
        
    # Save all results comparison table
    results_df = pd.DataFrame(results)
    os.makedirs("reports", exist_ok=True)
    results_df.to_csv("reports/model_results.csv", index=False)
    print("\nSaved evaluation results to reports/model_results.csv")
    print(results_df.to_string(index=False))
    
    # 8. Model Selection
    # For predictive maintenance, recall on Failure class (1) is extremely critical.
    # We will prioritize models with high Recall, while maintaining a reasonable F1-score to avoid too many false alarms.
    # Let's find the best model.
    # We will rank models by Recall + F1-score as a heuristic, or select the best according to standard predictive maintenance criteria.
    # Looking at standard runs on this dataset, Random Forest typically offers the best balanced Recall and F1.
    # Let's write selection logic:
    best_model_name = None
    best_score = -1
    
    for _, row in results_df.iterrows():
        # Heuristic: Score = 0.6 * Recall + 0.4 * F1-Score
        score = 0.6 * row['Recall'] + 0.4 * row['F1-Score']
        if score > best_score:
            best_score = score
            best_model_name = row['Model']
            
    print(f"\nSelected Best Model: {best_model_name} (Selection Metric: weighted Recall & F1-score)")
    
    # 9. Save Best Model
    os.makedirs("models", exist_ok=True)
    best_pipeline = trained_pipelines[best_model_name]
    
    # Save the complete pipeline (including scaler, encoder, classifier)
    # This ensures consistency in preprocessing between training and Streamlit
    joblib.dump(best_pipeline, "models/failure_model.pkl")
    print(f"Saved best model pipeline to models/failure_model.pkl")
    
    # Also save a small text file stating which model is selected, to be loaded by streamlit
    with open("models/selected_model_info.txt", "w") as f:
        f.write(best_model_name)

if __name__ == "__main__":
    train_and_evaluate()
