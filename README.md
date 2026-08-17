# Industrial Equipment Failure & Maintenance Profiler
### AI-Powered Predictive Maintenance System

---

## 1. Problem Statement
In modern manufacturing and industrial sectors, machinery downtime is one of the single most expensive occurrences. Unexpected machinery breakdowns—such as a spindle seizing, tools snapping, or motors overheating—leads to:
*   High costs of urgent spare parts and immediate shipping.
*   Production line delays, leading to broken contracts and client penalties.
*   Workplace safety hazards from catastrophic component failures.

Traditionally, factories utilize **reactive maintenance** (repairing a machine after it breaks) or **preventive maintenance** (servicing machines on a static schedule, which can be wasteful if a machine is in perfect health). 

## 2. Proposed Solution
This project implements a **predictive maintenance** approach using Machine Learning. By analyzing real-time sensor measurements (temperature, rotational speed, torque, and tool wear), our trained models identify hidden patterns that precede failure. 
*   **Predictive Maintenance** helps maintenance departments schedule inspections *only when a failure risk is high*, minimizing unnecessary routine maintenance and avoiding unexpected, costly breakdowns.
*   This system acts as a **decision-support tool** for shop floor technicians, visualizing operational data and suggesting immediate technical adjustments.

---

## 3. Dataset Description
We use the **AI4I 2020 Predictive Maintenance Dataset**, a synthetic dataset that reflects real-world industrial sensor behaviors.
The dataset consists of 10,000 data points representing a combination of normal operations and different failure modes.

### Input Features:
1.  **Type (Variant)**: Categorized as **L** (Low quality variant - 60% of data), **M** (Medium quality - 30%), or **H** (High quality - 10%). It represents the quality standard of the product currently being processed.
2.  **Air temperature [K]**: The ambient air temperature surrounding the machine, generated using a random walk normalized around 300 Kelvin.
3.  **Process temperature [K]**: The internal temperature of the machining process, generated via a random walk and typically ~10 Kelvin higher than the air temperature.
4.  **Rotational speed [rpm]**: Spindle rotation rate. It is calculated from a power model and has a mean value of around 1500 rpm.
5.  **Torque [Nm]**: The torsional force applied to the spindle, normally distributed around 40 Nm with no negative values.
6.  **Tool wear [min]**: The amount of usage time accumulated by the cutting tool during processing.

### Target:
*   **Machine failure**: Binary indicator (0 = Normal Operation, 1 = Machine Failure).
*   **Note**: The dataset contains secondary failure mode columns (`TWF` - Tool Wear Failure, `HDF` - Heat Dissipation Failure, `PWF` - Power Failure, `OSF` - Overstrain Failure, `RNF` - Random Failure). These columns are removed during preprocessing to avoid **Target Leakage** (using information about *how* the machine failed to predict *if* it will fail).

---

## 4. Machine Learning Models & Architecture
We train and compare three distinct classification models:

1.  **Logistic Regression**:
    *   A linear model that outputs class probabilities using the logistic sigmoid function.
    *   Ideal as a baseline, but assumes linear relationships between features.
2.  **Decision Tree Classifier**:
    *   A non-linear model that splits the dataset based on feature thresholds (e.g. `Torque > 60 Nm` and `Tool Wear > 200 min`).
    *   Highly explainable and mimics human decision processes.
3.  **Random Forest Classifier**:
    *   An ensemble method that combines multiple decision trees (bagging) to reduce overfitting and improve generalization.
    *   Typically provides the highest robustness and predictive power on complex datasets.

### Unified Pipeline Preprocessing:
We package preprocessing and training together in a `scikit-learn` `Pipeline`:
*   **Numerical Features**: Normalized using `StandardScaler` to have a mean of 0 and variance of 1.
*   **Categorical Features**: Encoded using `OneHotEncoder` (with `drop='first'`).
Using a Pipeline guarantees that inference data entered in the Streamlit app goes through the exact same transformation rules as the training data, preventing data leakage.

---

## 5. Evaluation Metrics
Since the dataset is highly imbalanced (~96.6% normal, ~3.4% failure), raw **Accuracy** is highly misleading. We evaluate the models using:
*   **Accuracy**: \(\frac{TP + TN}{TP + TN + FP + FN}\) (Overall correct percentage).
*   **Precision**: \(\frac{TP}{TP + FP}\) (Proportion of predicted failures that were actual failures; high precision means low false alarms).
*   **Recall (Sensitivity)**: \(\frac{TP}{TP + FN}\) (Proportion of actual failures correctly identified; high recall means very few missed failures).
*   **F1-Score**: \(2 \times \frac{Precision \times Recall}{Precision + Recall}\) (Harmonic mean balancing precision and recall).
*   **Confusion Matrix**: Grid showing True Positives (TP), True Negatives (TN), False Positives (FP), and False Negatives (FN).

### Selection Rationale:
In predictive maintenance, **Recall is the most critical metric**. If a model misses a failure (False Negative), the machine will break down catastrophically. If it triggers a false alarm (False Positive), a technician performs a quick visual check, which is minor compared to the cost of a full breakdown. We selected the model that maximizes recall while retaining a stable F1-score to control false alarm frequency.

---

## 6. Project Structure
```
industrial-equipment-failure/
│
├── dataset/
│   └── ai4i2020.csv             # Raw AI4I 2020 CSV dataset (downloaded automatically)
│
├── models/
│   ├── failure_model.pkl        # Serialized best-performing ML Pipeline (Joblib format)
│   └── selected_model_info.txt  # Text record naming the selected classifier
│
├── notebooks/
│   └── analysis.ipynb           # Optional analysis notebook placeholder
│
├── reports/
│   ├── model_results.csv        # Evaluated metrics comparison table
│   └── plots/                   # Saved static EDA visualization charts
│       ├── machine_failure_dist.png
│       ├── correlation_heatmap.png
│       ├── features_vs_failure.png
│       └── ..._dist.png         # Distribution charts for each sensor feature
│
├── train_model.py               # Downloads dataset, generates EDA, trains/evaluates, saves model
├── app.py                       # Interactive Streamlit dashboard web interface
├── requirements.txt             # Python dependencies
├── README.md                    # Project documentation
└── .gitignore                   # Files excluded from version control
```

---

## 7. Installation & Setup

### Prerequisites
*   Python 3.8+ (Tested on Python 3.14.3)
*   Virtual Environment (venv) recommended

### Step-by-Step Installation
1.  Clone or download this repository to your local directory.
2.  Open your terminal inside the project directory and create a virtual environment:
    ```bash
    python -m venv .venv
    ```
3.  Activate the virtual environment:
    *   **Windows (PowerShell)**: `.venv\Scripts\Activate.ps1`
    *   **Windows (CMD)**: `.venv\Scripts\activate.bat`
    *   **Mac/Linux**: `source .venv/bin/activate`
4.  Install the required packages:
    ```bash
    pip install -r requirements.txt
    ```

---

## 8. Running the Project

### Step 1: Train the Models & Generate Plots
Run the training script. This script automatically downloads the dataset, runs the EDA, saves the plots, evaluates the classifiers, and serializes the best model.
```bash
python train_model.py
```

### Step 2: Start the Streamlit Dashboard
Launch the interactive dashboard to make real-time predictions and explore the data.
```bash
streamlit run app.py
```
After running, Streamlit will open a local web page at `http://localhost:8501`.

---

## 9. Limitations & Future Enhancements

### Limitations
1.  **Synthetic Data**: The AI4I 2020 dataset uses mathematical simulations. Real factory environments are subject to erratic noise, environmental changes, and sensor drifting.
2.  **User-Entered Validation**: While the Streamlit app validates that input ranges are physical (e.g. no negative values), in practice, input sensors must be connected to live physical hardware.
3.  **Static Thresholds**: Recommendations are based on standard operating limits and do not reflect specific machine manufacturer specification sheets.

### Future Enhancements
*   **Real IoT Integration**: Hook the system up to physical sensors via MQTT protocols or Apache Kafka streams for real-time predictions.
*   **Time-Series Modeling**: Use LSTMs (Long Short-Term Memory) or GRUs to predict remaining useful life (RUL) instead of just binary failure probabilities.
*   **Maintenance Database**: Log historical failure predictions, user inputs, and actual machine outcomes to a MySQL/PostgreSQL database to retrain and self-correct the models.
*   **Notification Integration**: Send SMS/Email alerts to engineers (using Twilio or SendGrid) when failure probability exceeds 80%.
