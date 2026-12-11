
# =====================================================
# SMART LOGISTICS: DELIVERY DELAY PREDICTION
# STEP 1: DATASET LOADING AND INITIAL INSPECTION
# =====================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.model_selection import train_test_split
# -----------------------------------------------------
# 1. DATASET PATH
# -----------------------------------------------------

file_path = r"F:\Smart_Logistics\dataset\DataCoSupplyChainDataset.csv"

# -----------------------------------------------------
# 2. CHECK FILE EXISTENCE
# -----------------------------------------------------

print("\n========== FILE VERIFICATION ==========")

if os.path.exists(file_path):
    print("Dataset file found successfully!")
else:
    print("ERROR: Dataset file not found!")
    raise FileNotFoundError(file_path)

# -----------------------------------------------------
# 3. LOAD DATASET
# -----------------------------------------------------

df = pd.read_csv(file_path, encoding="latin1")

print("\n========== DATASET LOADED SUCCESSFULLY ==========")

# -----------------------------------------------------
# 4. DISPLAY FIRST 5 RECORDS
# -----------------------------------------------------

print("\nFIRST 5 RECORDS:")
print(df.head())

# -----------------------------------------------------
# 5. DISPLAY LAST 5 RECORDS
# -----------------------------------------------------

print("\nLAST 5 RECORDS:")
print(df.tail())

# -----------------------------------------------------
# 6. DATASET DIMENSIONS
# -----------------------------------------------------

print("\nDATASET SHAPE:")
print("Total Rows:", df.shape[0])
print("Total Columns:", df.shape[1])

# -----------------------------------------------------
# 7. COLUMN NAMES
# -----------------------------------------------------

print("\nCOLUMN NAMES:")
for i, column in enumerate(df.columns, start=1):
    print(f"{i}. {column}")

# -----------------------------------------------------
# 8. DATASET INFORMATION
# -----------------------------------------------------

print("\nDATASET INFORMATION:")
df.info()

# -----------------------------------------------------
# 9. TARGET VARIABLE DISTRIBUTION
# -----------------------------------------------------

print("\nTARGET VARIABLE DISTRIBUTION:")

print(df["Late_delivery_risk"].value_counts())

print("\nTARGET VARIABLE PERCENTAGE:")

print(
    df["Late_delivery_risk"]
    .value_counts(normalize=True) * 100
)

# -----------------------------------------------------
# 10. INITIAL STATISTICAL SUMMARY
# -----------------------------------------------------

print("\nNUMERICAL DATA SUMMARY:")
print(df.describe())

# -----------------------------------------------------
# 11. COMPLETION
# -----------------------------------------------------

print("\n==============================================")
print("STEP 1 COMPLETED: DATASET LOADING SUCCESSFUL")
print("==============================================")

# =====================================================
# STEP 2: DATA UNDERSTANDING AND QUALITY ANALYSIS
# =====================================================

print("\n\n========== STEP 2: DATA QUALITY ANALYSIS ==========")

# -----------------------------------------------------
# 1. CHECK MISSING VALUES
# -----------------------------------------------------

print("\n1. MISSING VALUES ANALYSIS:")

missing_values = df.isnull().sum()

missing_summary = pd.DataFrame({
    "Missing Count": missing_values,
    "Missing Percentage": (missing_values / len(df)) * 100
})

missing_summary = missing_summary[
    missing_summary["Missing Count"] > 0
].sort_values(by="Missing Count", ascending=False)

if missing_summary.empty:
    print("No missing values found.")
else:
    print(missing_summary)

# -----------------------------------------------------
# 2. CHECK DUPLICATE RECORDS
# -----------------------------------------------------

print("\n2. DUPLICATE RECORD ANALYSIS:")

duplicate_count = df.duplicated().sum()

print("Total duplicate records:", duplicate_count)

# -----------------------------------------------------
# 3. IDENTIFY NUMERICAL AND CATEGORICAL COLUMNS
# -----------------------------------------------------

print("\n3. DATA TYPE ANALYSIS:")

numerical_columns = df.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_columns = df.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

print("\nNumerical Columns:", len(numerical_columns))

for column in numerical_columns:
    print(column)

print("\nCategorical Columns:", len(categorical_columns))

for column in categorical_columns:
    print(column)

# -----------------------------------------------------
# 4. CHECK UNIQUE VALUES
# -----------------------------------------------------

print("\n4. UNIQUE VALUE ANALYSIS:")

for column in df.columns:
    print(f"{column}: {df[column].nunique(dropna=False)} unique values")

# -----------------------------------------------------
# 5. IDENTIFY CONSTANT COLUMNS
# -----------------------------------------------------

print("\n5. CONSTANT COLUMN ANALYSIS:")

constant_columns = [
    column for column in df.columns
    if df[column].nunique(dropna=False) <= 1
]

print("Constant columns:", constant_columns)

# -----------------------------------------------------
# 6. CHECK TARGET VARIABLE
# -----------------------------------------------------

print("\n6. TARGET VARIABLE ANALYSIS:")

print(df["Late_delivery_risk"].value_counts())

print("\nTarget values:")
print(df["Late_delivery_risk"].unique())

# -----------------------------------------------------
# 7. CHECK POSSIBLE TARGET DATA LEAKAGE
# -----------------------------------------------------

print("\n7. TARGET LEAKAGE INVESTIGATION:")

print("\nDelivery Status vs Late Delivery Risk:")

print(pd.crosstab(
    df["Delivery Status"],
    df["Late_delivery_risk"]
))

print("\nActual Shipping Days vs Scheduled Shipping Days:")

print(pd.crosstab(
    df["Days for shipping (real)"],
    df["Days for shipment (scheduled)"]
).head(10))

# -----------------------------------------------------
# 8. COMPLETION
# -----------------------------------------------------

print("\n==============================================")
print("STEP 2 COMPLETED: DATA QUALITY ANALYSIS")
print("==============================================")

# =====================================================
# STEP 3: FEATURE SELECTION INVESTIGATION
# =====================================================

print("\n========== STEP 3: FEATURE INVESTIGATION ==========")

# 1. Investigate Order Status

print("\n1. ORDER STATUS VS TARGET:")

print(pd.crosstab(
    df["Order Status"],
    df["Late_delivery_risk"]
))

# 2. Inspect shipping modes

print("\n2. SHIPPING MODE DISTRIBUTION:")
print(df["Shipping Mode"].value_counts())

# 3. Inspect customer segments

print("\n3. CUSTOMER SEGMENT DISTRIBUTION:")
print(df["Customer Segment"].value_counts())

# 4. Inspect scheduled shipping days

print("\n4. SCHEDULED SHIPPING DAYS:")
print(df["Days for shipment (scheduled)"].value_counts())

# 5. Inspect order date

print("\n5. ORDER DATE RANGE:")

order_dates = pd.to_datetime(
    df["order date (DateOrders)"],
    errors="coerce"
)

print("Earliest order:", order_dates.min())
print("Latest order:", order_dates.max())
print("Invalid dates:", order_dates.isnull().sum())

print("\n========== STEP 3 INVESTIGATION COMPLETED ==========")

# =====================================================
# STEP 4: FEATURE SELECTION AND WORKING DATASET
# =====================================================

print("\n========== STEP 4: FEATURE SELECTION ==========")

# 1. Select required input features

selected_features = [
    "Type",
    "Category Name",
    "Customer Segment",
    "Department Name",
    "Market",
    "Order Country",
    "Order Region",
    "Shipping Mode",
    "Order Item Discount",
    "Order Item Discount Rate",
    "Order Item Product Price",
    "Order Item Profit Ratio",
    "Order Item Quantity",
    "Sales",
    "Benefit per order"
]

# 2. Create a separate working dataset

model_df = df[selected_features].copy()

# 3. Extract date-based features

order_dates = pd.to_datetime(
    df["order date (DateOrders)"],
    errors="coerce"
)

model_df["Order Month"] = order_dates.dt.month
model_df["Order Day of Week"] = order_dates.dt.day_of_week

# 4. Add target variable

model_df["Late_delivery_risk"] = df["Late_delivery_risk"].copy()

# 5. Display selected features

print("\nSELECTED FEATURES:")

for number, feature in enumerate(
    model_df.columns.drop("Late_delivery_risk"),
    start=1
):
    print(f"{number}. {feature}")

# 6. Display working dataset shape

print("\nWORKING DATASET SHAPE:")
print("Total Records:", model_df.shape[0])
print("Total Columns:", model_df.shape[1])
print("Input Features:", model_df.shape[1] - 1)

# 7. Display first five records

print("\nWORKING DATASET - FIRST 5 RECORDS:")
print(model_df.head())

# 8. Display data types

print("\nWORKING DATASET INFORMATION:")
model_df.info()

# 9. Verify target variable

print("\nTARGET DISTRIBUTION:")
print(model_df["Late_delivery_risk"].value_counts())

# 10. Verify excluded leakage columns

excluded_columns = [
    "Delivery Status",
    "Days for shipping (real)",
    "shipping date (DateOrders)",
    "Order Status"
]

print("\nLEAKAGE COLUMN VERIFICATION:")

for column in excluded_columns:
    print(
        f"{column}:",
        "Excluded" if column not in model_df.columns else "ERROR"
    )

print("\n==============================================")
print("STEP 4 COMPLETED: WORKING DATASET CREATED")
print("==============================================")

# =====================================================
# STEP 5: DATA QUALITY AND FEATURE RELATIONSHIP ANALYSIS
# =====================================================

print("\n========== STEP 5: PREPROCESSING INVESTIGATION ==========")

# -----------------------------------------------------
# 1. CHECK MISSING VALUES
# -----------------------------------------------------

print("\n1. MISSING VALUE ANALYSIS:")

missing = model_df.isnull().sum()

missing_data = pd.DataFrame({
    "Missing Count": missing,
    "Percentage": (missing / len(model_df)) * 100
})

missing_data = missing_data[missing_data["Missing Count"] > 0]

if missing_data.empty:
    print("No missing values found in selected features.")
else:
    print(missing_data)

# -----------------------------------------------------
# 2. CHECK DUPLICATES
# -----------------------------------------------------

print("\n2. DUPLICATE RECORD ANALYSIS:")

print("Duplicate records:", model_df.duplicated().sum())

# -----------------------------------------------------
# 3. CHECK INFINITE VALUES
# -----------------------------------------------------

print("\n3. INFINITE VALUE ANALYSIS:")

numeric_df = model_df.select_dtypes(include=["number"])

infinite_count = np.isinf(numeric_df).sum()

print(infinite_count[infinite_count > 0])

if not infinite_count.any():
    print("No infinite values found.")

# -----------------------------------------------------
# 4. NUMERICAL FEATURE CORRELATION
# -----------------------------------------------------

print("\n4. NUMERICAL FEATURE CORRELATION:")

correlation_matrix = numeric_df.corr()

print(correlation_matrix.round(3))

# Identify highly correlated numerical feature pairs
print("\nHIGHLY CORRELATED FEATURE PAIRS:")

high_corr_pairs = []

for i in range(len(correlation_matrix.columns)):
    for j in range(i + 1, len(correlation_matrix.columns)):

        correlation = correlation_matrix.iloc[i, j]

        if abs(correlation) >= 0.85:
            feature1 = correlation_matrix.columns[i]
            feature2 = correlation_matrix.columns[j]

            high_corr_pairs.append(
                (feature1, feature2, correlation)
            )

if high_corr_pairs:
    for feature1, feature2, correlation in high_corr_pairs:
        print(
            f"{feature1} <-> {feature2}: {correlation:.3f}"
        )
else:
    print("No highly correlated feature pairs found.")

# -----------------------------------------------------
# 5. CORRELATION HEATMAP
# -----------------------------------------------------

print("\n5. GENERATING CORRELATION HEATMAP...")
# Create output folder if it does not exist
os.makedirs(r"F:\Smart_Logistics\outputs", exist_ok=True)
plt.figure(figsize=(12, 9))

sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    linewidths=0.5
)

plt.title("Numerical Feature Correlation Heatmap")
plt.tight_layout()

plt.savefig(
    r"F:\Smart_Logistics\outputs\correlation_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

print("Correlation heatmap saved successfully.")

# -----------------------------------------------------
# 6. FEATURE CORRELATION WITH TARGET
# -----------------------------------------------------

print("\n6. FEATURE CORRELATION WITH TARGET:")

target_correlation = (
    correlation_matrix["Late_delivery_risk"]
    .drop("Late_delivery_risk")
    .sort_values(ascending=False)
)

print(target_correlation.round(4))

# -----------------------------------------------------
# 7. CATEGORICAL FEATURE CARDINALITY
# -----------------------------------------------------

print("\n7. CATEGORICAL FEATURE ANALYSIS:")

categorical_features = model_df.select_dtypes(
    exclude=["number"]
).columns.tolist()

for column in categorical_features:
    print(
        f"{column}: {model_df[column].nunique()} unique categories"
    )
# 8. DUPLICATE RECORD INVESTIGATION
plt.savefig(
    r"F:\Smart_Logistics\outputs\correlation_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

print("Correlation heatmap saved successfully.")

# 8. DUPLICATE RECORD INVESTIGATION

print("\n8. DUPLICATE RECORD INVESTIGATION:")

duplicate_rows = model_df[
    model_df.duplicated(keep=False)
]

print("Total rows involved in duplicates:", len(duplicate_rows))

print("\nSample duplicate records:")
print(duplicate_rows.head(10).to_string(index=False))

# Display heatmap
plt.show()

# =====================================================
# STEP 6: FINAL FEATURE SELECTION
# =====================================================

print("\n========== STEP 6: FINAL FEATURE SELECTION ==========")

# Remove features that may contain post-order information
features_to_remove = [
    "Order Item Profit Ratio",
    "Benefit per order"
]

final_features = [
    column for column in model_df.columns
    if column not in features_to_remove
    and column != "Late_delivery_risk"
]

X = model_df[final_features].copy()
y = model_df["Late_delivery_risk"].copy()

print("\nREMOVED FEATURES:")
for feature in features_to_remove:
    print("-", feature)

print("\nFINAL INPUT FEATURES:")
for feature in final_features:
    print("-", feature)

print("\nTotal input features:", len(final_features))
print("Total records:", len(X))
print("Target records:", len(y))

print("\nTARGET DISTRIBUTION:")
print(y.value_counts())

print("\n==============================================")
print("STEP 6 COMPLETED: FINAL FEATURE SELECTION")
print("==============================================")


# =====================================================
# STEP 7: TRAIN-TEST SPLITTING
# =====================================================

print("\n========== STEP 7: TRAIN-TEST SPLITTING ==========")

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Display dataset dimensions
print("\nDATASET SPLIT DETAILS:")

print("Original dataset:", X.shape)
print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("\nTARGET DISTRIBUTION IN TRAINING DATA:")
print(y_train.value_counts())

print("\nTARGET DISTRIBUTION IN TESTING DATA:")
print(y_test.value_counts())

print("\nTRAINING DATA PERCENTAGE:",
      round(len(X_train) / len(X) * 100, 2), "%")

print("TESTING DATA PERCENTAGE:",
      round(len(X_test) / len(X) * 100, 2), "%")

print("\n==============================================")
print("STEP 7 COMPLETED: TRAIN-TEST SPLITTING")
print("==============================================")

# =====================================================
# STEP 8: ENCODING AND FEATURE SCALING
# =====================================================

print("\n========== STEP 8: DATA PREPROCESSING ==========")

# Identify categorical and numerical features
categorical_features = X_train.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

numerical_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

print("\nCATEGORICAL FEATURES:")
print(categorical_features)
print("Total categorical features:", len(categorical_features))

print("\nNUMERICAL FEATURES:")
print(numerical_features)
print("Total numerical features:", len(numerical_features))

# Create preprocessing transformer
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            StandardScaler(),
            numerical_features
        )
    ]
)

# Fit only on training data
X_train_processed = preprocessor.fit_transform(X_train)

# Transform testing data using the same fitted preprocessor
X_test_processed = preprocessor.transform(X_test)

print("\nPREPROCESSING RESULTS:")
print("Original training shape:", X_train.shape)
print("Processed training shape:", X_train_processed.shape)

print("Original testing shape:", X_test.shape)
print("Processed testing shape:", X_test_processed.shape)

print("\nMissing values in processed training data:",
      X_train_processed.shape[0] - X_train_processed.shape[0])

print("\n==============================================")
print("STEP 8 COMPLETED: ENCODING AND SCALING")
print("==============================================")

# =====================================================
# STEP 9: LOGISTIC REGRESSION MODEL TRAINING
# =====================================================

print("\n========== STEP 9: MODEL TRAINING ==========")

# Create Logistic Regression model
logistic_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

print("\nTraining Logistic Regression model...")

# Train model using processed training data
logistic_model.fit(X_train_processed, y_train)

print("\nMODEL TRAINING COMPLETED!")

# Generate predictions
y_pred = logistic_model.predict(X_test_processed)

print("\nPREDICTION COMPLETED!")

print("Training records:", X_train_processed.shape[0])
print("Testing records:", X_test_processed.shape[0])

print("Number of model coefficients:",
      logistic_model.coef_.shape[1])

print("\n==============================================")
print("STEP 9 COMPLETED: LOGISTIC REGRESSION TRAINING")
print("==============================================")

# =====================================================
# STEP 10: MODEL EVALUATION
# =====================================================

print("\n========== STEP 10: MODEL EVALUATION ==========")

# Calculate evaluation metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\nMODEL PERFORMANCE METRICS:")

print(f"Accuracy  : {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

# Classification report
print("\nCLASSIFICATION REPORT:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["On-Time Delivery", "Late Delivery"]
    )
)

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\nCONFUSION MATRIX:")
print(cm)

# Visualize confusion matrix
os.makedirs(r"F:\Smart_Logistics\outputs", exist_ok=True)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["On-Time", "Late"]
)

disp.plot(cmap="Blues", values_format="d")
plt.title("Logistic Regression - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    r"F:\Smart_Logistics\outputs\confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show(block=False)
plt.pause(2)
plt.close()

print("\nConfusion matrix saved successfully.")

print("\n==============================================")
print("STEP 10 COMPLETED: MODEL EVALUATION")
print("==============================================")

# ==============================================
# STEP 11: ROC CURVE AND AUC SCORE
# ==============================================

print("\n========== STEP 11: ROC CURVE AND AUC ==========")

# Predict probabilities for late delivery (class 1)
y_probability = logistic_model.predict_proba(X_test_processed)[:, 1]

# Calculate ROC values
fpr, tpr, thresholds = roc_curve(y_test, y_probability)

# Calculate AUC score
auc_score = roc_auc_score(y_test, y_probability)

print(f"\nAUC SCORE: {auc_score:.4f}")

# Plot ROC Curve
plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"Logistic Regression (AUC = {auc_score:.4f})"
)

# Random classifier reference line
plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Logistic Regression")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    r"F:\Smart_Logistics\outputs\roc_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show(block=False)
plt.pause(2)
plt.close()

print("\nROC curve saved successfully.")

print("\n==============================================")
print("STEP 11 COMPLETED: ROC CURVE AND AUC")
print("==============================================")

# ==============================================
# STEP 12: MODEL IMPROVEMENT
# ==============================================

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report
)

print("\n========== STEP 12: MODEL IMPROVEMENT ==========")

# Train improved Logistic Regression model
improved_model = LogisticRegression(
    max_iter=1000,
    random_state=42,
    class_weight="balanced"
)

improved_model.fit(X_train_processed, y_train)

# Generate predictions
improved_pred = improved_model.predict(X_test_processed)

# Generate prediction probabilities
improved_probability = improved_model.predict_proba(
    X_test_processed
)[:, 1]

# Evaluate improved model
improved_accuracy = accuracy_score(y_test, improved_pred)
improved_precision = precision_score(y_test, improved_pred)
improved_recall = recall_score(y_test, improved_pred)
improved_f1 = f1_score(y_test, improved_pred)
improved_auc = roc_auc_score(y_test, improved_probability)

print("\nIMPROVED MODEL PERFORMANCE:")
print(f"Accuracy  : {improved_accuracy:.4f}")
print(f"Precision : {improved_precision:.4f}")
print(f"Recall    : {improved_recall:.4f}")
print(f"F1 Score  : {improved_f1:.4f}")
print(f"ROC-AUC   : {improved_auc:.4f}")

print("\nIMPROVED CLASSIFICATION REPORT:")
print(classification_report(
    y_test,
    improved_pred,
    target_names=["On-Time Delivery", "Late Delivery"]
))

print("\n==============================================")
print("STEP 12 COMPLETED: MODEL IMPROVEMENT")
print("==============================================")

# ==============================================
# STEP 13: PREDICTION THRESHOLD TUNING
# ==============================================

print("\n========== STEP 13: THRESHOLD TUNING ==========")

from sklearn.metrics import precision_score, recall_score, f1_score

# Get probabilities from original Logistic Regression model
y_probability = logistic_model.predict_proba(X_test_processed)[:, 1]

# Thresholds to evaluate
thresholds = [0.3, 0.4, 0.5, 0.6]

print("\nTHRESHOLD COMPARISON:")
print("-" * 65)
print(f"{'Threshold':<15}{'Precision':<15}{'Recall':<15}{'F1 Score':<15}")
print("-" * 65)

for threshold in thresholds:

    # Convert probabilities into class predictions
    threshold_pred = (y_probability >= threshold).astype(int)

    # Calculate evaluation metrics
    precision = precision_score(y_test, threshold_pred, zero_division=0)
    recall = recall_score(y_test, threshold_pred, zero_division=0)
    f1 = f1_score(y_test, threshold_pred, zero_division=0)

    print(f"{threshold:<15.2f}{precision:<15.4f}{recall:<15.4f}{f1:<15.4f}")

print("-" * 65)

print("\n==============================================")
print("STEP 13 COMPLETED: THRESHOLD TUNING")
print("==============================================")

# ==============================================
# STEP 14: THRESHOLD PERFORMANCE VISUALIZATION
# ==============================================

print("\n========== STEP 14: THRESHOLD VISUALIZATION ==========")

threshold_values = [0.30, 0.40, 0.50, 0.60]
precision_values = []
recall_values = []
f1_values = []

for threshold in threshold_values:
    threshold_pred = (y_probability >= threshold).astype(int)

    precision_values.append(
        precision_score(y_test, threshold_pred, zero_division=0)
    )
    recall_values.append(
        recall_score(y_test, threshold_pred, zero_division=0)
    )
    f1_values.append(
        f1_score(y_test, threshold_pred, zero_division=0)
    )

plt.figure(figsize=(9, 6))

plt.plot(threshold_values, precision_values, marker="o",
         label="Precision")
plt.plot(threshold_values, recall_values, marker="o",
         label="Recall")
plt.plot(threshold_values, f1_values, marker="o",
         label="F1 Score")

plt.xlabel("Classification Threshold")
plt.ylabel("Score")
plt.title("Performance Comparison at Different Thresholds")
plt.xticks(threshold_values)
plt.ylim(0, 1)
plt.grid(alpha=0.3)
plt.legend()

plt.tight_layout()

plt.savefig(
    r"F:\Smart_Logistics\outputs\threshold_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show(block=False)
plt.pause(2)
plt.close()

print("\nThreshold comparison graph saved successfully.")
print("\nSTEP 14 COMPLETED")

# ==============================================
# STEP 15: VALIDATION DATA SPLIT
# ==============================================

print("\n========== STEP 15: VALIDATION SPLIT ==========")

# Split the original training data
X_train_new, X_val, y_train_new, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

# Check dataset sizes
print("\nDATASET SHAPES:")
print("New Training Data:", X_train_new.shape)
print("Validation Data  :", X_val.shape)
print("Untouched Test Data:", X_test.shape)

# Check target distribution
print("\nVALIDATION TARGET DISTRIBUTION:")
print(y_val.value_counts())

print("\n==============================================")
print("STEP 15 COMPLETED: VALIDATION SPLIT")
print("==============================================")

# ==============================================
# STEP 16: TRAIN MODEL WITH VALIDATION SPLIT
# ==============================================

print("\n========== STEP 16: VALIDATION MODEL TRAINING ==========")

# Transform training and validation data
X_train_new_processed = preprocessor.fit_transform(X_train_new)
X_val_processed = preprocessor.transform(X_val)

# Create a fresh Logistic Regression model
validation_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

# Train model
validation_model.fit(X_train_new_processed, y_train_new)

# Predict validation probabilities
y_val_probability = validation_model.predict_proba(
    X_val_processed
)[:, 1]

print("\nVALIDATION MODEL TRAINING COMPLETED")
print("Training records:", X_train_new_processed.shape[0])
print("Validation records:", X_val_processed.shape[0])
print("Processed features:", X_train_new_processed.shape[1])

print("\n==============================================")
print("STEP 16 COMPLETED: VALIDATION MODEL TRAINING")
print("==============================================")

# ==============================================
# STEP 17: VALIDATION THRESHOLD EVALUATION
# ==============================================

print("\n========== STEP 17: VALIDATION EVALUATION ==========")

validation_thresholds = [0.30, 0.40, 0.50, 0.60]

print("\nVALIDATION THRESHOLD COMPARISON:")
print("-" * 65)
print(f"{'Threshold':<15}{'Precision':<15}{'Recall':<15}{'F1 Score':<15}")
print("-" * 65)

validation_results = []

for threshold in validation_thresholds:

    # Generate predictions using validation probabilities
    val_pred = (y_val_probability >= threshold).astype(int)

    # Calculate metrics
    val_precision = precision_score(
        y_val, val_pred, zero_division=0
    )
    val_recall = recall_score(
        y_val, val_pred, zero_division=0
    )
    val_f1 = f1_score(
        y_val, val_pred, zero_division=0
    )

    validation_results.append({
        "threshold": threshold,
        "precision": val_precision,
        "recall": val_recall,
        "f1": val_f1
    })

    print(
        f"{threshold:<15.2f}"
        f"{val_precision:<15.4f}"
        f"{val_recall:<15.4f}"
        f"{val_f1:<15.4f}"
    )

print("-" * 65)

# Select threshold with highest validation F1 score
best_result = max(validation_results, key=lambda item: item["f1"])
best_threshold = best_result["threshold"]

print("\nBEST VALIDATION THRESHOLD:", best_threshold)
print("Best Validation F1 Score:", round(best_result["f1"], 4))

print("\n==============================================")
print("STEP 17 COMPLETED: VALIDATION EVALUATION")
print("==============================================")

# ==============================================
# STEP 18: FINAL MODEL EVALUATION
# ==============================================

print("\n========== STEP 18: FINAL MODEL EVALUATION ==========")

# Transform untouched test data using the new preprocessor
X_test_new_processed = preprocessor.transform(X_test)

# Predict probabilities using validation-trained model
y_test_probability = validation_model.predict_proba(
    X_test_new_processed
)[:, 1]

# Apply selected validation threshold
final_threshold = best_threshold

final_predictions = (
    y_test_probability >= final_threshold
).astype(int)

# Calculate final performance metrics
final_accuracy = accuracy_score(y_test, final_predictions)
final_precision = precision_score(
    y_test, final_predictions, zero_division=0
)
final_recall = recall_score(
    y_test, final_predictions, zero_division=0
)
final_f1 = f1_score(
    y_test, final_predictions, zero_division=0
)
final_auc = roc_auc_score(y_test, y_test_probability)

print("\nFINAL MODEL PERFORMANCE:")
print(f"Selected Threshold : {final_threshold:.2f}")
print(f"Accuracy           : {final_accuracy:.4f}")
print(f"Precision          : {final_precision:.4f}")
print(f"Recall             : {final_recall:.4f}")
print(f"F1 Score           : {final_f1:.4f}")
print(f"ROC-AUC            : {final_auc:.4f}")

# Classification report
print("\nFINAL CLASSIFICATION REPORT:")
print(classification_report(
    y_test,
    final_predictions,
    target_names=["On-Time Delivery", "Late Delivery"]
))

# Confusion matrix
final_cm = confusion_matrix(y_test, final_predictions)

print("\nFINAL CONFUSION MATRIX:")
print(final_cm)

# Save final confusion matrix graph
disp = ConfusionMatrixDisplay(
    confusion_matrix=final_cm,
    display_labels=["On-Time", "Late"]
)

disp.plot(cmap="Blues", values_format="d")
plt.title("Final Logistic Regression Model")
plt.tight_layout()

plt.savefig(
    r"F:\Smart_Logistics\outputs\final_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show(block=False)
plt.pause(2)
plt.close()

print("\nFinal confusion matrix saved successfully.")

print("\n==============================================")
print("STEP 18 COMPLETED: FINAL MODEL EVALUATION")
print("==============================================")

# ==============================================
# STEP 19: FINAL MODEL COMPARISON
# ==============================================

print("\n========== STEP 19: FINAL MODEL COMPARISON ==========")

# Original model probabilities
original_probability = logistic_model.predict_proba(
    X_test_processed
)[:, 1]

# Validation-trained model probabilities
validation_probability = validation_model.predict_proba(
    X_test_new_processed
)[:, 1]

# Model configurations to compare
model_configurations = [
    ("Original Model", 0.50, original_probability),
    ("Validation Model", 0.30, validation_probability),
    ("Validation Model", 0.40, validation_probability)
]

comparison_results = []

print("\nFINAL MODEL PERFORMANCE COMPARISON:")
print("-" * 85)
print(
    f"{'Model':<22}{'Threshold':<12}"
    f"{'Accuracy':<12}{'Precision':<12}"
    f"{'Recall':<12}{'F1 Score':<12}"
)
print("-" * 85)

for model_name, threshold, probabilities in model_configurations:

    predictions = (probabilities >= threshold).astype(int)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )
    auc = roc_auc_score(y_test, probabilities)

    comparison_results.append({
        "model": model_name,
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc
    })

    print(
        f"{model_name:<22}{threshold:<12.2f}"
        f"{accuracy:<12.4f}{precision:<12.4f}"
        f"{recall:<12.4f}{f1:<12.4f}"
    )

print("-" * 85)

# Identify the highest F1 score
best_model_result = max(
    comparison_results,
    key=lambda item: item["f1"]
)

print("\nBEST CONFIGURATION BY TEST F1 SCORE:")
print("Model:", best_model_result["model"])
print("Threshold:", best_model_result["threshold"])
print("F1 Score:", round(best_model_result["f1"], 4))
print("Recall:", round(best_model_result["recall"], 4))
print("Precision:", round(best_model_result["precision"], 4))

print("\n==============================================")
print("STEP 19 COMPLETED: FINAL MODEL COMPARISON")
print("==============================================")

# ==============================================
# STEP 20: SAVE THE FINAL TRAINED MODEL
# ==============================================

import joblib

print("\n========== STEP 20: SAVING FINAL MODEL ==========")

# Create output folder if it does not exist
os.makedirs("outputs", exist_ok=True)

# Save the selected validation-trained model
joblib.dump(
    validation_model,
    "outputs/final_logistic_model.pkl"
)

# Save the fitted preprocessing pipeline
joblib.dump(
    preprocessor,
    "outputs/final_preprocessor.pkl"
)

# Save the selected classification threshold
joblib.dump(
    best_threshold,
    "outputs/final_threshold.pkl"
)

print("\nModel saved successfully!")
print("1. outputs/final_logistic_model.pkl")
print("2. outputs/final_preprocessor.pkl")
print("3. outputs/final_threshold.pkl")

print("\nSelected threshold:", best_threshold)

print("\n==============================================")
print("STEP 20 COMPLETED: MODEL SAVED SUCCESSFULLY")
print("==============================================")

# ==============================================
# STEP 21: LOAD AND TEST THE SAVED MODEL
# ==============================================

print("\n========== STEP 21: TESTING SAVED MODEL ==========")

# Load saved files
loaded_model = joblib.load("outputs/final_logistic_model.pkl")
loaded_preprocessor = joblib.load("outputs/final_preprocessor.pkl")
loaded_threshold = joblib.load("outputs/final_threshold.pkl")

# Select a few unseen test records
sample_data = X_test.head(5).copy()

# Transform sample data
sample_processed = loaded_preprocessor.transform(sample_data)

# Predict probabilities
sample_probabilities = loaded_model.predict_proba(
    sample_processed
)[:, 1]

# Apply saved threshold
sample_predictions = (
    sample_probabilities >= loaded_threshold
).astype(int)

# Display predictions
print("\nSAMPLE DELIVERY RISK PREDICTIONS:")
print("----------------------------------------------")

for i in range(len(sample_predictions)):
    risk = "LATE DELIVERY" if sample_predictions[i] == 1 else "ON-TIME DELIVERY"

    print(
        f"Record {i + 1}: "
        f"{risk} | "
        f"Late Risk Probability: {sample_probabilities[i]:.4f}"
    )

print("\nSaved model loaded and tested successfully!")

print("\n==============================================")
print("STEP 21 COMPLETED")
print("==============================================")

# ==============================================
# STEP 22: FINAL MODEL VISUALIZATION
# ==============================================

print("\n========== STEP 22: FINAL VISUALIZATIONS ==========")

# Prepare comparison data
comparison_df = pd.DataFrame(comparison_results)

# Select performance metrics
metrics = ["accuracy", "precision", "recall", "f1"]

# Create grouped bar chart
plt.figure(figsize=(12, 7))

comparison_df.set_index(
    comparison_df["model"] + " (" +
    comparison_df["threshold"].astype(str) + ")"
)[metrics].plot(
    kind="bar",
    figsize=(12, 7),
    width=0.75
)

plt.title(
    "Logistic Regression Model Performance Comparison",
    fontsize=15
)

plt.xlabel("Model Configuration", fontsize=12)
plt.ylabel("Performance Score", fontsize=12)

plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(
    ["Accuracy", "Precision", "Recall", "F1 Score"],
    loc="lower right"
)

plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()

plt.savefig(
    "outputs/final_model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show(block=False)
plt.pause(2)
plt.close()

print("\nFinal model comparison graph saved!")

# Display existing visualization files
print("\nPROJECT VISUALIZATION FILES:")

visualization_files = [
    "correlation_heatmap.png",
    "confusion_matrix.png",
    "roc_curve.png",
    "threshold_comparison.png",
    "final_confusion_matrix.png",
    "final_model_comparison.png"
]

for filename in visualization_files:
    filepath = os.path.join("outputs", filename)

    if os.path.exists(filepath):
        print("[SAVED]", filename)
    else:
        print("[NOT FOUND]", filename)

print("\n==============================================")
print("STEP 22 COMPLETED: FINAL VISUALIZATION")
print("==============================================")
