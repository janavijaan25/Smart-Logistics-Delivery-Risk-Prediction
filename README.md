# Smart Logistics: Predictive Delivery Risk Analysis Using Logistic Regression

## Project Overview

Smart Logistics is a Machine Learning project developed to predict the risk of late deliveries using Logistic Regression.

The project analyzes historical supply chain and order information to identify deliveries that may be delayed. By examining order characteristics such as shipping mode, product category, customer segment, order location, discounts, and sales information, the model estimates the probability of a delivery being late.

The main objective is to help logistics and supply chain operations identify potentially delayed orders and support better delivery monitoring and planning.

## Problem Statement

Late deliveries can affect customer satisfaction, business operations, and supply chain efficiency.

This project uses historical delivery-related data to build a classification model that predicts whether an order is likely to be delivered late or on time.

## Objectives

- Analyze historical supply chain data.
- Perform data cleaning and preprocessing.
- Identify relevant features for delivery-risk prediction.
- Build a Logistic Regression classification model.
- Evaluate model performance using classification metrics.
- Compare different classification thresholds.
- Save the trained model for future predictions.

## Dataset

**Dataset:** DataCo Smart Supply Chain Dataset

The dataset contains historical supply chain and order-related information, including:

- Order and shipping details
- Product categories
- Customer segments
- Market and geographical information
- Sales and discount information
- Delivery-risk labels

**Target Variable:** `Late_delivery_risk`

- `0` – On-time delivery
- `1` – Late delivery

The dataset contains 180,519 records and 53 original columns.

*Note: The dataset is not included in this repository. Obtain it separately from its original source, subject to its usage terms.*

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## Project Workflow

### 1. Data Loading and Exploration
Loaded the dataset using Pandas and examined its structure, dimensions, data types, missing values, and target distribution.

### 2. Data Preprocessing
- Examined missing values and duplicate records.
- Identified potential data leakage.
- Removed unsuitable identifiers and irrelevant columns.
- Selected relevant numerical and categorical features.

### 3. Feature Engineering
Extracted additional information from order dates, including:
- Order Month
- Order Day of Week

### 4. Exploratory Data Analysis
Analyzed numerical feature relationships and generated a correlation heatmap to understand the dataset.

### 5. Data Preparation
- Separated input features and target labels.
- Split the data into training, validation, and testing sets.
- Applied One-Hot Encoding to categorical features.
- Applied Standard Scaling to numerical features.

### 6. Model Development
Implemented Logistic Regression using Scikit-learn to classify delivery risk.

The model was trained using historical order information to estimate the probability of late delivery.

### 7. Model Evaluation
Evaluated the model using:
- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Confusion Matrix
- ROC Curve

### 8. Threshold Comparison
Compared different classification thresholds to understand the trade-off between precision and recall.

A threshold of 0.30 was selected based on the highest F1 Score on the validation dataset.

### 9. Model Saving and Testing
Saved the trained model, preprocessing pipeline, and selected threshold using Joblib.

Loaded the saved files and tested the prediction workflow successfully.

## Model Performance

The selected validation-trained Logistic Regression model was evaluated on the untouched test dataset using a classification threshold of 0.30.

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 56.52% |
| Precision | 55.96% |
| Recall | 97.24% |
| F1 Score | 71.03% |
| ROC-AUC | 0.7434 |

### Result Interpretation

The selected model identifies approximately 97.24% of actual late deliveries in the test dataset.

However, its precision is 55.96%, meaning it also incorrectly flags a considerable number of on-time deliveries as potentially late.

The selected threshold prioritizes identifying late deliveries over minimizing false alarms.

## Visualizations

The project generates the following visualizations:

1. Correlation Heatmap
2. Confusion Matrix
3. ROC Curve
4. Threshold Comparison
5. Final Confusion Matrix
6. Final Model Performance Comparison

These visualizations help understand feature relationships, classification performance, and threshold selection.

## Project Structure

```text
Smart-Logistics-Delivery-Risk-Prediction/
│
├── smart_logistics.py
│
├── outputs/
│   ├── correlation_heatmap.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── threshold_comparison.png
│   ├── final_confusion_matrix.png
│   ├── final_model_comparison.png
│   ├── final_logistic_model.pkl
│   ├── final_preprocessor.pkl
│   └── final_threshold.pkl
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Execution

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Folder

```bash
cd Smart-Logistics-Delivery-Risk-Prediction
```

### 3. Install Required Libraries

```bash
pip install -r requirements.txt
```

### 4. Add the Dataset

Place the downloaded dataset in the appropriate location and update the dataset path in the Python script if necessary.

### 5. Run the Project

```bash
python smart_logistics.py
```

The script performs preprocessing, model training, evaluation, visualization generation, and model saving.

## Future Enhancements

- Explore additional classification algorithms.
- Improve precision while maintaining high recall.
- Develop a user-friendly interface for delivery-risk predictions.
- Test the model on new and external delivery records.
- Integrate real-time logistics information for more practical predictions.

## Conclusion

This project demonstrates an end-to-end Machine Learning workflow for predictive delivery-risk analysis using Logistic Regression.

It covers data exploration, preprocessing, feature engineering, model development, evaluation, threshold comparison, and model persistence.

The project provided practical experience in applying classification techniques to a real-world supply chain problem and understanding the importance of balancing precision and recall in predictive systems.

---

**Project Domain:** Data Science | Machine Learning | Supply Chain Analytics

**Model:** Logistic Regression

**Developed as part of:** Data Science Internship Task – Career Solutions
