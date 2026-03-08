# Marketing Propensity Model

## Overview

This project builds a **machine learning model that predicts the likelihood of a customer subscribing to a marketing offer** using the Bank Marketing dataset.

The model is trained using **Logistic Regression** and includes a complete **ML pipeline for training, evaluation, and batch scoring**.

The project is designed to demonstrate **end-to-end MLOps practices**, including:

* Data preprocessing
* Model training
* Model evaluation
* Batch prediction
* Artifact management
* Cloud deployment readiness

The system is structured so it can later be deployed using services such as **Azure Machine Learning**, **Azure DevOps**, and **Azure Kubernetes Service (AKS)**.

---

# Project Structure

```
marketing-propensity
│
├── data/
│   └── bank_marketing_data.csv
│
├── models/
│   ├── model.pkl
│   ├── metrics.json
│   ├── classification_report.json
│   └── model_card.json
│
├── outputs/
│   └── predictions.csv
│
├── src/
│   ├── train.py
│   └── score_batch.py
│
├── requirements.txt
└── README.md
```

---

# Dataset

The dataset used in this project is the **Bank Marketing Dataset**, which contains information about marketing campaigns conducted by a financial institution.

### Example Features

| Feature   | Description                  |
| --------- | ---------------------------- |
| age       | Age of the customer          |
| job       | Type of job                  |
| marital   | Marital status               |
| education | Education level              |
| balance   | Account balance              |
| housing   | Housing loan status          |
| loan      | Personal loan status         |
| contact   | Contact communication type   |
| campaign  | Number of contacts performed |
| pdays     | Days since last contact      |
| previous  | Number of previous contacts  |
| poutcome  | Outcome of previous campaign |

### Target Variable

```
target
```

Values:

```
yes → customer subscribed
no  → customer did not subscribe
```

---

# Machine Learning Pipeline

The training pipeline includes:

### 1. Data Preprocessing

Numeric Features:

* Median imputation
* Standard scaling

Categorical Features:

* Missing value imputation
* One-hot encoding

### 2. Model

Algorithm:

```
Logistic Regression
```

Configuration:

```
max_iter = 2000
solver = lbfgs
```

### 3. Train/Test Split

```
80% Training
20% Testing
```

Stratified sampling is used to preserve class balance.

---

# Training the Model

Run the training script from the project root:

```
python src/train.py
```

### What the script does

1. Loads the dataset
2. Validates required columns
3. Encodes the target variable
4. Builds the preprocessing pipeline
5. Trains the Logistic Regression model
6. Evaluates model performance
7. Saves model artifacts

### Artifacts Generated

```
models/model.pkl
models/metrics.json
models/classification_report.json
models/model_card.json
```

### Example Output

```
Loading data from: data/bank_marketing_data.csv
Training Logistic Regression pipeline...
Saving artifacts to: models/
ROC-AUC: 0.89
TRAINING COMPLETE
```

---

# Batch Scoring

Batch scoring generates predictions for a dataset using the trained model.

Run:

```
python src/score_batch.py
```

### Process

1. Load trained model
2. Load input dataset
3. Run predictions
4. Generate probability scores
5. Save results

### Output File

```
outputs/predictions.csv
```

### Example Output

| age | job        | balance | prediction | propensity_score |
| --- | ---------- | ------- | ---------- | ---------------- |
| 35  | admin      | 2000    | 1          | 0.82             |
| 41  | technician | 1200    | 0          | 0.23             |

---

# Installation

## 1. Clone the repository

```
git clone https://github.com/yourusername/marketing-propensity.git
cd marketing-propensity
```

## 2. Create a virtual environment

Linux / Mac:

```
python3 -m venv venv
source venv/bin/activate
```

Windows:

```
python -m venv venv
venv\Scripts\activate
```

## 3. Install dependencies

```
pip install -r requirements.txt
```

---

# Requirements

Main dependencies:

```
pandas
numpy
scikit-learn
joblib
azureml-core
azure-storage-blob
```

---

# Model Artifacts

| Artifact                   | Description                 |
| -------------------------- | --------------------------- |
| model.pkl                  | Serialized trained model    |
| metrics.json               | Model evaluation metrics    |
| classification_report.json | Precision, recall, F1-score |
| model_card.json            | Model metadata              |

---

# Evaluation Metrics

The model is evaluated using:

```
ROC-AUC
Precision
Recall
F1-score
```

These metrics are saved in:

```
models/metrics.json
models/classification_report.json
```

---

# Future Deployment

This project is structured to support deployment to:

* Azure Machine Learning
* Azure DevOps CI/CD pipelines
* Azure Kubernetes Service (AKS)
* Azure Blob Storage for batch predictions

Typical production pipeline:

```
GitHub
   ↓
Azure DevOps Pipeline
   ↓
Train Model
   ↓
Containerize Model
   ↓
Deploy to AKS
   ↓
Batch Predictions
```

---

# Author

Dineo Ramokhothoane
Machine Learning / Data Engineering Project

---


