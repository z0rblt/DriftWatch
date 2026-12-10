# DriftWatch
A Machine Learning Model Monitoring and Drift Detection Platform

DriftWatch is a machine learning monitoring platform designed to detect changes in incoming data, model predictions, and model performance over time. It brings multiple monitoring techniques into a unified dashboard, helping users understand when a machine learning model's behaviour begins to deviate from its baseline.

The project combines statistical tests, practical drift measurements, and performance evaluation to provide a more comprehensive view of model reliability.

---

## Overview

Machine learning models are generally trained using historical data. However, real-world data distributions can change over time, potentially reducing model reliability and predictive performance.

DriftWatch addresses this challenge by comparing a reference dataset against a newer production-like dataset and evaluating:

- **Data Drift:** Changes in the statistical distribution of input features.
- **Prediction Drift:** Changes in the distribution of model predictions and predicted probabilities.
- **Performance Monitoring:** Changes in predictive performance using classification metrics.
- **Concept Drift Indicators:** Potential degradation in model performance between baseline and production-like datasets.

The platform provides a unified monitoring dashboard through which users can inspect drift reports, identify affected features, and evaluate model behaviour.

## Key Features

- **Data Drift Detection**
  - Kolmogorov-Smirnov (KS) test for numerical features.
  - Population Stability Index (PSI) for distribution changes.
  - Total Variation Distance (TVD) for categorical distributions.
  - Missing-value distribution monitoring.

- **Prediction Drift Detection**
  - Monitors changes in predicted probability distributions.
  - Compares predicted class distributions.
  - Uses statistical and distribution-based measurements.

- **Model Performance Evaluation**
  - Accuracy
  - Precision
  - Recall
  - F1-score
  - ROC-AUC
  - PR-AUC
  - Confusion matrix and classification report.

- **Concept Drift Assessment**
  - Compares model performance across baseline and production-like datasets.
  - Uses relative accuracy decline as a potential concept drift indicator.

- **Statistical Reliability**
  - Benjamini-Hochberg False Discovery Rate (BH-FDR) correction for multiple feature comparisons.
  - Separates statistical significance from practical drift severity.

- **Interactive Dashboard**
  - Built using Streamlit.
  - Displays monitoring reports and visual summaries.
  - Allows users to inspect drift results across multiple datasets.

## System Architecture

```text
       Baseline Dataset       Production Dataset
              |                       |
              v                       v
        Data Preprocessing and Validation
                      |
                      v
              Model Adapter
                      |
          +-----------+-----------+
          |           |           |
          v           v           v
       Data       Prediction   Performance
       Drift        Drift      Monitoring
          |           |           |
          +-----------+-----------+
                      |
                      v
             Concept Drift Assessment
                      |
                      v
              Monitoring Reports
                      |
                      v
             Streamlit Dashboard
```

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical computations |
| Scikit-learn | Machine learning models and evaluation |
| SciPy | Statistical testing |
| Joblib | Model serialization |
| Streamlit | Interactive monitoring dashboard |
| Matplotlib | Data visualization |
| Altair | Interactive visualizations |
| JSON | Monitoring report storage |

## Drift Detection Methodology

### 1. Data Drift

Data drift is identified by comparing feature distributions between the baseline and production-like datasets.

**Numerical features**
- Kolmogorov-Smirnov (KS) test
- Population Stability Index (PSI)

**Categorical features**
- Total Variation Distance (TVD)
- Permutation-based statistical testing

**PSI interpretation**

| PSI Value | Drift Severity |
|---|---|
| PSI < 0.10 | Low |
| 0.10 ≤ PSI ≤ 0.20 | Moderate |
| PSI > 0.20 | High |

Statistical significance and practical drift severity are evaluated separately. This helps prevent large datasets from producing misleading alerts solely because of very small p-values.

### 2. Prediction Drift

Prediction drift monitors changes in model outputs between the baseline and production-like datasets.

It evaluates:
- Changes in predicted probability distributions.
- Changes in predicted class distributions.
- Distribution differences using KS, PSI, and TVD.

### 3. Performance Monitoring

Model performance is evaluated using classification metrics, including accuracy, precision, recall, F1-score, ROC-AUC, and PR-AUC where applicable.

### 4. Concept Drift Assessment

The current implementation uses relative accuracy decline as a performance-based indicator.

A relative accuracy decline of at least 10% triggers a concept drift warning.

This is an indirect indicator of potential concept drift, not definitive proof that the relationship between input features and target labels has changed.

## Datasets

DriftWatch has been evaluated using four classification datasets:

| Dataset | Domain | Task |
|---|---|---|
| Adult Income | Demographics | Income classification |
| Bank Marketing | Marketing | Term deposit prediction |
| Credit Card Fraud | Financial transactions | Fraud detection |
| Telecom Churn | Telecommunications | Customer churn prediction |

The project uses prepared baseline and production-like dataset pairs to simulate distribution changes and evaluate monitoring behaviour.

## Experimental Results

The following results summarize the feature-level data drift alerts observed during evaluation.

| Dataset | Features Monitored | Drift Alerts |
|---|---:|---:|
| Adult Income | 14 | 1 |
| Bank Marketing | 16 | 6 |
| Credit Card Fraud | 30 | 3 |
| Telecom Churn | 19 | 3 |

### Controlled Moderate Drift Experiment

A controlled experiment was conducted using the Bank Marketing dataset to evaluate how the system distinguishes statistical significance from practical drift severity.

Key observations:

- Four features were statistically significant.
- No features crossed the practical drift alert threshold.
- Prediction probability drift was moderate.
- Predicted-class distribution drift was low.
- Relative accuracy decline was approximately 0.05%.
- The concept drift indicator was not triggered.

This experiment demonstrates why statistical significance should not be interpreted as evidence of substantial operational impact.

## Installation and Setup

### Prerequisites

- Python 3.10 or later.
- Git.
- pip.

### 1. Clone the Repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd <YOUR_REPOSITORY_NAME>
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**macOS / Linux**
```bash
source .venv/bin/activate
```

**Windows**
```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

If a `requirements.txt` file is included:

```bash
pip install -r requirements.txt
```

### 4. Launch the Dashboard

From the project root directory:

```bash
python -m streamlit run dashboard/app.py
```

Streamlit will provide a local URL through which the dashboard can be accessed.

## Project Structure

```text
DriftWatch/
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── adult_income_new.csv
│   ├── bank_marketing_new.csv
│   ├── creditcard_new.csv
│   └── teleco_churn_new.csv
│
├── models/
│   └── model.pkl
│
├── reports/
│   └── monitoring reports
│
├── main.py
├── requirements.txt
└── README.md
```

*Note: The directory structure above represents the core components. Your repository may contain additional modules, datasets, tests, and configuration files.*

## Current Limitations

DriftWatch is currently a local, batch-oriented monitoring prototype.

- Monitoring uses prepared baseline and production-like datasets.
- Live production API ingestion and streaming are not implemented.
- Model compatibility currently focuses on scikit-learn-style classifiers.
- Automated model retraining is not implemented.
- Concept drift is assessed indirectly through performance degradation.
- The current dashboard reads generated monitoring reports rather than continuously monitoring a live deployment.

## Future Enhancements

Potential improvements include:

- Live API-based data ingestion.
- Real-time and scheduled monitoring.
- Support for additional machine learning frameworks.
- Model registration and version management.
- Automated alert notifications.
- Automated retraining workflows.
- Advanced drift diagnosis and root-cause analysis.

## Project Information

**Project:** DriftWatch  
**Domain:** Machine Learning and Data Science  
**Project Type:** Individual Academic Capstone Project  
**Degree:** B.Tech in Computer Science and Engineering (Data Science)  
**Institution:** Bennett University  

## Author

**Pranav Shekhar**

B.Tech, Computer Science and Engineering (Data Science)

---

*DriftWatch aims to make machine learning monitoring more interpretable by bringing data drift, prediction drift, and model performance assessment into one unified platform.*
