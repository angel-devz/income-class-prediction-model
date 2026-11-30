# 💰 Income Class Prediction System

## Turning Census Attributes into Meaningful Income Insights

🔗 **Live Demo:** https://incomeclassprediction.streamlit.app/

This project explores how demographic, educational, and employment-related attributes can be leveraged to predict an individual's income category. Built using machine learning and presented through an interactive Streamlit interface, the system classifies whether a person's annual income is likely to exceed $50K based on patterns learned from census data.

Rather than focusing solely on prediction, the project emphasizes the complete machine learning workflow — from data preparation and feature engineering to model training, evaluation, and user-facing deployment.

---

## Project Highlights

- Developed an end-to-end machine learning pipeline using the Adult Census Income Dataset.
- Performed comprehensive data preprocessing and feature transformation.
- Trained and evaluated multiple classification models.
- Achieved the strongest performance using a Random Forest Classifier.
- Designed an interactive Streamlit application for real-time predictions.
- Integrated a multi-page user interface with an overview page, prediction dashboard and dataset explorer.
- Version controlled and published through GitHub.

---

## Dataset Overview

The model is trained on the Adult Census Income Dataset, which contains demographic and socioeconomic attributes such as:

- Age
- Education Level
- Work Class
- Occupation
- Marital Status
- Relationship Status
- Weekly Working Hours
- Capital Gain
- Capital Loss
- Native Country

The target variable categorizes income into:

- **<=50K**
- **>50K**

---

## Machine Learning Workflow

### 1. Data Preparation

- Loaded and structured raw census records.
- Handled missing and inconsistent values.
- Converted categorical variables into machine-readable representations.
- Prepared features for model training and evaluation.

### 2. Model Development

The following algorithms were explored:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

After comparative evaluation, Random Forest delivered the most reliable performance and was selected as the final model.

---

## Performance Snapshot

| Model | Accuracy |
|---------|----------|
| Logistic Regression | 82.59% |
| Decision Tree | 81.77% |
| Random Forest | 86.20% |

Accuracy is measured on a 20% hold-out test split (`random_state=42`). Running `python trainmodel.py` trains all three models, prints this comparison and saves the Random Forest.

The Random Forest model demonstrated the best balance between predictive capability and generalization.

---

## User Interface

The Streamlit application has four pages, reachable from the sidebar:

### 🏠 Overview

- Project introduction
- Summary of prediction classes, input features and the classifier
- How the prediction works, step by step

### 🔮 Predict Income

An intuitive interface where users can:

- Enter relevant attributes
- Generate predictions instantly
- View the predicted income category and the model's probabilities

### 📂 Dataset Explorer

- Row, column and missing-value counts
- Preview of the dataset and income distribution chart
- Download a CSV preview

### ℹ️ About

- Project team and technology stack

---

## Technology Stack

**Programming Language**
- Python

**Machine Learning**
- Scikit-Learn
- Pandas
- NumPy

**Visualization & Interface**
- Streamlit

**Model Persistence**
- Pickle

**Version Control**
- Git
- GitHub

---

## Project Structure

```text
income-class-prediction-model/
│
├── data/
│   ├── adult.data        # Adult Census training data
│   └── adult.names       # Dataset description
│
├── app.py                # Streamlit application
├── trainmodel.py         # Compares models, saves model.pkl + encoders.pkl
├── requirements.txt
├── README.md
├── .streamlit/
│   └── config.toml       # Light theme for the app
├── .gitignore
│
├── model.pkl             # Trained Random Forest (not in Git, ~117 MB)
└── encoders.pkl          # Fitted LabelEncoders used by the app
```

---

## Running the Project

Clone the repository:

```bash
git clone https://github.com/angel-devz/income-class-prediction-model.git
```

Move into the project directory:

```bash
cd income-class-prediction-model
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the model (optional: `model.pkl` is too large for GitHub and is listed in `.gitignore`, so if it is missing the app trains it automatically on its first run):

```bash
python trainmodel.py
```

Launch the Streamlit application:

```bash
streamlit run app.py
```

---

## What This Project Demonstrates

This project reflects practical experience in:

- Data preprocessing
- Feature engineering
- Classification modeling
- Model evaluation
- Streamlit application development
- Git and GitHub workflows
- End-to-end machine learning deployment

---

## Developers

**Harshita Singh** · **Angel Lakra**

B.Tech — Computer Science & Engineering (Artificial Intelligence & Machine Learning)

Galgotias University

Passionate about building intelligent systems that transform data into actionable insights and meaningful user experiences.

---

*"Every prediction begins as data, but its value emerges when transformed into informed decisions."*
