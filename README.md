# CREDIT-CARD-FRAUD-DETECTION-PREDICTION
This project builds a Credit Card Fraud Detection Model using a machine-learning approach based on a Random Forest Classifier. The goal is to classify each transaction as either fraudulent (1) or genuine (0) using anonymized transaction features (V1–V28) and the transaction amount.
# Credit Card Fraud Detection Project

## 📌 Overview

This project builds a **Machine Learning model** for detecting fraudulent credit card transactions using a **Random Forest Classifier**. It uses anonymized PCA-transformed transaction features (V1–V28), transaction amount, and a binary `Class` label indicating fraud or non‑fraud.

The project performs full preprocessing, model training, evaluation, and visualization of important features.

---

## 📂 Project Structure

```
creditcard-fraud-detection/
│
├── data/
│   └── creditcard_2023.csv
│
├── src/
│   ├── preprocess.py
│   ├── model.py
│
├── models/
│   └── random_forest_model.pkl
│
├── visuals/
│   └── feature_importance.png
│
├── notebooks/
│   └── fraud_detection.ipynb
│
├── README.md
└── requirements.txt
```

---

## 🚀 Features

* Preprocesses and scales dataset using **MinMaxScaler**
* Splits dataset using **train_test_split with stratification**
* Trains a **Random Forest Classifier** with class imbalance handling
* Generates feature importance visualization
* Ready for deployment or integration into an API

---

## 🛠️ Requirements

Create a `requirements.txt` file with:

```
pandas==2.0.3
numpy==1.24.4
scikit-learn==1.3.0
matplotlib==3.7.2
joblib==1.3.2
```

Install dependencies with:

```
pip install -r requirements.txt
```

---

## 📥 Dataset

Your CSV must contain the following columns:

```
id, V1, V2, ..., V28, Amount, Class
```

* `Class = 0` → Genuine transaction
* `Class = 1` → Fraudulent transaction

---

## 🧪 Model Pipeline

### 1. Load Dataset

```python
df = pd.read_csv("creditcard_2023.csv")
```

### 2. Scale Features

```python
mm = MinMaxScaler()
df = mm.fit_transform(df)
```

### 3. Convert Back to DataFrame

```python
df = pd.DataFrame(df, columns=[...])
```

### 4. Split Data

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=40, stratify=y
)
```

### 5. Train Random Forest Model

```python
model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced"
)
model.fit(X_train, y_train)
```

### 6. Feature Importance Plot

```python
plt.barh(range(len(indices)), importances[indices])
```

Saved manually as:

```
visuals/feature_importance.png
```

---

## 📊 Evaluation (Optional Enhancements)

You may extend the project with:

```python
print(classification_report(y_test, predictions))
print(confusion_matrix(y_test, predictions))
```

---

## 💾 Saving the Model

```python
import joblib
joblib.dump(model, "models/random_forest_model.pkl")
```

## 🔄 Loading the Model Later

```python
model = joblib.load("models/random_forest_model.pkl")
```

---

## 🌐 Deployment (Optional)

This model can be deployed using:

* **FastAPI**
* **Flask**
* **Streamlit**

For predictions, the API should:

1. Load the MinMaxScaler
2. Scale user input
3. Load the RandomForest model
4. Return fraud probability and prediction

---

## 📝 Author

**Opeyemi Oladapo**

If you want, I can generate:

* A complete FastAPI backend
* A Streamlit GUI app
* A PDF version of this README
* Fully modular Python project files

Just tell me!
