
# Fraud Detection Project

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, RocCurveDisplay

from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier

data = pd.read_csv("creditcard.csv")

print("Dataset Shape:", data.shape)
print(data.head())


X = data.drop("Class", axis=1)   
y = data["Class"]                

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Before SMOTE:", y.value_counts())

smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_scaled, y)

print("After SMOTE:", y_resampled.value_counts())


X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled, test_size=0.2, random_state=42
)


log_reg = LogisticRegression(max_iter=1000)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
xgb = XGBClassifier(use_label_encoder=False, eval_metric="logloss")


ensemble = VotingClassifier(
    estimators=[("rf", rf), ("xgb", xgb), ("lr", log_reg)],
    voting="soft"
)


models = {"Logistic Regression": log_reg,
          "Random Forest": rf,
          "XGBoost": xgb,
          "Hybrid Ensemble": ensemble}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f"\n=== {name} ===")
    print(classification_report(y_test, y_pred))
    print("ROC AUC:", roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))


y_pred = ensemble.predict(X_test)
cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix - Hybrid Ensemble")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

RocCurveDisplay.from_estimator(ensemble, X_test, y_test)
plt.show()