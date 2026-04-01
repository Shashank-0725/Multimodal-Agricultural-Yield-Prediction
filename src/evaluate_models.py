# src/evaluate_models.py

import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, roc_curve, confusion_matrix
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score

from models import YieldNet, ExtremeNet

DEVICE="cuda" if torch.cuda.is_available() else "cpu"

# ============================
# LOAD DATA
# ============================
df = pd.concat([
    pd.read_parquet("data/processed/base_IA.parquet"),
    pd.read_parquet("data/processed/base_IL.parquet"),
], ignore_index=True)

# ============================
# YIELD MODEL EVALUATION
# ============================
X = df.drop(columns=["yield","fips","state","year"]).values
y = df["yield"].values
groups = df["fips"].values

from collections import defaultdict
state_vals=defaultdict(list)
for yi,g in zip(y,groups):
    state_vals[g[:2]].append(yi)

mu={s:np.mean(v) for s,v in state_vals.items()}
sd={s:np.std(v)+1e-6 for s,v in state_vals.items()}

y_norm=np.array([(yi-mu[g[:2]])/sd[g[:2]] for yi,g in zip(y,groups)])

X = StandardScaler().fit_transform(X)

gkf=GroupKFold(5)
scores=[]
all_true=[]
all_pred=[]

for tr,va in gkf.split(X,y_norm,groups):
    model = YieldNet(X.shape[1]).to(DEVICE)
    model.load_state_dict(torch.load("models/yieldnet_model.pt"))
    model.eval()

    Xv = torch.tensor(X[va], dtype=torch.float32).to(DEVICE)

    with torch.no_grad():
        preds=model(Xv).cpu().numpy()

    all_true.extend(y_norm[va])
    all_pred.extend(preds)

    r2=r2_score(y_norm[va],preds)
    scores.append(r2)

print("Mean Yield R²:", np.mean(scores))

# ===== Actual vs Predicted =====
plt.figure(figsize=(8, 6))
sns.scatterplot(x=all_true, y=all_pred, alpha=0.6)
plt.plot(
    [min(all_true), max(all_true)],
    [min(all_true), max(all_true)],
    'r--', lw=2
)
plt.xlabel("Actual Normalized Yield")
plt.ylabel("Predicted Normalized Yield")
plt.title("Yield Prediction Actual vs Predicted")
plt.grid(True)
plt.savefig("reports/yield_actual_vs_predicted.png")
plt.close()

# ===== Fold R2 =====
plt.figure()
plt.bar(range(1,6), scores)
plt.xlabel("Fold")
plt.ylabel("R² Score")
plt.title("Yield Prediction R² per Fold")
plt.yticks(np.arange(0, 1.1, 0.1))
plt.savefig("reports/fold_r2.png")
plt.close()

# ===== Residual Plot =====
residuals = np.array(all_true) - np.array(all_pred)
plt.figure()
plt.scatter(all_pred, residuals)
plt.xlabel("Predicted Yield")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.savefig("reports/residual_plot.png")
plt.close()

# ============================
# EXTREME WEATHER EVALUATION
# ============================
weather_cols = [
    'Max Temperature (K)',
    'Precipitation (kg m**-2)',
    'Wind Speed (m s**-1)',
    'Vapor Pressure Deficit (kPa)'
]

percentiles_90 = df.groupby('fips')[weather_cols].quantile(0.90)
percentiles_10 = df.groupby('fips')[weather_cols].quantile(0.10)

percentiles_90.columns = [c + '_p90' for c in percentiles_90.columns]
percentiles_10.columns = [c + '_p10' for c in percentiles_10.columns]

df = df.merge(percentiles_90, on='fips')
df = df.merge(percentiles_10, on='fips')

extreme_temp = df['Max Temperature (K)'] > df['Max Temperature (K)_p90']
extreme_rain = df['Precipitation (kg m**-2)'] > df['Precipitation (kg m**-2)_p90']
drought = df['Precipitation (kg m**-2)'] < df['Precipitation (kg m**-2)_p10']
extreme_wind = df['Wind Speed (m s**-1)'] > df['Wind Speed (m s**-1)_p90']
extreme_vpd = df['Vapor Pressure Deficit (kPa)'] > df['Vapor Pressure Deficit (kPa)_p90']

df['is_extreme_weather'] = (
    extreme_temp | extreme_rain | drought | extreme_wind | extreme_vpd
).astype(int)

exclude_cols = [
    'yield','fips','state','year',
    'is_extreme_weather'
]

feature_cols = [c for c in df.columns if c not in exclude_cols and 'p90' not in c and 'p10' not in c]

X_extreme = df[feature_cols].values
y_extreme = df['is_extreme_weather'].values
groups_extreme = df['fips'].values

scaler = StandardScaler()
X_extreme = scaler.fit_transform(X_extreme)

gkf = GroupKFold(n_splits=5)
all_probs=[]
all_labels=[]
roc_scores=[]
f1_scores=[]
acc_scores=[]

for tr,va in gkf.split(X_extreme,y_extreme,groups_extreme):
    model = ExtremeNet(X_extreme.shape[1]).to(DEVICE)
    model.load_state_dict(torch.load("models/extreme_model.pt"))
    model.eval()

    Xv = torch.tensor(X_extreme[va], dtype=torch.float32).to(DEVICE)

    with torch.no_grad():
        logits = model(Xv).cpu().numpy()
        probs = torch.sigmoid(torch.tensor(logits)).numpy()
        preds = (probs > 0.5).astype(int)

    all_probs.extend(probs)
    all_labels.extend(y_extreme[va])

    roc_scores.append(roc_auc_score(y_extreme[va], probs))
    f1_scores.append(f1_score(y_extreme[va], preds))
    acc_scores.append(accuracy_score(y_extreme[va], preds))

print("Extreme Weather ROC AUC:", np.mean(roc_scores))

# ===== ROC Curve =====
fpr, tpr, _ = roc_curve(all_labels, all_probs)
plt.figure()
plt.plot(fpr, tpr)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Extreme Weather Model")
plt.savefig("reports/roc_curve.png")
plt.close()

# ===== Confusion Matrix =====
preds_final = (np.array(all_probs) > 0.5).astype(int)
cm = confusion_matrix(all_labels, preds_final)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Extreme Weather")
plt.savefig("reports/confusion_matrix.png")
plt.close()

# ===== Metrics Bar Chart =====
metrics = [np.mean(roc_scores), np.mean(f1_scores), np.mean(acc_scores)]
labels = ["ROC AUC", "F1 Score", "Accuracy"]

plt.figure()
plt.bar(labels, metrics)
plt.title("Extreme Weather Model Metrics")
plt.savefig("reports/extreme_metrics.png")
plt.close()