# src/train_extreme_model.py

import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score

from models import ExtremeNet

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

df = pd.concat([
    pd.read_parquet("vari_cache/base_IA.parquet"),
    pd.read_parquet("vari_cache/base_IL.parquet"),
], ignore_index=True)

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
roc_scores, f1_scores, acc_scores = [], [], []

for fold, (tr, va) in enumerate(gkf.split(X_extreme, y_extreme, groups_extreme)):

    model = ExtremeNet(X_extreme.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    Xt = torch.tensor(X_extreme[tr], dtype=torch.float32).to(DEVICE)
    yt = torch.tensor(y_extreme[tr], dtype=torch.float32).to(DEVICE)
    Xv = torch.tensor(X_extreme[va], dtype=torch.float32).to(DEVICE)

    for epoch in range(150):
        opt.zero_grad()
        outputs = model(Xt)
        loss = loss_fn(outputs, yt)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        logits = model(Xv).cpu().numpy()
        probs = torch.sigmoid(torch.tensor(logits)).numpy()
        preds = (probs > 0.5).astype(int)

    roc = roc_auc_score(y_extreme[va], probs)
    f1 = f1_score(y_extreme[va], preds)
    acc = accuracy_score(y_extreme[va], preds)

    roc_scores.append(roc)
    f1_scores.append(f1)
    acc_scores.append(acc)

    print(f"Fold {fold+1} ROC AUC: {roc:.3f}, F1: {f1:.3f}, Acc: {acc:.3f}")

print("\nFINAL EXTREME WEATHER MODEL")
print("ROC AUC:", np.mean(roc_scores))
print("F1:", np.mean(f1_scores))
print("Accuracy:", np.mean(acc_scores))

torch.save(model.state_dict(), "models/extreme_model.pt")