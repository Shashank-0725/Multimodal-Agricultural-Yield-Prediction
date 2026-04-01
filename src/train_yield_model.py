# src/train_yield_model.py

import pandas as pd
import numpy as np
from collections import defaultdict
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score

from models import YieldNet

DEVICE="cuda" if torch.cuda.is_available() else "cpu"

df = pd.concat([
    pd.read_parquet("data/processed/base_IA.parquet"),
    pd.read_parquet("data/processed/base_IL.parquet"),
], ignore_index=True)

X = df.drop(columns=["yield","fips","state","year"]).values
y = df["yield"].values
groups = df["fips"].values

state_vals=defaultdict(list)
for yi,g in zip(y,groups):
    state_vals[g[:2]].append(yi)

mu={s:np.mean(v) for s,v in state_vals.items()}
sd={s:np.std(v)+1e-6 for s,v in state_vals.items()}

y_norm=np.array([(yi-mu[g[:2]])/sd[g[:2]] for yi,g in zip(y,groups)])

X = StandardScaler().fit_transform(X)

gkf=GroupKFold(5)
scores=[]

for i,(tr,va) in enumerate(gkf.split(X,y_norm,groups)):
    m=YieldNet(X.shape[1]).to(DEVICE)
    opt=torch.optim.Adam(m.parameters(),1e-3)
    loss_fn=torch.nn.MSELoss()

    Xt = torch.tensor(X[tr], dtype=torch.float32).to(DEVICE)
    yt = torch.tensor(y_norm[tr], dtype=torch.float32).to(DEVICE)
    Xv = torch.tensor(X[va], dtype=torch.float32).to(DEVICE)

    for _ in range(200):
        loss=loss_fn(m(Xt),yt)
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        preds=m(Xv).cpu().numpy()

    r2=r2_score(y_norm[va],preds)
    scores.append(r2)
    print(f"Fold {i+1} R²:",round(r2,3))

print("FINAL MEAN R²:",round(np.mean(scores),3))

torch.save(m.state_dict(), "models/yieldnet_model.pt")