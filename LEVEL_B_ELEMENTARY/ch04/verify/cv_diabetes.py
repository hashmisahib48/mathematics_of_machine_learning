# ElasticNetCV chooses alpha and l1_ratio on the diabetes data
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_diabetes(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,
                                      random_state=0)
ratios = [0.1, 0.5, 0.7, 0.9, 0.95, 1.0]
cv = KFold(5, shuffle=True, random_state=0)
model = make_pipeline(StandardScaler(),
                      ElasticNetCV(l1_ratio=ratios, cv=cv))
model.fit(Xtr, ytr)
en = model[-1]
print("mse_path_ shape:", en.mse_path_.shape)
best = en.mse_path_.mean(axis=2).min(axis=1)    # per l1_ratio
for r, m in zip(ratios, best):
    print(f"  l1_ratio={r:<4}  best CV MSE={m:7.1f}")
print("chosen alpha_, l1_ratio_:", round(en.alpha_, 3), en.l1_ratio_)
print("nonzero weights:", int((en.coef_ != 0).sum()), "of 10")
print("test R^2:", round(model.score(Xte, yte), 4))
