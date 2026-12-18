"""Numbers quoted in the text of Chapter 1 that are not printed by a listing."""
import numpy as np, inspect
from sklearn.datasets import load_wine, load_breast_cancer, load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LassoCV, ElasticNet
from sklearn.ensemble import AdaBoostClassifier
W = load_wine(); X, y = W.data, W.target
print('wine', X.shape, np.bincount(y), 'alcohol range', X[:, 0].min(), X[:, 0].max())
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
print('split', len(y_tr), len(y_te), 'one test wine', round(1 / 45, 3), 'test counts', np.bincount(y_te))
print('wine 0 cultivar', y[0], 'wine 60 cultivar', y[60])
print('batches', [len(b) for b in np.array_split(np.arange(178), 4)])
print('elastic net lambda1 lambda2', 0.05 * 0.5, 0.05 * 0.5)
print('LassoCV alphas default', inspect.signature(LassoCV).parameters['alphas'].default)
print('AdaBoost default learner', AdaBoostClassifier().fit(X, y).estimators_[0].max_depth, 'n_estimators', AdaBoostClassifier().n_estimators)
print('slate', 0.25 * 4, (1 - 0.25) * 4 / 10, 0.25 * 4 + (1 - 0.25) * 4 / 10)
print('preview share PC1+PC2', 0.362 + 0.192)
B = load_breast_cancer(); print('cancer', B.data.shape, 'malignant', (B.target == 0).sum(), 'benign', (B.target == 1).sum())
D = load_diabetes(); print('diabetes', D.data.shape)
print('feature 1, 10:', W.feature_names[1], W.feature_names[10])
