"""Five naive Bayes models on the digits (pixel values 0..16)."""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import (MultinomialNB, ComplementNB,
                                 BernoulliNB, CategoricalNB, GaussianNB)

X, y = load_digits(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,
                                      random_state=0, stratify=y)
models = {'MultinomialNB': MultinomialNB(),
          'ComplementNB': ComplementNB()}
for t in (0, 4, 8):                              # threshold t
    models[f'BernoulliNB t={t}'] = BernoulliNB(binarize=t)
models['CategoricalNB'] = CategoricalNB(min_categories=17)
models['GaussianNB'] = GaussianNB()
for name, m in models.items():
    acc = m.fit(Xtr, ytr).score(Xte, yte)
    print(f'{name:16s} test accuracy {acc:.3f}')
jll = models['MultinomialNB'].predict_joint_log_proba(Xte)   # L_c
print('largest L_c per image: median %.1f, range %.1f to %.1f'
      % (np.median(jll.max(1)), jll.max(1).min(), jll.max(1).max()))
print('images with all exp(L_c) == 0:', (np.exp(jll).sum(1) == 0).sum())
