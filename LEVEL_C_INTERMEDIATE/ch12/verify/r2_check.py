"""Algorithm 12.2 (verify/r2.py) against AdaBoostRegressor on the diabetes data, three losses and two learning rates."""
import numpy as np, sklearn.ensemble as ens
from sklearn.datasets import load_diabetes
from r2 import AdaBoostRegressor
X, y = load_diabetes(return_X_y=True)
for loss in ['linear', 'square', 'exponential']:
    for nu in [1.0, 0.5]:
        o = AdaBoostRegressor(100, nu, loss, random_state=0).fit(X, y)
        r = ens.AdaBoostRegressor(n_estimators=100, learning_rate=nu, loss=loss, random_state=0).fit(X, y)
        m = len(o.estimators_)
        print(f'{loss:>11} nu={nu} M={m}/{len(r.estimators_)} alpha diff {np.abs(o.estimator_weights_ - r.estimator_weights_[:m]).max():.1e}'
              f' predict diff {np.abs(o.predict(X) - r.predict(X)).max():.1e}')
