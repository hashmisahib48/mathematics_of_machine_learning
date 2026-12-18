"""Five k-means variants on the 1797 digits, ten seeds each."""
import numpy as np
from sklearn.cluster import BisectingKMeans, KMeans, MiniBatchKMeans
from sklearn.datasets import load_digits
from sklearn.metrics import adjusted_rand_score

X, y = load_digits(return_X_y=True)
models = {
    "KMeans": lambda s: KMeans(10, random_state=s),
    "MiniBatch, b=1024": lambda s: MiniBatchKMeans(10, random_state=s),
    "MiniBatch, b=100": lambda s: MiniBatchKMeans(
        10, batch_size=100, random_state=s),
    "Bisecting": lambda s: BisectingKMeans(10, random_state=s),
    "Bisecting, n_init=5": lambda s: BisectingKMeans(
        10, n_init=5, random_state=s)}
print(f"{'method':20s} J/1e6   (min - max)        ARI")
for name, make in models.items():
    fits = [make(s).fit(X) for s in range(10)]
    J = np.array([m.inertia_ for m in fits]) / 1e6
    A = np.mean([adjusted_rand_score(y, m.labels_) for m in fits])
    print(f"{name:20s} {J.mean():.4f}  ({J.min():.4f} - {J.max():.4f})"
          f"  {A:.3f}")
