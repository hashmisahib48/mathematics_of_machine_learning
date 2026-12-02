# Inheritance, super(), for-else and warnings.
import warnings

class Counts:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
    def fit(self, X):
        X = self._prep(X)                     # the hook
        self.count_ = [sum(c) + self.alpha for c in zip(*X)]
        return self
    def _prep(self, X):                       # default: no change
        return X

class Presence(Counts):
    def __init__(self, alpha=1.0, threshold=0.5):
        super().__init__(alpha)               # the parent's settings
        self.threshold = threshold
    def _prep(self, X):                       # replaces the hook
        return [[int(v > self.threshold) for v in row] for row in X]

def first_negative(values):
    for k, v in enumerate(values):
        if v < 0:
            break
    else:                                     # the loop never broke
        warnings.warn("no negative value")
        return None
    return k

X = [[0.2, 3.0], [0.9, 0.0], [0.7, 1.5]]
print(Counts().fit(X).count_, Presence().fit(X).count_)
print("first negative at", first_negative([3, -1, 2]))
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    first_negative([1, 2])
print(len(caught), "warning:", caught[0].message)
