# Keyword-only arguments, class attributes, getattr, unpacking.
class Tree:
    splitter = "best"                       # a class attribute
    def __init__(self, depth=None, *, seed=0):
        self.depth, self.seed = depth, seed
    def describe(self):
        return f"{type(self).__name__} {self.splitter} {self.depth}"

class RandomTree(Tree):
    splitter = "random"                     # replaces the parent's
    predict = Tree.describe                 # a second name

print(Tree(3).describe(), "|", RandomTree(seed=1).predict())
try:
    Tree(3, 1)                              # seed must be named
except TypeError as err:
    print(type(err).__name__, str(err).split(" but")[0])

class Running:
    def partial_fit(self, batch):
        n0 = getattr(self, "n_seen_", 0)    # 0 before the first call
        self.n_seen_ = n0 + len(batch)
        return self
r = Running().partial_fit([1, 2, 3]).partial_fit([4, 5])
print("seen:", r.n_seen_, hasattr(Running(), "n_seen_"))

parts = [("all", 10.0)]
parts[0:1] = [("left", 4.0), ("right", 1.5)]   # one item becomes two
print([name for name, *_ in parts], max(s for *_, s in parts))
LOGK = {"gaussian": lambda u: -u ** 2 / 2, "exponential": lambda u: -u}
rule = {"half": 0.5, "quarter": 0.25}
for bw in ["half", 0.8]:
    h = rule.get(bw, bw)                    # a name or a number
    print(bw, h, [f(2 / h) for f in LOGK.values()])
