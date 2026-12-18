"""State crime 2009: four linkages, cophenetic correlation, Ward cut."""
import numpy as np
import statsmodels.api as sm
from scipy.cluster.hierarchy import linkage, cophenet, fcluster
from scipy.spatial.distance import pdist
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler

df = sm.datasets.statecrime.load_pandas().data
df.index = df.index.str.strip()
X = StandardScaler().fit_transform(df)
d = pdist(X)
for L in ["single", "complete", "average", "ward"]:
    Z = linkage(X, method=L)
    lab = fcluster(Z, t=4, criterion="maxclust")
    sizes = sorted(np.bincount(lab)[1:].tolist(), reverse=True)
    print(f"{L:8s} r_c = {cophenet(Z, d)[0]:.3f}   sizes {sizes}")

ward = AgglomerativeClustering(n_clusters=None, distance_threshold=7.5)
lab = ward.fit_predict(X)
print("clusters at t = 7.5:", ward.n_clusters_)
g = df[["violent", "murder", "poverty", "single", "urban"]].groupby(lab)
print(g.mean().round(1).assign(n=g.size()).to_string())
print("alone:", list(df.index[lab == np.argmin(np.bincount(lab))]))
