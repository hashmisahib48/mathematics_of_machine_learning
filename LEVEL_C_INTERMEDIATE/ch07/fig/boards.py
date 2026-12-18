"""The slates in the sidebar of Chapter 7: the small steps of the derivations."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from slate import hang
B = {
 'bCore': [('h', 'Core points by one distance'),
           ('t', 'Sort the distances from $\\mathbf{x}_i$ to all points, itself first:'),
           ('m', r'$0=d_1\leq d_2\leq\cdots\leq d_n$'),
           ('t', 'The ball of radius $\\varepsilon$ holds exactly the points with $d_j\\leq\\varepsilon$, so'),
           ('m', r'$n_i\geq m\ \Leftrightarrow\ d_m(\mathbf{x}_i)\leq\varepsilon$'),
           ('t', 'Ties do not matter: equal distances are all in the ball or all out of it.')],
 'bComp': [('h', 'Clusters as components'),
           ('t', 'Between core points, direct reachability is symmetric; chains can be joined and reversed, so reachability among core points is an equivalence relation.'),
           ('t', 'Join two core points by an edge when their distance is at most $\\varepsilon$. A cluster is one connected component of this graph, together with every border point within $\\varepsilon$ of it.'),
           ('t', 'A border point within $\\varepsilon$ of two components may join either: the only freedom in the definition.')],
 'bDiff': [('h', 'One number per message'),
           ('t', 'A message to $c_i$ is a function $\\mu(c_i)$ with $n$ values. The constraint of candidate $k$ only asks whether $c_i=k$, so $\\mu$ takes two values, $\\mu(k)$ and $\\mu(\\neq k)$.'),
           ('t', 'Adding a constant to a message does not change any maximizer. Only the difference counts:'),
           ('m', r'$\mu(k)-\mu(\neq k)$')],
 'bSelf': [('h', 'The self-availability'),
           ('t', 'If $c_k=k$, every other point joins $k$ exactly when its message is positive, which adds'),
           ('m', r'$\sum_{i^{\prime}\neq k}\max\left(0,\,r(i^{\prime},k)\right)$'),
           ('t', 'If $c_k\\neq k$, no point may choose $k$, which adds 0. The difference is $a(k,k)$: never negative, since others can only support $k$.')],
}
if __name__ == '__main__':
    os.makedirs(os.path.join(HERE, 'png'), exist_ok=True)
    for k, v in B.items():
        hang('H3', v, os.path.join(HERE, 'png', k + '.png')); print(k)
