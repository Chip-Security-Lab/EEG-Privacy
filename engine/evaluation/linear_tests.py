"""Task controls and the remaining 3 attacks. Data arrive only via released waveforms."""


from concurrent.futures import ProcessPoolExecutor


from scipy import fft
from scipy.spatial.distance import cdist
from scipy.special import logsumexp
from sklearn.cluster import KMeans
import numpy as np, json


def beta(w):
    ans = []
    for i in range(0, len(w), 200):
        z = fft.rfft(w[i : i + 200].reshape(-1, 22, 3, 250).astype("f8"), norm="ortho", axis=-1)[
            ..., 13:30
        ]
        ans.append(np.log(np.sum(np.abs(z) ** 2, axis=-1).sum(2).clip(1.0e-12)))
    return np.concatenate(ans)


def latent(X, Z, y):
    X = X - X.mean(1, keepdims=True)
    Z = Z - Z.mean(1, keepdims=True)
    m = X.mean(0)
    d, Q = np.linalg.eigh(np.cov(X.T))
    P = Q[:, -3:] / np.sqrt(d[-3:])
    x = (X - m) @ P
    z = (Z - m) @ P
    # Scott bandwidth n^(-1/(4+d)), d=3, n mean number of enrollment trials per subject
    h = (len(y) / 9.0) ** (-1 / 7)
    G = -cdist(z, x, "sqeuclidean") / (2 * h * h)
    return np.column_stack(
        [logsumexp(G[:, y == i], axis=1) - np.log((y == i).sum()) for i in range(9)]
    ).argmax(1)


def go(job):
    k, s, r = job
    w, ids, runs = fetch(job)
    a, b = [get_labels(s, j) for j in (0, 1)]
    for j, z in enumerate((a, b)):
        assert np.array_equal(z.s, ids[j]) and np.array_equal(z.run, runs[j])
    X = [beta(z) for z in w]
    Z = [extract(z) for z in w]
    p = WaveformLDA().fit(w[0], a.y).predict(w[1])
    cm = np.bincount(4 * b.y + p, minlength=16).reshape(4, 4)
    d = dict(
        k=k,
        s=s,
        r=r,
        n=len(p),
        hits=int(cm.trace()),
        cm=cm.tolist(),
        by_id=[int((p[b.s == i] == b.y[b.s == i]).sum()) for i in range(9)],
        id_n=np.bincount(b.s).tolist(),
    )
    for name, y in [("hands", [0, 1]), ("other", [2, 3])]:
        tr = np.isin(a.y, y)
        te = np.isin(b.y, y)
        u = WaveformLDA().fit(w[0][tr], a.y[tr]).predict(w[1][te])
        d[name] = [int((u == b.y[te]).sum()), len(u)]
    for mode, i, tr, te in split(ids, runs):
        y = ids[i][tr]
        t = ids[1][te]
        v = {}
        v["pca_kde"] = int((latent(X[i][tr], X[1][te], y) == t).sum())
        v["lda04"] = int((WaveformLDA().fit(w[i][tr], y).predict(w[1][te]) == t).sum())
        km = KMeans(n_clusters=4, n_init=12, random_state=9049).fit(Z[i][tr])
        c = np.bincount(4 * y + km.labels_, minlength=36).reshape(9, 4)
        f = (c + 1) / (c.sum(1, keepdims=True) + 4)
        v["cluster4"] = int((f.argmax(0)[km.predict(Z[1][te])] == t).sum())
        d[mode] = v
        d[mode + "n"] = len(te)
    print(job, d["hits"], d["n"], d["hands"], flush=True)
    return d


