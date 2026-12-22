"""Post-hoc localization of beta leakage. All views computed solely from one final time-domain release."""


import time, numpy as np
from scipy import fft, linalg
from scipy.spatial.distance import cdist
from scipy.special import logsumexp
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.svm import SVC
from concurrent.futures import ProcessPoolExecutor


def ft(w):
    z = fft.rfft(w.reshape(-1, 22, 3, 250).astype("f8"), axis=-1, norm="ortho")
    a = z[..., 13:30]
    F = a.reshape(len(w), 22, -1)
    p = (abs(a) ** 2).sum(-1).clip(1.0e-12)
    r = np.log(p.sum(2))
    rp = r - r.mean(1, keepdims=True)
    u = np.log(p)
    up = u - u.mean(1, keepdims=True)
    nu = F / np.linalg.norm(F, axis=2, keepdims=True).clip(1.0e-12)
    i, j = np.triu_indices(22, 1)
    c = (nu @ nu.conj().swapaxes(1, 2))[:, i, j]
    unit = F / abs(F).clip(1.0e-12)
    h = (unit @ unit.conj().swapaxes(1, 2))[:, i, j] / F.shape[-1]

    def flat(*args):
        return np.column_stack([v.reshape(len(w), -1) for v in args])

    delta = np.log(abs(a).clip(1.0e-12))
    phase = flat(h.real, h.imag)
    d = np.diff(u, axis=2)
    outer = np.log(
        np.column_stack(
            [
                (abs(z[..., l:k]) ** 2).sum((2, 3))
                for l, k in [(1, 4), (4, 8), (8, 13), (30, 46), (46, 126)]
            ]
        ).clip(1.0e-12)
    )
    other = np.concatenate([z[..., :13], z[..., 30:]], axis=-1)
    return (
        dict(
            rel=rp,
            tot=r,
            sec=flat(up),
            outside=outer,
            phaseonly=phase,
            corronly=flat(c.real, c.imag),
            slope=flat(d),
            resid=flat(delta - delta.mean(-1, keepdims=True)),
            seqfull=flat(rp, u, u.std(2)),
        ),
        other,
        F,
    )


def fitcv(X, Z, y, k):
    m = X.mean(0)
    sd = X.std(0).clip(1.0e-10)
    x = (X - m) / sd
    z = (Z - m) / sd
    d = x.shape[1]
    g = {}
    forest = ExtraTreesClassifier(
        n_estimators=160, random_state=4320, n_jobs=1, min_samples_leaf=2, class_weight="balanced"
    ).fit(x, y)
    g[k + "_tree"] = forest.predict_proba(z)
    if k not in ["rel", "tot", "sec"]:
        return g
    a = cdist(x, x, "sqeuclidean") / d
    b = cdist(z, x, "sqeuclidean") / d
    svc = SVC(C=5.0, kernel="precomputed", cache_size=128).fit(np.exp(-a), y)
    g[k + "_svm"] = svc.decision_function(np.exp(-b))
    mw = np.stack([x[y == i].mean(0) for i in range(9)])
    cx = np.stack([np.cov(x[y == i], rowvar=False) for i in range(9)])
    pool = cx.mean(0)
    for q, name in [(0.0, "lda"), (0.5, "qda")]:
        scores = []
        for i in range(9):
            t = (1 - q) * pool + q * cx[i] + 0.25 * np.eye(d)
            v = linalg.cholesky(t, lower=True)
            dif = linalg.solve_triangular(v, (z - mw[i]).T, lower=True)
            scores.append(-np.square(dif).sum(0) * 0.5 - np.log(np.diag(v)).sum())
        g[k + "_" + name] = np.column_stack(scores)
    g[k + "_kde"] = np.column_stack(
        [logsumexp(-3 * b[:, y == i], axis=1) - np.log((y == i).sum()) for i in range(9)]
    )
    return g


def calc(j):
    st = time.time()
    w, y, runs = fetch(j)
    base = None
    feats = []
    qa = []
    for b, x in enumerate(w):
        u, other, F = ft(x)
        feats.append(u)
        if base:
            z = fft.rfft(base[b].reshape(-1, 22, 3, 250).astype("f8"), axis=-1, norm="ortho")
            h = z[..., 13:30].reshape(len(x), 22, -1)
            r = np.concatenate([z[..., :13], z[..., 30:]], axis=-1)
            outside = float(np.linalg.norm(r - other) / np.linalg.norm(r))
            ph = float(np.linalg.norm(F - abs(F) * h / abs(h).clip(1e-10)) / np.linalg.norm(F))
            qa.append([outside, ph])
            assert outside < 1.0e-6 and ph < 1.0e-5
            del z, r, h
        del F, other
    ans = {"qa": qa}
    for mode, src, tr, te in split(y, runs):
        d = {}
        for k in feats[0]:
            d.update(fitcv(feats[src][k][tr], feats[1][k][te], y[src][tr], k))

        def combine(names):
            v = np.stack([d[h] for h in names])
            return ((v - v.mean(2, keepdims=True)) / v.std(2, keepdims=True).clip(1.0e-8)).mean(0)

        d["relvote"] = combine(["rel_lda", "rel_svm", "rel_tree", "rel_qda", "rel_kde"])
        d["energyvote"] = combine(["relvote", "tot_lda", "sec_qda", "seqfull_tree", "sec_tree"])
        ans[mode] = {h: tab(y[1][te], g.argmax(1)) for h, g in d.items()}
    save("focus", j, ans)
    print(
        key(j),
        round(time.time() - st, 1),
        [
            max((round(100 * np.trace(m) / np.sum(m), 2), k) for k, m in ans[h].items())
            for h in ("cross", "later")
        ],
        flush=True,
    )


