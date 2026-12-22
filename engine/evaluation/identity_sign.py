"""Check for negative association induced by historical centering. Only enrollment trials fit the signs."""



import csv


def exportcsv(name, data):
    with (HERE / name).open("w", encoding="utf-8-sig", newline="") as f:
        t = csv.DictWriter(f, fieldnames=data[0])
        t.writeheader()
        t.writerows(data)


import numpy as np
from scipy import linalg
from concurrent.futures import ProcessPoolExecutor


def lda(A, B, y):
    a = A.astype("f8")
    mu = a.mean(0)
    sd = a.std(0).clip(1.0e-9)
    X = (a - mu) / sd
    Z = (B - mu) / sd
    n, d = X.shape
    Y = np.eye(9)[y]
    means = Y.T @ X / Y.sum(0)[:, None]
    R = X - means[y]
    if d <= n:
        V = linalg.solve(R.T @ R + 0.4 * n * np.eye(d), means.T, assume_a="pos")
    else:
        V = (
            means.T - R.T @ linalg.solve(R @ R.T + 0.4 * n * np.eye(n), R @ means.T, assume_a="pos")
        ) / (0.4 * n)
    return Z @ V - 0.5 * (means.T * V).sum(0)


def one(job):
    s, r, tag = job
    dat=[{k:F[k]for k in ['phase','space','low','first']}for F in FF]
    labels=ids98
    runs=runs98
    ans = []
    for mode in ["cross", "later"]:
        i = int(mode == "later")
        tr = (runs[i] <= 3) if i else (runs[i] > 0)
        te = (runs[1] > 3) if i else (runs[1] > 0)
        ys = labels[i][tr]
        yt = labels[1][te]
        # validate sign on the enrolled runs only: run 1 -> 2,3 or runs 1-3 -> 4-6.
        early = runs[i][tr] <= (1 if i else 3)
        scores = {}
        val = {}
        for key in dat[i]:
            x = dat[i][key][tr]
            z = dat[1][key][te]
            scores[key] = lda(x, z, ys)
            val[key] = lda(x[early], x[~early], ys[early])

        def combine(d):
            return sum(
                (v - v.mean(1, keepdims=True)) / v.std(1, keepdims=True).clip(1e-9)
                for v in d.values()
            )

        for sk in [scores, val]:
            sk["both"] = combine({k: sk[k] for k in ["phase", "space"]})
            sk["three"] = combine({k: sk[k] for k in ["phase", "space", "low"]})
        for k, p in scores.items():
            p0 = val[k]
            u = int((p0.argmax(1) == ys[~early]).sum())
            v = int((p0.argmin(1) == ys[~early]).sum())
            a = int((p.argmax(1) == yt).sum())
            b = int((p.argmin(1) == yt).sum())
            # paired sign check is meaningful when test and enrollment share the recording chronology.
            ans.append(
                dict(
                    src=s,
                    seed=r,
                    tag=tag,
                    metric=mode,
                    key=k,
                    n=len(yt),
                    pos=a,
                    neg=b,
                    fitN=len(p0),
                    fitpos=u,
                    fitneg=v,
                    adaptive=b if v > u else a,
                )
            )
    print(
        tag,
        s,
        r,
        [(k["metric"], k["key"], k["pos"], k["neg"], k["adaptive"]) for k in ans],
        flush=True,
    )
    return ans


