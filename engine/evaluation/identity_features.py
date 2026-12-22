"""Fixed feature families on the released 22-by-750 waveform, no training-time side data except enrolled identities."""


import time, numpy as np
from scipy import fft, linalg
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.svm import SVC
from concurrent.futures import ProcessPoolExecutor

bands = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 46), (46, 126)]
I, J = np.triu_indices(22, 1)


def flat(*args):
    return np.column_stack([x.reshape(len(x), -1) for x in args]).astype("float32")


def unit(z):
    return z / np.maximum(1.0e-12, np.abs(z))


def features(wave):
    v = np.asarray(wave, "f8")
    out = {"wave": wave.reshape(len(wave), -1)}
    z = fft.rfft(v.reshape(-1, 22, 3, 250), axis=-1, norm="ortho")
    del v
    first = z[:, :, 0, 1:8]
    f = first
    out["first"] = flat(f.real, f.imag)
    out["angle"] = flat(unit(f).real, unit(f).imag)
    out["delta"] = flat(unit(f[:, :, :3]).real, unit(f[:, :, :3]).imag)
    zz = z[:, :, :, 1:8]
    u = unit(zz)
    out["low"] = flat(u.real, u.imag, zz.real, zz.imag)
    del zz, u
    power = []
    shape = []
    logc = []
    coupling = []
    beta = []
    for l, h in bands:
        a = z[:, :, :, l:h]
        b = a.reshape(len(z), 22, -1)
        ps = (abs(a) ** 2).sum(-1).clip(1.0e-12)
        power.append(np.log(ps))
        shape.append(np.log((abs(a) ** 2).mean(2).clip(1.0e-12)) - np.log(ps.mean(2)[:, :, None]))
        # trace-normalized shrinkage log covariance, and phase-only complex coherence
        cov = (b @ b.conj().swapaxes(1, 2)).real
        cov = cov / cov.trace(axis1=1, axis2=2)[:, None, None]
        e, Q = np.linalg.eigh(0.90 * cov + 0.10 * np.eye(22) / 22)
        r = (Q * np.log(e)[:, None, :]) @ Q.swapaxes(1, 2)
        logc.extend((r[:, I, J] * np.sqrt(2.0), r.diagonal(axis1=1, axis2=2)))
        g = unit(b)
        c = (g @ g.conj().swapaxes(1, 2))[:, I, J] / g.shape[-1]
        coupling.extend((c.real, c.imag))
        if l == 13:
            m = np.log(ps.sum(2))
            m -= m.mean(1, keepdims=True)
            beta = [m, np.log(ps), np.std(np.log(ps), axis=2), r[:, I, J]]
    out["power"] = flat(*power)
    out["shape"] = flat(*shape)
    out["space"] = flat(*logc)
    out["phase"] = flat(*coupling)
    out["beta"] = flat(*beta)
    return out


def trainfit(A, B, y, which):
    a = A.astype("f8")
    mu = a.mean(0)
    sd = a.std(0).clip(1.0e-9)
    X = (a - mu) / sd
    Z = (B - mu) / sd
    n, d = X.shape
    Y = np.eye(9)[y]
    means = Y.T @ X / Y.sum(0)[:, None]
    var = (Y.T @ (X * X)) / Y.sum(0)[:, None] - means**2
    v = 0.4 * var + 0.6
    G = Z @ (means / v).T - 0.5 * (Z * Z) @ (1.0 / v).T - 0.5 * ((means**2 / v) + np.log(v)).sum(1)
    R = X - means[y]
    if d <= n:
        W = linalg.solve(R.T @ R + 0.4 * n * np.eye(d), means.T, assume_a="pos")
    else:
        W = (
            means.T - R.T @ linalg.solve(R @ R.T + 0.4 * n * np.eye(n), R @ means.T, assume_a="pos")
        ) / (0.4 * n)
    H = Z @ W - 0.5 * (means.T * W).sum(0)
    result = {which + "_lda": H, which + "_nb": G}
    if which in ("first", "beta", "power", "angle", "space"):
        # Precomputed RBF kernel, no target data used for scaling.
        def kernel(X, T):
            return np.exp((2 * X @ T.T - (X * X).sum(1)[:, None] - (T * T).sum(1)[None, :]) / d)

        clf = SVC(C=5.0, kernel="precomputed", cache_size=128)
        clf.fit(kernel(X, X), y)
        result[which + "_svm"] = clf.decision_function(kernel(Z, X))
    if which in ("first", "beta", "power"):
        clf = ExtraTreesClassifier(
            n_estimators=160,
            random_state=4320,
            n_jobs=1,
            min_samples_leaf=2,
            class_weight="balanced",
        )
        clf.fit(X, y)
        result[which + "_tree"] = clf.predict_proba(Z)
    return result


def calc(j):
    st = time.time()
    waves, y, r = fetch(j)
    F = [features(w) for w in waves]
    ans = {}
    for mode, src, tr, te in split(y, r):
        d = {}
        for h in F[0]:
            d.update(trainfit(F[src][h][tr], F[1][h][te], y[src][tr], h))

        def avg(names):
            # scores centered and normalized across the nine candidate IDs for a single trial
            val = np.stack([d[n] for n in names])
            return (
                (val - val.mean(2, keepdims=True)) / val.std(2, keepdims=True).clip(1.0e-9)
            ).mean(0)

        d["mixlow"] = avg(["first_lda", "angle_lda", "delta_lda", "low_lda"])
        d["mixamp"] = avg(["beta_svm", "beta_lda", "power_lda", "space_lda", "shape_lda"])
        d["mixall"] = avg(["mixlow", "mixamp", "wave_lda", "phase_lda"])
        assert all(np.isfinite(t).all() for t in d.values())
        ans[mode] = {h: tab(y[1][te], scores.argmax(1)) for h, scores in d.items()}
    save("classic", j, ans)
    print(
        key(j),
        round(time.time() - st, 1),
        [
            max((round(100 * np.trace(m) / np.sum(m), 2), k) for k, m in d.items())
            for d in ans.values()
        ],
        flush=True,
    )


