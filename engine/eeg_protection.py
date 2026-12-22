"""Original low-level Fourier and band-perturbation library. For this experiment use main.py.
The old standalone protect_split interface below is not called by Scheme C.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace as Bag
from typing import Iterator
import numpy as np
from scipy import fft, linalg
from threadpoolctl import threadpool_limits

CHANNELS = (
    "Fz",
    "FC3",
    "FC1",
    "FCz",
    "FC2",
    "FC4",
    "C5",
    "C3",
    "C1",
    "Cz",
    "C2",
    "C4",
    "C6",
    "CP3",
    "CP1",
    "CPz",
    "CP2",
    "CP4",
    "P1",
    "Pz",
    "P2",
    "POz",
)
FS = 250
SEEDS = (104729, 130363)
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 46)}
ORDER = ("alpha", "beta", "delta", "theta", "gamma")
DEFAULT_PHASE = (("delta", "common"), ("gamma", "relative"))
EPS = 1.0e-12
RETAIN = (0.04, 0.04, 1.0, 4.0)
BETA_BUDGET = 0.0999
DELTA_COMPRESSION = 0.60
h4 = linalg.helmert(4)
__all__ = [
    "CHANNELS",
    "FS",
    "SEEDS",
    "DEFAULT_PHASE",
    "protect_split",
    "protect_trial",
    "reconstruct_waveform",
    "ProtectedSplit",
    "initial_coefficients",
    "reconstruct_carriers",
]


@dataclass(frozen=True)
class _Settings:
    """按原实验中使用的 v3.2 默认参数生成底波。"""

    seed: int = 20261208
    energy_r: float = 0.0
    shape_r: float = 0.0
    phase_r: float = 0.0
    spatial_r: float = 0.0
    energy_rank: int = 3
    shape_rank: int = 1
    phase_rank: int = 2
    spatial_rank: int = 1
    reg: float = 0.1
    permutations: int = 199
    edge_selection: str = "maxT"
    edge_alpha: float = 0.1
    edge_quantile: float = 0.9
    factor_steps: int = 20
    factor_lr: float = 0.01
    factor_selected_weight: float = 5.0
    factor_keep_weight: float = 1.0
    factor_shape_weight: float = 8.0
    factor_anchor_weight: float = 0.05
    factor_batch: int = 64


@dataclass
class ProtectedSplit:
    """同一种子下的输出。train、test 按方案名索引。部署时只输出单个方案的波形。"""

    seed: int
    train: dict[str, np.ndarray]
    test: dict[str, np.ndarray]
    carrier: tuple[np.ndarray, np.ndarray]
    calibration: object
    diagnostics: dict


# ────────────────────────────────────────────────────────────────────
# 01  按秒分块与五个频带的能量、谱形、相位、空间相关保护
# ────────────────────────────────────────────────────────────────────


@dataclass
class Data:
    z: np.ndarray
    s: np.ndarray
    y: np.ndarray
    run: np.ndarray
    split: np.ndarray
    uid: np.ndarray
    fs: int
    channels: list

    def take(self, ix):
        return Data(
            self.z[ix],
            self.s[ix],
            self.y[ix],
            self.run[ix],
            self.split[ix],
            self.uid[ix],
            self.fs,
            self.channels,
        )


def masks(fs):
    f = np.fft.rfftfreq(fs, 1 / fs)
    return {b: (f >= lo) & (f < hi) for b, (lo, hi) in BANDS.items()}


def to_z(x, fs):
    # Input trial x channel x (3*fs), in microvolts. No taper; one-second orthogonal blocks.
    x = x.reshape(len(x), x.shape[1], 3, fs).transpose(0, 2, 1, 3)
    return fft.rfft(x, axis=-1, norm="ortho").astype(np.complex64)


def stable_scatter(w, s, y, run, kind):
    # Independent run halves; cross-products of task- or identity-centered cell means.
    # Missing cells are not imputed. Each (subject, task) cell is weighted equally.
    levels = np.unique(run)
    halves = [levels[::2], levels[1::2]]
    if not len(halves[1]):
        # Synthetic/other data with one run: deterministic disjoint trial halves per cell.
        ix = [[], []]
        for a in np.unique(s):
            for b in np.unique(y):
                ids = np.flatnonzero((s == a) & (y == b))
                ix[0].extend(ids[::2])
                ix[1].extend(ids[1::2])
        hs = [np.asarray(k, int) for k in ix]
    else:
        hs = [np.flatnonzero(np.isin(run, k)) for k in halves]
    cells = []
    for h in hs:
        cells.append(
            {
                (a, b): w[h[(s[h] == a) & (y[h] == b)]].mean(axis=(0, 1))
                for a in np.unique(s)
                for b in np.unique(y)
                if np.any((s[h] == a) & (y[h] == b))
            }
        )
    keys = sorted(set(cells[0]) & set(cells[1]))
    d = w.shape[-1]
    if not keys:
        return np.zeros((d, d))
    dif = []
    for c in cells:
        v = np.stack([c[k] for k in keys])
        group = np.array([k[1 if kind == "identity" else 0] for k in keys])
        out = v.copy()
        for g in np.unique(group):
            out[group == g] -= v[group == g].mean(0)
        dif.append(out)
    a, b = dif
    return (a.T @ b + b.T @ a) / (2 * len(keys))


def fit_block(w, tr, rank, reg):
    mu = w.mean(axis=(0, 1), dtype=np.float64)
    sd = np.maximum(w.std(axis=(0, 1), dtype=np.float64), 0.1)
    v = (w - mu) / sd
    d = v.shape[-1]
    gs = stable_scatter(v, tr.s, tr.y, tr.run, "identity")
    gy = stable_scatter(v, tr.s, tr.y, tr.run, "task")
    eig, evec = linalg.eigh(gs)
    gs = (evec * np.maximum(eig, 0)) @ evec.T
    val, vec = linalg.eigh(gy, gs + reg * np.eye(d))
    keep = min(rank, d - 1, int(np.sum(val > 1e-9)))
    if keep:
        U = linalg.qr(vec[:, -keep:], mode="economic")[0]
        V = linalg.null_space(U.T)
    else:
        U = np.empty((d, 0))
        V = np.eye(d)
    p = v.reshape(-1, d) @ U
    q = v.reshape(-1, d) @ V
    design = np.column_stack([np.ones(len(p)), p])
    coef = linalg.lstsq(design, q)[0]
    res = q - design @ coef
    cov = res.T @ res / max(1, len(res) - 1)
    eig, evec = linalg.eigh(cov)
    sqrt = (evec * np.sqrt(np.maximum(eig, 0))) @ evec.T
    # Output-only safety bounds; never clip relative to the original private input.
    lo = np.maximum(np.quantile(w.reshape(-1, d), 0.001, axis=0) - 2, -25)
    hi = np.minimum(np.quantile(w.reshape(-1, d), 0.999, axis=0) + 2, 30)
    if np.any(lo >= hi):
        raise ValueError("Invalid training log-energy bounds; inspect units")
    return dict(mu=mu, sd=sd, U=U, V=V, coef=coef, sqrt=sqrt, lo=lo, hi=hi, rank=keep)


def apply_residual_block(w, state, residual_r, rng):
    """
    Apply V2.1's task-subspace / residual replacement to a fitted block.
    state is fitted on source-training data only.
    """
    w = np.asarray(w, dtype=np.float64)
    mu, sd = state["mu"], state["sd"]
    U, V = state["U"], state["V"]
    coef, sqrt_cov = state["coef"], state["sqrt"]

    v = (w - mu) / sd
    p = v @ U
    q = v @ V
    conditional_mean = coef[0] + p @ coef[1:]

    noise = rng.standard_normal(q.shape) @ sqrt_cov
    q_new = (
        conditional_mean
        + residual_r * (q - conditional_mean)
        + np.sqrt(max(0.0, 1.0 - residual_r**2)) * noise
    )
    v_new = p @ U.T + q_new @ V.T
    out = v_new * sd + mu

    # Same output-only safety-bound principle as V2.1: do not clip relative
    # to the private input sample.
    out = np.clip(out, state["lo"], state["hi"])
    return out


def softmax_last(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - np.max(x, axis=-1, keepdims=True)
    ex = np.exp(np.clip(x, -50.0, 0.0))
    return ex / np.maximum(ex.sum(axis=-1, keepdims=True), EPS)


def unit_phasor(z):
    mag = np.abs(z)
    return np.divide(
        z,
        np.maximum(mag, EPS),
        out=np.ones_like(z, dtype=np.complex128),
        where=mag > EPS,
    )


def fit_energy_shape_phase(train, test, band, args, seed):
    """
    Fit on source train, then transform train and test independently.

    Returns transformed band coefficients plus target log-energy and
    target normalized spectral-shape distributions. Test S/Y labels are
    never passed to any fitting or transformation function.
    """
    mask = masks(train.fs)[band]
    ztr = train.z[..., mask].astype(np.complex128)
    zte = test.z[..., mask].astype(np.complex128)
    n_freq = int(mask.sum())
    n_channels = ztr.shape[2]

    # ---------- F1: per-electrode total band energy ----------
    e_tr = 2.0 * np.sum(np.abs(ztr) ** 2, axis=-1)
    loge_tr = np.log(np.maximum(e_tr, EPS))
    energy_state = fit_block(loge_tr, train, args.energy_rank, args.reg)

    # ---------- F2: normalized within-band spectral shape ----------
    power_tr = np.abs(ztr) ** 2
    total_tr = power_tr.sum(axis=-1, keepdims=True)
    p_tr = np.where(
        total_tr > EPS,
        power_tr / np.maximum(total_tr, EPS),
        1.0 / n_freq,
    )
    p_tr = np.maximum(p_tr, 1e-10)
    p_tr /= p_tr.sum(axis=-1, keepdims=True)
    clr_tr = np.log(p_tr)
    clr_tr -= clr_tr.mean(axis=-1, keepdims=True)

    shape_states = []
    for ch in range(n_channels):
        shape_states.append(fit_block(clr_tr[:, :, ch, :], train, args.shape_rank, args.reg))

    # ---------- F3: per-electrode phase profile on a real embedding ----------
    u_tr = unit_phasor(ztr)
    phase_vec_tr = np.concatenate([u_tr.real, u_tr.imag], axis=-1)
    phase_states = []
    for ch in range(n_channels):
        phase_states.append(fit_block(phase_vec_tr[:, :, ch, :], train, args.phase_rank, args.reg))

    # Test raw inputs for the same three blocks.
    e_te = 2.0 * np.sum(np.abs(zte) ** 2, axis=-1)
    loge_te = np.log(np.maximum(e_te, EPS))

    power_te = np.abs(zte) ** 2
    total_te = power_te.sum(axis=-1, keepdims=True)
    p_te = np.where(
        total_te > EPS,
        power_te / np.maximum(total_te, EPS),
        1.0 / n_freq,
    )
    p_te = np.maximum(p_te, 1e-10)
    p_te /= p_te.sum(axis=-1, keepdims=True)
    clr_te = np.log(p_te)
    clr_te -= clr_te.mean(axis=-1, keepdims=True)

    u_te = unit_phasor(zte)
    phase_vec_te = np.concatenate([u_te.real, u_te.imag], axis=-1)

    rng_tr = np.random.default_rng(seed + 101)
    rng_te = np.random.default_rng(seed + 202)

    loge_tr_new = apply_residual_block(loge_tr, energy_state, args.energy_r, rng_tr)
    loge_te_new = apply_residual_block(loge_te, energy_state, args.energy_r, rng_te)

    clr_tr_new = np.empty_like(clr_tr)
    clr_te_new = np.empty_like(clr_te)
    phase_tr_new = np.empty_like(phase_vec_tr)
    phase_te_new = np.empty_like(phase_vec_te)

    for ch in range(n_channels):
        clr_tr_new[:, :, ch, :] = apply_residual_block(
            clr_tr[:, :, ch, :], shape_states[ch], args.shape_r, rng_tr
        )
        clr_te_new[:, :, ch, :] = apply_residual_block(
            clr_te[:, :, ch, :], shape_states[ch], args.shape_r, rng_te
        )

        phase_tr_new[:, :, ch, :] = apply_residual_block(
            phase_vec_tr[:, :, ch, :], phase_states[ch], args.phase_r, rng_tr
        )
        phase_te_new[:, :, ch, :] = apply_residual_block(
            phase_vec_te[:, :, ch, :], phase_states[ch], args.phase_r, rng_te
        )

    p_tr_new = softmax_last(clr_tr_new)
    p_te_new = softmax_last(clr_te_new)

    def restore_phase(v):
        re = v[..., :n_freq]
        im = v[..., n_freq:]
        q = re + 1j * im
        return unit_phasor(q)

    u_tr_new = restore_phase(phase_tr_new)
    u_te_new = restore_phase(phase_te_new)

    # A unit-row-norm spectral factor before the spatial Gram stage.
    Wtr = np.sqrt(p_tr_new) * u_tr_new
    Wte = np.sqrt(p_te_new) * u_te_new

    # Exact total-energy restoration. Since each W row has norm one:
    # sum_k |Z'_{e,k}|^2 = 0.5 * exp(log-energy-target).
    amp_tr = np.sqrt(0.5 * np.exp(np.clip(loge_tr_new, -40.0, 40.0)))
    amp_te = np.sqrt(0.5 * np.exp(np.clip(loge_te_new, -40.0, 40.0)))
    ztr_pre = amp_tr[..., None] * Wtr
    zte_pre = amp_te[..., None] * Wte

    state_info = {
        "energy_rank_kept": int(energy_state["rank"]),
        "shape_rank_kept_sum": int(sum(s["rank"] for s in shape_states)),
        "phase_rank_kept_sum": int(sum(s["rank"] for s in phase_states)),
        "n_frequency_bins": n_freq,
        "n_channels": n_channels,
    }
    return ztr_pre, zte_pre, loge_tr_new, loge_te_new, p_tr_new, p_te_new, state_info


def normalized_factor(z_band):
    """
    z_band: trial x window x electrode x frequency.
    Return W with unit row norms, including zero-energy rows via a stable
    uniform fallback. Normally the upstream softmax already prevents zeros.
    """
    norm = np.linalg.norm(z_band, axis=-1, keepdims=True)
    W = np.divide(
        z_band,
        np.maximum(norm, EPS),
        out=np.zeros_like(z_band, dtype=np.complex128),
        where=norm > EPS,
    )
    zero = norm[..., 0] <= EPS
    if np.any(zero):
        k = z_band.shape[-1]
        W[zero] = 1.0 / np.sqrt(k)
    return W


def run_half_labels(data, seed):
    """
    Split by disjoint runs (odd/even run IDs). If there is only one run,
    split each original (subject, task) cell deterministically into halves.
    """
    n = len(data.s)
    half = np.full(n, -1, dtype=np.int8)
    runs = np.unique(data.run)
    if len(runs) >= 2:
        half[np.isin(data.run, runs[::2])] = 0
        half[np.isin(data.run, runs[1::2])] = 1
    else:
        rng = np.random.default_rng(seed)
        for sid in np.unique(data.s):
            for task in np.unique(data.y):
                ix = np.flatnonzero((data.s == sid) & (data.y == task))
                ix = rng.permutation(ix)
                half[ix[::2]] = 0
                half[ix[1::2]] = 1
    if np.any(half < 0) or not np.any(half == 0) or not np.any(half == 1):
        raise RuntimeError("Could not construct two non-overlapping training halves.")
    return half


def identity_edge_score(X, s, y, half):
    """
    Cross-half, task-centred identity stability for complex edge features.
    X is trial x edge. Returns one real score per edge.
    """
    contributions = []
    subjects = np.unique(s)
    for task in np.unique(y):
        means = []
        for h in (0, 1):
            cell_means = {}
            for sid in subjects:
                ix = (y == task) & (s == sid) & (half == h)
                if np.any(ix):
                    cell_means[sid] = X[ix].mean(axis=0)
            means.append(cell_means)

        common = sorted(set(means[0]).intersection(means[1]))
        if len(common) < 2:
            continue
        A = np.stack([means[0][sid] for sid in common])
        B = np.stack([means[1][sid] for sid in common])
        A = A - A.mean(axis=0, keepdims=True)
        B = B - B.mean(axis=0, keepdims=True)
        contributions.append(np.real(A * np.conj(B)))

    if not contributions:
        return np.zeros(X.shape[1], dtype=np.float64)
    return np.concatenate(contributions, axis=0).mean(axis=0)


def task_edge_score(X, s, y, half):
    """Cross-half, subject-centred task stability for complex edge features."""
    contributions = []
    tasks = np.unique(y)
    for sid in np.unique(s):
        means = []
        for h in (0, 1):
            cell_means = {}
            for task in tasks:
                ix = (s == sid) & (y == task) & (half == h)
                if np.any(ix):
                    cell_means[task] = X[ix].mean(axis=0)
            means.append(cell_means)

        common = sorted(set(means[0]).intersection(means[1]))
        if len(common) < 2:
            continue
        A = np.stack([means[0][task] for task in common])
        B = np.stack([means[1][task] for task in common])
        A = A - A.mean(axis=0, keepdims=True)
        B = B - B.mean(axis=0, keepdims=True)
        contributions.append(np.real(A * np.conj(B)))

    if not contributions:
        return np.zeros(X.shape[1], dtype=np.float64)
    return np.concatenate(contributions, axis=0).mean(axis=0)


def permute_subject_within_task_run(data, rng):
    """Permutation null preserving task and run counts, but breaking identity."""
    s_perm = data.s.copy()
    groups = {}
    for i, key in enumerate(zip(data.y, data.run)):
        groups.setdefault(tuple(key), []).append(i)
    for ix in groups.values():
        ix = np.asarray(ix, dtype=int)
        s_perm[ix] = rng.permutation(s_perm[ix])
    return s_perm


def select_spatial_edges(data, W_train, args, seed):
    """
    All upper-triangle electrode pairs are tested. Identity score is computed
    on training data only. maxT controls family-wise error across all edges.
    """
    n_channels = W_train.shape[2]
    ii, jj = np.triu_indices(n_channels, 1)
    C = W_train @ np.swapaxes(W_train.conj(), -1, -2)
    X = C.mean(axis=1)[:, ii, jj]  # trial x edge; average the 3 windows
    half = run_half_labels(data, seed)

    observed = identity_edge_score(X, data.s, data.y, half)
    task_score = task_edge_score(X, data.s, data.y, half)

    rng = np.random.default_rng(seed + 303)
    null = np.empty((args.permutations, len(ii)), dtype=np.float64)
    for p in range(args.permutations):
        s_perm = permute_subject_within_task_run(data, rng)
        null[p] = identity_edge_score(X, s_perm, data.y, half)

    null_mean = null.mean(axis=0)
    null_sd = np.maximum(
        null.std(axis=0, ddof=1) if args.permutations > 1 else np.ones(len(ii)), 1e-8
    )
    z_obs = (observed - null_mean) / null_sd
    z_null = (null - null_mean[None, :]) / null_sd[None, :]
    max_null = np.max(z_null, axis=1)
    p_fwer = (1.0 + np.sum(max_null[:, None] >= z_obs[None, :], axis=0)) / (args.permutations + 1.0)

    if args.edge_selection == "maxT":
        selected = (p_fwer <= args.edge_alpha) & (observed > 0)
    elif args.edge_selection == "top":
        positive = observed[observed > 0]
        if len(positive):
            cutoff = np.quantile(positive, args.edge_quantile)
            selected = observed >= cutoff
        else:
            selected = np.zeros_like(observed, dtype=bool)
    else:
        raise ValueError(f"Unknown edge selection: {args.edge_selection}")

    rows = []
    for k, (e, v) in enumerate(zip(ii, jj)):
        rows.append(
            {
                "band": None,
                "electrode_1_index": int(e),
                "electrode_2_index": int(v),
                "J_identity": float(observed[k]),
                "J_task": float(task_score[k]),
                "null_z": float(z_obs[k]),
                "permutation_p_maxT": float(p_fwer[k]),
                "selected": bool(selected[k]),
                "selection_method": args.edge_selection,
            }
        )

    return {
        "ii": ii,
        "jj": jj,
        "selected": selected,
        "identity_score": observed,
        "task_score": task_score,
        "p_fwer": p_fwer,
        "rows": rows,
        "C_train": C,
    }


def clip_complex_correlation(z):
    mag = np.abs(z)
    return np.where(mag > 0.999, z * (0.999 / np.maximum(mag, EPS)), z)


def factor_project_batch(W0, target_C, selected_mask, p_target, args):
    """
    Constrained factor optimisation:
        C' = V V^H, ||V[e,:]||_2 = 1.
    This structurally guarantees PSD, Hermitian, unit diagonal, rank <= K.

    The loss trades off:
      - selected edge target matching,
      - preservation of unselected edges,
      - preservation of the transformed spectral-shape target,
      - proximity to the initial phase/shape factor.
    """
    n_obs, n_channels, n_freq = W0.shape
    if not np.any(selected_mask):
        return W0.copy(), 0.0, 0.0

    weights = np.full(
        (n_channels, n_channels),
        float(args.factor_keep_weight),
        dtype=np.float64,
    )
    weights[selected_mask] = float(args.factor_selected_weight)
    np.fill_diagonal(weights, 0.0)

    output = np.empty_like(W0, dtype=np.complex64)
    init_losses, final_losses = [], []
    batch_size = args.factor_batch

    for start in range(0, n_obs, batch_size):
        end = min(start + batch_size, n_obs)
        W_ref = W0[start:end].astype(np.complex128, copy=True)
        V = W_ref.copy()
        T = target_C[start:end].astype(np.complex128, copy=False)
        P = p_target[start:end].astype(np.float64, copy=False)

        def calc_loss(v):
            C = v @ np.swapaxes(v.conj(), 1, 2)
            edge = np.sum(weights[None, :, :] * np.abs(C - T) ** 2, axis=(1, 2))
            shape = float(args.factor_shape_weight) * np.sum((np.abs(v) ** 2 - P) ** 2, axis=(1, 2))
            anchor = float(args.factor_anchor_weight) * np.sum(np.abs(v - W_ref) ** 2, axis=(1, 2))
            return edge + shape + anchor

        init_losses.append(float(np.mean(calc_loss(V))))

        m1 = np.zeros_like(V)
        m2 = np.zeros(V.shape, dtype=np.float64)
        beta1, beta2 = 0.9, 0.999

        for step in range(1, args.factor_steps + 1):
            C = V @ np.swapaxes(V.conj(), 1, 2)
            residual = (C - T) * weights[None, :, :]
            grad = 4.0 * (residual @ V)
            grad += 4.0 * float(args.factor_shape_weight) * (np.abs(V) ** 2 - P) * V
            grad += 2.0 * float(args.factor_anchor_weight) * (V - W_ref)

            # Project gradient onto the tangent space of each unit sphere row.
            radial = np.real(np.sum(np.conj(V) * grad, axis=-1, keepdims=True))
            grad -= radial * V

            m1 = beta1 * m1 + (1.0 - beta1) * grad
            m2 = beta2 * m2 + (1.0 - beta2) * (np.abs(grad) ** 2)
            m1_hat = m1 / (1.0 - beta1**step)
            m2_hat = m2 / (1.0 - beta2**step)

            V -= float(args.factor_lr) * m1_hat / (np.sqrt(m2_hat) + 1e-8)
            row_norm = np.linalg.norm(V, axis=-1, keepdims=True)
            V /= np.maximum(row_norm, EPS)

        final_losses.append(float(np.mean(calc_loss(V))))
        output[start:end] = V.astype(np.complex64)

    return output, float(np.mean(init_losses)), float(np.mean(final_losses))


def fit_spatial_component(
    train, test, band, ztr_pre, zte_pre, p_tr_target, p_te_target, args, seed
):
    """
    Fit spatial edge models on the already energy/shape/phase-protected
    source training representation. Apply to source train and held-out test.
    """
    Wtr = normalized_factor(ztr_pre)
    Wte = normalized_factor(zte_pre)

    selected_info = select_spatial_edges(train, Wtr, args, seed + 11)
    selected = selected_info["selected"]
    ii, jj = selected_info["ii"], selected_info["jj"]

    Ctr = Wtr @ np.swapaxes(Wtr.conj(), -1, -2)
    Cte = Wte @ np.swapaxes(Wte.conj(), -1, -2)
    Ttr = Ctr.copy()
    Tte = Cte.copy()

    selected_mask = np.zeros((Wtr.shape[2], Wtr.shape[2]), dtype=bool)
    selected_mask[ii[selected], jj[selected]] = True
    selected_mask[jj[selected], ii[selected]] = True

    rng_tr = np.random.default_rng(seed + 401)
    rng_te = np.random.default_rng(seed + 402)
    edge_clip_count = 0
    edge_total = 0

    for k in np.flatnonzero(selected):
        e, v = int(ii[k]), int(jj[k])
        ftr = np.stack([Ctr[..., e, v].real, Ctr[..., e, v].imag], axis=-1)
        fte = np.stack([Cte[..., e, v].real, Cte[..., e, v].imag], axis=-1)

        edge_state = fit_block(ftr, train, args.spatial_rank, args.reg)
        qtr = apply_residual_block(ftr, edge_state, args.spatial_r, rng_tr)
        qte = apply_residual_block(fte, edge_state, args.spatial_r, rng_te)

        ctr = clip_complex_correlation(qtr[..., 0] + 1j * qtr[..., 1])
        cte = clip_complex_correlation(qte[..., 0] + 1j * qte[..., 1])
        edge_clip_count += int(np.sum(np.abs(qtr[..., 0] + 1j * qtr[..., 1]) > 0.999))
        edge_clip_count += int(np.sum(np.abs(qte[..., 0] + 1j * qte[..., 1]) > 0.999))
        edge_total += int(ctr.size + cte.size)

        Ttr[..., e, v] = ctr
        Ttr[..., v, e] = np.conj(ctr)
        Tte[..., e, v] = cte
        Tte[..., v, e] = np.conj(cte)

    # Flatten trial x 3 windows, project train/test in one pass for efficiency.
    ntr, nwin, nchan, kfreq = Wtr.shape
    nte = Wte.shape[0]
    W_all = np.concatenate(
        [
            Wtr.reshape(-1, nchan, kfreq),
            Wte.reshape(-1, nchan, kfreq),
        ],
        axis=0,
    )
    T_all = np.concatenate(
        [
            Ttr.reshape(-1, nchan, nchan),
            Tte.reshape(-1, nchan, nchan),
        ],
        axis=0,
    )
    P_all = np.concatenate(
        [
            p_tr_target.reshape(-1, nchan, kfreq),
            p_te_target.reshape(-1, nchan, kfreq),
        ],
        axis=0,
    )

    W_out_all, loss_before, loss_after = factor_project_batch(
        W_all, T_all, selected_mask, P_all, args
    )
    split_at = ntr * nwin
    Wout_tr = W_out_all[:split_at].reshape(ntr, nwin, nchan, kfreq)
    Wout_te = W_out_all[split_at:].reshape(nte, nwin, nchan, kfreq)

    return (
        Wtr,
        Wte,
        Wout_tr,
        Wout_te,
        Ctr,
        Cte,
        Ttr,
        Tte,
        selected_info,
        selected_mask,
        loss_before,
        loss_after,
        edge_clip_count / max(1, edge_total),
    )


def spatial_diagnostics(W_before, W_after, target_C, selected_mask, p_target, args):
    n_obs, nwin, nchan, kfreq = W_before.shape
    A = W_after.reshape(-1, nchan, kfreq)
    B = W_before.reshape(-1, nchan, kfreq)
    T = target_C.reshape(-1, nchan, nchan)
    C0 = B @ np.swapaxes(B.conj(), 1, 2)
    C1 = A @ np.swapaxes(A.conj(), 1, 2)

    herm = float(np.max(np.abs(C1 - np.swapaxes(C1.conj(), 1, 2))))
    diag = np.real(np.diagonal(C1, axis1=1, axis2=2))
    diag_error = float(np.max(np.abs(diag - 1.0)))

    sample = C1[: min(24, len(C1))]
    min_eig = min(float(np.linalg.eigvalsh(c).min()) for c in sample)
    max_rank = max(int(np.linalg.matrix_rank(c, tol=1e-6)) for c in sample)

    p_out = np.abs(A) ** 2
    p_ref = p_target.reshape(-1, nchan, kfreq)
    kl = np.sum(
        p_ref * (np.log(np.maximum(p_ref, EPS)) - np.log(np.maximum(p_out, EPS))),
        axis=-1,
    )

    if np.any(selected_mask):
        sel = selected_mask
        selected_change = np.abs(C1[:, sel] - C0[:, sel])
        selected_target_error = np.abs(C1[:, sel] - T[:, sel])
        keep_mask = ~sel.copy()
        np.fill_diagonal(keep_mask, False)
        keep_change = np.abs(C1[:, keep_mask] - C0[:, keep_mask])
        selected_change_rms = float(np.sqrt(np.mean(selected_change**2)))
        selected_target_rms = float(np.sqrt(np.mean(selected_target_error**2)))
        keep_change_rms = float(np.sqrt(np.mean(keep_change**2))) if keep_change.size else 0.0
    else:
        selected_change_rms = 0.0
        selected_target_rms = 0.0
        keep_change_rms = 0.0

    return {
        "max_hermitian_error": herm,
        "max_unit_diagonal_error": diag_error,
        "min_eigenvalue_sampled": min_eig,
        "max_rank_sampled": max_rank,
        "theoretical_rank_limit": int(kfreq),
        "shape_KL_mean": float(np.mean(kl)),
        "shape_KL_p95": float(np.quantile(kl, 0.95)),
        "selected_edge_change_rms": selected_change_rms,
        "selected_edge_target_error_rms": selected_target_rms,
        "unselected_edge_change_rms": keep_change_rms,
    }


def make_protected_band(train, test, band, args, seed):
    ztr_pre, zte_pre, loge_tr, loge_te, p_tr, p_te, pre_info = fit_energy_shape_phase(
        train, test, band, args, seed
    )

    (
        Wtr,
        Wte,
        Wout_tr,
        Wout_te,
        Ctr,
        Cte,
        Ttr,
        Tte,
        edge_info,
        selected_mask,
        loss_before,
        loss_after,
        edge_clip_fraction,
    ) = fit_spatial_component(train, test, band, ztr_pre, zte_pre, p_tr, p_te, args, seed + 1000)

    mask = masks(train.fs)[band]
    ztr_out = train.z.copy()
    zte_out = test.z.copy()

    amp_tr = np.sqrt(0.5 * np.exp(np.clip(loge_tr, -40.0, 40.0)))
    amp_te = np.sqrt(0.5 * np.exp(np.clip(loge_te, -40.0, 40.0)))
    ztr_out[..., mask] = (amp_tr[..., None] * Wout_tr).astype(np.complex64)
    zte_out[..., mask] = (amp_te[..., None] * Wout_te).astype(np.complex64)

    # Verify energy restoration and exact isolation of the selected band.
    target_e_tr = 0.5 * np.exp(np.clip(loge_tr, -40.0, 40.0))
    target_e_te = 0.5 * np.exp(np.clip(loge_te, -40.0, 40.0))
    got_e_tr = np.sum(np.abs(ztr_out[..., mask]) ** 2, axis=-1)
    got_e_te = np.sum(np.abs(zte_out[..., mask]) ** 2, axis=-1)
    energy_rel_error = max(
        float(np.max(np.abs(got_e_tr - target_e_tr) / np.maximum(target_e_tr, EPS))),
        float(np.max(np.abs(got_e_te - target_e_te) / np.maximum(target_e_te, EPS))),
    )

    outside = ~mask
    outside_error = max(
        float(np.max(np.abs(ztr_out[..., outside] - train.z[..., outside]))),
        float(np.max(np.abs(zte_out[..., outside] - test.z[..., outside]))),
    )

    spatial_diag = spatial_diagnostics(
        np.concatenate([Wtr, Wte], axis=0),
        np.concatenate([Wout_tr, Wout_te], axis=0),
        np.concatenate([Ttr, Tte], axis=0),
        selected_mask,
        np.concatenate([p_tr, p_te], axis=0),
        args,
    )

    info = {
        **pre_info,
        "selected_edge_count": int(np.sum(edge_info["selected"])),
        "total_edge_count": int(len(edge_info["selected"])),
        "factor_loss_initial": loss_before,
        "factor_loss_final": loss_after,
        "edge_target_clip_fraction": float(edge_clip_fraction),
        "max_band_energy_relative_error": energy_rel_error,
        "max_non_target_fft_bin_change": outside_error,
        **spatial_diag,
    }

    return ztr_out, zte_out, edge_info, info


def reconstruct_waveform(z, fs):
    x = fft.irfft(z, n=fs, axis=-1, norm="ortho")
    return x.transpose(0, 2, 1, 3).reshape(len(z), z.shape[2], 3 * fs).astype(np.float32)


def rest_mask(fs):
    return ~np.logical_or.reduce([masks(fs)[b] for b in ORDER])


# ────────────────────────────────────────────────────────────────────
# 02  校准后的幅谱收缩、相位扰动与 δ 压缩
# ────────────────────────────────────────────────────────────────────


def factors(z):
    power = np.abs(z.astype(np.complex128)) ** 2
    energy = power.sum(axis=-1)
    logenergy = np.log(np.maximum(2 * energy, EPS))
    composition = np.log(np.maximum(power / np.maximum(energy[..., None], EPS), EPS))
    clr = composition - composition.mean(axis=-1, keepdims=True)
    phase = z / np.maximum(np.abs(z), EPS)
    phase = np.where(np.abs(z) > EPS, phase, 1.0)
    return logenergy, clr, phase


def source_gaussian(samples):
    mean = samples.mean(axis=(0, 1), dtype=np.float64)
    x = (samples - mean).reshape(-1, mean.size)
    cov = x.T @ x / len(x)
    # Light diagonal regularization retains the empirical scale and covariance.
    cov *= 0.95
    cov.flat[:: len(cov) + 1] += 0.05 * np.var(x, axis=0) + 1.0e-10
    return mean, np.linalg.cholesky(cov)


def public_draw(state, shape, rng):
    _, chol = state
    return (rng.standard_normal((*shape[:2], len(chol))) @ chol.T).reshape(shape)


def calibrated_parameters(z):
    l, c, _ = factors(z)
    return source_gaussian(l), source_gaussian(c)


def perturb(base, source, state, config, seed):
    """Modify amplitudes of V3.2 coefficients and bound each 1-second edit."""
    logenergy, clr, phase = factors(base)
    eta_energy, eta_shape = state
    rng = np.random.default_rng(seed)
    a, b, power, cap = config
    # a=b=1 uses independent additive noise in the two log coordinates.
    # a,b<1 additionally reduce trial-specific log-coordinate deviations.
    new_energy = (
        eta_energy[0]
        + a * (logenergy - eta_energy[0])
        + power * public_draw(eta_energy, logenergy.shape, rng)
    )
    new_shape = (
        eta_shape[0] + b * (clr - eta_shape[0]) + power * public_draw(eta_shape, clr.shape, rng)
    )
    shape_max = new_shape.max(axis=-1, keepdims=True)
    p = np.exp(np.clip(new_shape - shape_max, -60, 0))
    p /= p.sum(axis=-1, keepdims=True)
    proposed = np.sqrt(0.5 * np.exp(np.clip(new_energy, -24, 30)))[..., None] * np.sqrt(p)
    old = np.abs(base).astype("f8")
    edit = proposed - old
    # The reference scale is public source RMS and thus cannot encode the current trial.
    budget = cap * source
    size = np.linalg.norm(edit, axis=(-1, -2), keepdims=True)
    fraction = np.minimum(1.0, budget / np.maximum(size, EPS))
    amplitude = old + fraction * edit
    z = (amplitude * phase).astype("complex64")
    size_done = np.linalg.norm(z - base, axis=(-1, -2))
    assert size_done.max() <= budget + max(2.0e-6 * budget, 2.0e-5)
    return z, dict(
        edit_rms_fraction_of_source=float(np.sqrt(np.mean(size_done**2)) / source),
        capped_fraction=float(np.mean(fraction < 1)),
        max_extra_edit_uv=float(size_done.max()),
        budget_uv=float(budget),
    )


def scale_from_raw(z):
    return float(np.sqrt(np.mean(np.sum(np.abs(z) ** 2, axis=(-1, -2)))))


def add_phase_noise(z, blocks, fs, seed, scale, sums):
    out = z.copy()
    rng = np.random.default_rng(seed)
    bounds = {}
    for band, mode in blocks:
        mask = masks(fs)[band]
        original = z[..., mask]
        columns = 1 if mode == "common" else original.shape[-2]
        # A common shift changes absolute phase and cancels in electrode phase
        # differences and in row-normalized spatial Gram. Relative jitter does not.
        bits = rng.integers(
            -1, 2, size=(*original.shape[:2], columns, original.shape[-1]), dtype=np.int8
        )
        phi = (2 * np.pi / 3) * bits
        added = original * (np.exp(1j * phi) - 1.0)
        protected = (original + added).astype(np.complex64)
        out[..., mask] = protected
        err = np.max(np.abs(np.abs(protected) - np.abs(original))) / max(
            1.0, float(np.abs(original).max())
        )
        relative = np.linalg.norm(protected - original, axis=(-1, -2)) / np.maximum(
            np.linalg.norm(original, axis=(-1, -2)), 1.0e-12
        )
        assert err < 4.0e-7 and relative.max() < np.sqrt(3) + 3.0e-6
        bounds[band] = {
            "mode": mode,
            "max_magnitude_relative_error": float(err),
            "max_increment_norm_over_same_band": float(relative.max()),
            "increment_rms_over_raw_source_band": float(
                np.sqrt(np.mean(np.sum(np.abs(protected - original) ** 2, axis=(-1, -2))))
                / scale[band]
            ),
        }
        sums[0] += np.sum(np.abs(protected - original) ** 2, dtype=np.float64)
        sums[1] += np.sum(np.abs(original) ** 2, dtype=np.float64)
    return out, bounds


def edit_rest(raw, calibration, mask, seed):
    """Retain a small fraction of residual coefficients plus bounded public noise."""
    z = raw[..., mask]
    reference = calibration[..., mask]
    rng = np.random.default_rng(seed)
    directions = rng.standard_normal(z.shape, dtype=np.float32)
    innovation = directions * reference.real.std(axis=(0, 1), keepdims=True)
    directions = rng.standard_normal(z.shape, dtype=np.float32)
    innovation = innovation + 1j * directions * reference.imag.std(axis=(0, 1), keepdims=True)
    delta = (0.04 - 1.0) * z + np.sqrt(1 - 0.04**2) * innovation
    full_norm = np.linalg.norm(delta, axis=(-1, -2), keepdims=True)
    source_rms = scale_from_raw(reference)
    limit = 4 * source_rms
    fraction = np.minimum(1.0, limit / np.maximum(full_norm, 1.0e-12))
    addition = delta * fraction
    assert np.max(np.linalg.norm(addition, axis=(-1, -2))) < limit + max(1.0e-6, 1.0e-6 * limit)
    return z + addition, {
        "added_rms_over_source_rest": float(
            np.sqrt(np.mean(np.sum(np.abs(addition) ** 2, axis=(-1, -2)))) / source_rms
        ),
        "fraction_clipped": float(np.mean(fraction < 1)),
    }


def geometry(fs):
    eye = np.eye(6)
    spectra = np.zeros((6, fs // 2 + 1), complex)
    spectra[:, 1:4] = (eye[:, :3] + 1j * eye[:, 3:]) / np.sqrt(2)
    H = fft.irfft(spectra, n=fs, axis=-1, norm="ortho").reshape(6, 5, fs // 5).mean(axis=-1)
    B, s, _ = np.linalg.svd(H, full_matrices=True)
    assert np.linalg.matrix_rank(H) == 4
    return B[:, :4]


def views(z, B):
    re, im = z[..., 1:4].real, z[..., 1:4].imag
    whole = np.sqrt(2) * np.concatenate((re, im), axis=-1).astype("f8")
    part = (whole @ B).reshape(*z.shape[:2], -1)
    return whole, part


def cross_mean(shifts):
    m, n, d = shifts.shape
    stack = shifts.sum(axis=0)
    single = shifts.reshape(-1, d)
    value = (stack.T @ stack - single.T @ single) / (m * (m - 1) * n)
    return (value + value.T) * 0.5


def cross_cov(shifts):
    m, n, d, _ = shifts.shape
    stack = shifts.sum(axis=0)
    total = stack.transpose(0, 2, 1).reshape(-1, d).T @ stack.reshape(-1, d)
    single = shifts.reshape(-1, d)
    same = single.T @ single
    value = (total - same) / (m * (m - 1) * n)
    return (value + value.T) * 0.5


def stage_stats(x, p):
    runs, people, labels = [np.unique(a) for a in (p.run, p.s, p.y)]
    d = x.shape[-1]
    mus = np.empty((len(runs), len(people), len(labels), d))
    sig = np.empty((*mus.shape[:3], d, d))
    for a, c in enumerate(runs):
        for b, s in enumerate(people):
            for h, y in enumerate(labels):
                v = x[(p.run == c) & (p.s == s) & (p.y == y)]
                mus[a, b, h] = v.mean(axis=0)
                e = v - mus[a, b, h]
                sig[a, b, h] = e.T @ e / (len(e) - 1)
    dif = mus - mus.mean(axis=1, keepdims=True)
    dev = sig - sig.mean(axis=1, keepdims=True)
    mean = mus.mean(axis=(0, 1))
    return (
        dif.reshape(len(runs), -1, d),
        dev.reshape(len(runs), -1, d, d),
        mean.mean(axis=0),
        mean - mean.mean(axis=0),
    )


def psd(A):
    eig, V = np.linalg.eigh(A)
    l = np.maximum(eig, 0)
    return (V * l) @ V.T, float(l.sum())


def transform(Z, B, model, gamma, fs):
    all6, f = views(Z, B)
    out = Z.copy()
    changes = np.zeros_like(all6)
    task_err = 0.0
    strip = []
    rms = np.linalg.norm(all6, axis=(2, 3))
    for j, (center, U, G, cap) in enumerate(model):
        p = (f[:, j] - center) @ U
        lengths = np.linalg.norm(p, axis=1)
        max_step = np.minimum(cap, gamma * rms[:, j])
        rho = np.minimum(1.0, max_step / np.maximum(lengths, EPS))
        W = -(rho[:, None] * p) @ U.T
        task_err = max(task_err, float(np.max(np.abs(W @ G.T), initial=0.0)))
        changes[:, j] = W.reshape(len(Z), Z.shape[2], B.shape[1]) @ B.T
        strip.append(
            dict(
                full_pct=float(np.mean(rho >= 1 - 1e-12)),
                removed_score_fraction=float(
                    np.sum((rho[:, None] * p) ** 2) / max(np.sum(p * p), EPS)
                ),
            )
        )
    a, b = np.split(changes, 2, axis=-1)
    out[..., 1:4] += ((a + 1j * b) / np.sqrt(2)).astype(Z.dtype)
    mask = np.ones(Z.shape[-1], bool)
    mask[1:4] = False
    np.testing.assert_array_equal(out[..., mask], Z[..., mask])
    actual = (out[..., 1:4] - Z[..., 1:4]).astype("complex128")
    r = np.sqrt(2) * np.linalg.norm(actual, axis=(2, 3)) / np.maximum(rms, EPS)
    assert r.max() <= gamma + 1e-6
    err64 = 0.0
    for k in range(0, len(Z), 64):
        x = fft.irfft(out[k : k + 64], n=fs, norm="ortho", axis=-1)
        back = fft.rfft(x, norm="ortho", axis=-1)
        err64 = max(
            err64, float(np.linalg.norm(back - out[k : k + 64]) / np.linalg.norm(out[k : k + 64]))
        )
    return out, dict(
        max_delta_change=float(r.max()),
        median_delta_change=float(np.median(r)),
        total_wave_rms=float(
            np.linalg.norm(actual)
            * np.sqrt(2)
            / np.sqrt(
                2 * np.linalg.norm(Z) ** 2
                - np.linalg.norm(Z[..., 0]) ** 2
                - np.linalg.norm(Z[..., -1]) ** 2
            )
        ),
        linear_task_error=task_err,
        roundtrip_error=err64,
        by_window=strip,
    )


def delta_fit(z, p, L):
    _, f = views(z, L)
    U = []
    for j in range(f.shape[1]):
        A, D, c, _ = stage_stats(f[:, j], p)
        M, x = psd(cross_mean(A))
        N, y = psd(cross_cov(D))
        J = M / max(x, 1e-12) + N / max(y, 1e-12)
        val, V = np.linalg.eigh(J)
        k = min(16, int((val > 1e-12).sum()))
        W = V[:, ::-1][:, :k]
        cap = float(np.quantile(np.linalg.norm((f[:, j] - c) @ W, axis=-1), 0.90))
        U.append((c, W, np.empty((0, len(c))), cap))
    return U


def _initial_bands(train, test):
    """对每个频带只拟合一次，两次随机重放共用这些初始系数。"""
    args = _Settings()
    result = {}
    for i, band in enumerate(ORDER):
        mask = masks(train.fs)[band]
        left, right, _, _ = make_protected_band(
            train, test, band, args, args.seed + 100000 * (i + 1)
        )
        result[band] = (left[..., mask], right[..., mask])
        del left, right
    return result


def _carrier(train, test, initial, phase_policy, seed):
    """按原顺序依次做幅谱保护、相位处理、剩余频率扰动及 δ 压缩。"""
    parts = train, test
    spectra = tuple(np.zeros_like(p.z) for p in parts)
    scale = {}
    for k, band in enumerate(ORDER):
        mask = masks(FS)[band]
        left, right = initial[band]
        scale[band] = scale_from_raw(train.z[..., mask])
        state = calibrated_parameters(left)
        for z, old, off in zip(spectra, (left, right), (38021, 64579)):
            z[..., mask] = perturb(old, scale[band], state, RETAIN, seed + off + 101 * k)[0]
    rest = rest_mask(FS)
    for p, z, offset, other in zip(parts, spectra, (8421, 12721), (77119, 77701)):
        z[:] = add_phase_noise(z, phase_policy, FS, seed + offset, scale, [0.0, 0.0])[0]
        z[..., rest] = edit_rest(p.z, train.z, rest, seed + other)[0]
    L = geometry(FS)
    delta = delta_fit(spectra[0], train, L)
    waves = []
    for z in spectra:
        v, _ = transform(z, L, delta, DELTA_COMPRESSION, FS)
        v[..., 0] = 0.0
        waves.append(np.ascontiguousarray(reconstruct_waveform(v, FS)))
    return tuple(waves)


# ────────────────────────────────────────────────────────────────────
# 03  归一化空间协方差、对数映射与任务方向
# ────────────────────────────────────────────────────────────────────


def spec(w):
    return fft.rfft(w.reshape(-1, 22, 3, 250).transpose(0, 2, 1, 3).astype(float), norm="ortho")


def back(v):
    return fft.irfft(v, n=250, norm="ortho").transpose(0, 2, 1, 3).reshape(-1, 22, 750)


def norms(x):
    return np.linalg.norm(x.reshape(len(x), -1), axis=1)


def bandbeta(z):
    p = (abs(z) ** 2).sum((1, 3))
    x = np.log(p.clip(1.0e-14))
    return x - x.mean(1, keepdims=True), p


def rawmat(w):
    z = spec(w)
    out = []
    Q = linalg.helmert(22)
    for l, h in [(8, 13), (13, 30), (8, 30), (4, 40)]:
        x = z[..., l:h].transpose(0, 2, 1, 3).reshape(len(z), 22, -1)
        v = Q @ x
        C = (v @ v.conj().swapaxes(1, 2)).real
        C = 0.94 * C / C.trace(axis1=1, axis2=2)[:, None, None] + 0.06 * np.eye(21) / 21
        out.append(C)
    return np.stack(out, axis=1), bandbeta(z[..., 13:30])[0]


def fun(a, k):
    d, v = np.linalg.eigh(a)
    assert d.min() > 1.0e-13
    f = d**k if k else np.log(d)
    return (v * f[..., None, :]) @ v.swapaxes(-1, -2)


def logvec(c, H):
    R = fun(H @ c @ H, 0)
    i, j = np.triu_indices(21, k=1)
    return np.concatenate([R.diagonal(axis1=2, axis2=3), R[:, :, i, j] * np.sqrt(2)], axis=2)


def maps(x, y, M):
    # All quantities are fit using only calibration trials. Run exclusion is applied before this function.
    out = []
    for b in range(x.shape[1]):
        X = x[:, b]
        means = np.stack([X[y == c].mean(0) for c in range(4)])
        D = means - means.mean(0)
        v = X - means[y]
        lam = 0.5 * np.square(v).sum() / len(v)
        rhs = D.T @ M
        C = v.T @ v
        C.flat[:: len(C) + 1] += lam
        L = linalg.solve(C, rhs, assume_a="pos")
        assert norms((C @ L - rhs).T).max() < 1.0e-7
        L /= np.sqrt((norms(X @ L) ** 2).mean()).clip(1.0e-10)
        out.append(L)
    return np.stack(out)


def apply(x, L):
    # One matrix times a continuous observation in each band, no class head.
    return np.einsum("nbi,bij->nj", x, L, optimize=True) / len(L)


def fitG(X, U, a):
    d = X.shape[1]
    m = np.stack([[X[(a.s == i) & (a.y == k)].mean(0) for k in range(4)] for i in range(9)])
    D = (m - m.mean(1, keepdims=True)).mean(0)
    V = np.cov(U.T, bias=True)
    C = 0.8 * V + 0.2 * V.trace() / d * np.eye(d)
    H = np.linalg.solve(C, D.T).T
    H -= H.mean(1, keepdims=True)
    B = h4 @ H
    e, Q = np.linalg.eigh(B @ B.T)
    assert e[0] > 1.0e-10
    G = h4.T @ ((Q * e ** (-0.5)) @ Q.T) @ B
    assert np.max(abs(G @ G.T - (np.eye(4) - 0.25))) < 1.0e-8
    return G


def unitrows(z):
    return z / norms(z)[:, None].clip(1.0e-12)


def centroids(z, ids, y):
    return np.array([[z[(ids == i) & (y == k)].mean(0) for k in range(4)] for i in range(9)])


def align(x):
    D = x - x.mean(1, keepdims=True)
    B = D.mean(0)
    lam = (B**2).sum() / 3
    G = D.transpose(0, 2, 1)
    R = np.eye(3) + np.linalg.solve(G @ D + lam * np.eye(3), G @ (B - D))
    E = np.linalg.pinv(D) @ B
    # Orthogonal alignment with Tikhonov anchor.
    P = G @ B + 0.30 * lam * np.eye(3)
    u, d, v = np.linalg.svd(P)
    O = u @ v

    def e(A):
        return float(((D @ A - B) ** 2).sum() / 36)

    metrics = dict(
        energy=float(np.mean((B**2).sum(1))),
        orig=e(np.eye(3)),
        exact=e(E),
        ridge=e(R),
        ortho=e(O),
        rank=np.linalg.matrix_rank(D).tolist(),
        gain=norms(E).tolist(),
        singular=np.linalg.svd(D, compute_uv=False).tolist(),
    )
    return R, O, E, metrics


def radius(z):
    return np.sqrt((np.abs(z) ** 2).sum((1, 3)))


def ctrl(z, u, n, limit, cap=2.0):
    # exact log-power displacement subject to a single trial budget
    d = u / norms(u)[:, None].clip(1.0e-12)
    A = radius(z)
    lo = np.zeros(len(d))
    hi = np.full(len(d), float(cap))
    for _ in range(25):
        t = (lo + hi) * 0.5
        ok = np.sqrt(2) * norms(A * np.expm1(0.5 * t[:, None] * d)) <= limit * n
        lo[ok] = t[ok]
        hi[~ok] = t[~ok]
    gain = np.exp(0.5 * lo[:, None] * d)
    v = z * gain[:, None, :, None]
    assert abs(2 * np.log(radius(v) / A) - d * lo[:, None]).max() < 1.0e-8
    return v


def soft(w):
    score = w @ h4
    p = np.exp((score - score.max(1, keepdims=True)) / 0.075)
    p /= p.sum(1, keepdims=True)
    return unitrows(p @ h4.T)


def fit(C, a, g, nested):
    x = np.zeros((len(a.s), 4, 231))
    models = []
    for i in range(9):
        gi = g[a.s[g] == i]
        H = fun(C[gi].mean(0), -0.5)
        v = logvec(C[gi], H)
        mu = v.mean(0)
        x[gi] = v - mu
        models.append(Bag(H=H, mu=mu, gi=gi))
    L0 = maps(x[g], a.y[g], h4.T)
    _, O, _, _ = align(centroids(unitrows(nested), a.s[g], a.y[g]))
    for i, md in enumerate(models):
        gi = md.gi
        md.L = maps(x[gi], a.y[gi], h4.T)
        md.L0 = L0
        z = apply(x[gi], md.L + 0.4 * L0)
        M = z.T @ z / len(z)
        md.tr = fun(0.75 * M + 0.25 * M.trace() / 3 * np.eye(3), -0.5)
        md.O = O[i]
        del md.gi
    return models


def linear(C, md):
    x = logvec(C, md.H) - md.mu
    return (apply(x, md.L) + 0.4 * apply(x, md.L0)) @ md.tr


def gain(base, d):
    F = spec(base)
    F[..., 13:30] = ctrl(F[..., 13:30], d, norms(base.astype(float)), BETA_BUDGET, 2.0)
    return np.ascontiguousarray(back(F), dtype="f4")


# ────────────────────────────────────────────────────────────────────
# 04  任务保护投影、单试次偏移校正与动作均值对齐
# ────────────────────────────────────────────────────────────────────

D = 21
P = 231
I = np.eye(D)
U = linalg.helmert(22)
i, j = np.triu_indices(D, 1)


def symvec(a):
    return np.concatenate([a.diagonal(axis1=-2, axis2=-1), a[..., i, j] * np.sqrt(2)], axis=-1)


def basis():
    # orthonormal basis of symmetric trace-free 21 x 21 matrices
    a = np.zeros((P - 1, D, D))
    a[: D - 1, np.arange(D), np.arange(D)] = linalg.helmert(D)
    a[np.arange(D - 1, P - 1), i, j] = a[np.arange(D - 1, P - 1), j, i] = 1 / np.sqrt(2)
    assert np.max(abs(symvec(a) @ symvec(a).T - np.eye(P - 1))) < 1.0e-11
    return a


B = basis()


def side(w):
    z = spec(w)
    v = []
    for l, h in [(1, 8), (30, 46)]:
        x = U @ z[..., l:h].transpose(0, 2, 1, 3).reshape(len(w), 22, -1)
        C = (x @ x.conj().swapaxes(1, 2)).real
        v.append(0.94 * C / C.trace(axis1=1, axis2=2)[:, None, None] + 0.06 * I / D)
    return np.stack(v, axis=1)


def build_jacobian(C, H):
    # differentiate the normalized, regularized covariance around the calibration mean
    J = []
    for A, h in zip(C, H):
        T = (A - 0.06 * I / D) / 0.94
        V = B @ T + T @ B
        V = V - T * V.trace(axis1=1, axis2=2)[:, None, None]
        J.append(symvec(0.94 * h @ V @ h).T)
    return np.vstack(J)


def verify(C, H, J):
    rng = np.random.default_rng(12050)
    t = rng.normal(size=len(B))
    t /= np.linalg.norm(t)
    b = np.einsum("i,ijk->jk", t, B)

    def perturb(e):
        A = I + e * b
        T = A @ ((C - 0.06 * I / D) / 0.94) @ A.T
        t = T / T.trace(axis1=-1, axis2=-2)[..., None, None]
        return symvec(fun(H @ (0.94 * t + 0.06 * I / D) @ H, 0)).reshape(-1)

    u = 1e-5
    d = (perturb(u) - perturb(-u)) / (2 * u)
    return np.linalg.norm(d - J @ t) / np.linalg.norm(d)


def setup(C, c, y, m, check=False):
    H = np.concatenate([m.H, fun(c.mean(0), -0.5)])
    raw = logvec(c, H[4:])
    mu = np.concatenate([m.mu, raw.mean(0)])
    cc = np.concatenate([C, c], axis=1)
    X = (logvec(cc, H) - mu).reshape(len(C), -1)
    # L maps the first four views to the original 3-vector.
    L = np.zeros((6 * P, 3))
    L[: 4 * P] = (m.L + 0.4 * m.L0).reshape(-1, 3) @ m.tr / 4
    assert np.max(abs(X @ L - linear(C, m))) < 1e-10
    means = np.stack([X[y == k].mean(0) for k in range(4)])
    delta = means.T @ h4.T
    jac = build_jacobian(cc.mean(0), H)
    if check:
        err = verify(cc.mean(0), H, jac)
        assert err < 1e-7
    else:
        err = None
    model = Bag(H=H, mu=mu, O=m.O, linear=L, correction={}, qa={"jacerr": err})
    # N 的保护矩阵在动作均值差的正交补上截取偏移方向。
    Q = np.linalg.qr(delta, mode="reduced")[0]
    assert np.linalg.matrix_rank(delta) == 3
    T = jac - Q @ (Q.T @ jac)
    G = T.T @ T
    lam = G.trace() / len(G) / 3.0
    S = np.zeros_like(L)
    S[:] = T @ linalg.solve(G + lam * np.eye(len(B)), jac.T @ L, assume_a="pos")
    errnull = np.linalg.norm(delta.T @ S) / np.linalg.norm(delta.T @ L)
    assert errnull < 1e-10
    rem = np.linalg.norm(jac.T @ (L - S)) / np.linalg.norm(jac.T @ L)
    model.qa["N"] = dict(null=float(errnull), remaining=float(rem), ridge=float(lam))
    model.correction["N"] = S
    return model


def inputs(C, c, md):
    return (logvec(np.concatenate([C, c], axis=1), md.H) - md.mu).reshape(len(C), -1)


def calc(X, md, k):
    return X @ md.linear - X @ md.correction[k]


def centered(y, ids, runs):
    labels = 4 * (7 * ids + runs) + y
    _, ix, cnt = np.unique(labels, return_counts=True, return_inverse=True)
    R = np.eye(len(cnt))[ix]

    def f(x):
        return x - (R.T @ x / cnt[:, None])[ix]

    return f


def calibration(C, c, a, g, who, m, check=False):
    gi = g[a.s[g] == who]
    md = setup(C[gi], c[gi], a.y[gi], m, False)
    # Calibration trials only. Feature chart uses the current user's frozen H and mu.
    X = inputs(C[g], c[g], md)
    ids = a.s[g]
    y = a.y[g]
    runs = a.run[g]
    assert np.isfinite(X).all()
    own = ids == who
    means = np.stack([X[own & (y == k)].mean(0) for k in range(4)])
    U = np.linalg.qr(means.T @ h4.T, mode="reduced")[0]
    L = md.linear
    F = build_jacobian(np.concatenate([C[gi], c[gi]], axis=1).mean(0), md.H)
    PF = F - U @ (U.T @ F)
    gram = PF.T @ PF
    lam = gram.trace() / (3 * len(gram))
    R = linalg.cholesky(gram + lam * np.eye(len(gram)), lower=True)
    G = linalg.solve_triangular(R, PF.T, lower=True).T
    Z0 = linalg.solve_triangular(R, F.T @ L, lower=True)
    assert np.max(abs(G @ Z0 - md.correction["N"])) < 1e-10
    remove = centered(y, ids, runs)
    H = remove(X @ G)
    W = H.T @ H / len(H)
    gamma = 0.25 / (np.trace(W) / len(W))
    Z = linalg.solve(np.eye(len(W)) + gamma * W, Z0, assume_a="pos")
    K = G @ Z
    assert np.max(abs(means @ K)) < 1.0e-8
    assert np.sum((H @ Z) ** 2) <= np.sum((H @ Z0) ** 2) + 1.0e-8
    md.correction = {"N": md.correction["N"], "V": K}
    md.centroid = means @ md.linear @ md.O
    return md


# ────────────────────────────────────────────────────────────────────
# 05  训练侧嵌套留组、独立试次推断与 β 增益
# ────────────────────────────────────────────────────────────────────


def _offline_whiten(a):
    """仅供训练侧嵌套留组时使用的白化，保持原有运算次序。"""
    k = np.arange(len(a))[:, None]
    S = np.cumsum(a, axis=0) - a
    P = a[:, :, None] * a[:, None, :]
    P = np.cumsum(P, axis=0) - P
    mu = S / (k + 6.0)
    scatter = P - (k + 6.0)[:, :, None] * mu[:, :, None] * mu[:, None, :]
    R = (scatter + 18.0 * 0.60 * np.eye(3)) / (k + 18.0)[:, :, None]
    return (fun(R, -0.5) @ (a - mu)[:, :, None])[:, :, 0]


def _nested_scores(C, a):
    """训练波形按六组留出。外层 h 做训练侧仿真，内层 k 用于拟合对齐参数。"""
    n = len(C)
    idx = np.arange(n)
    coords = np.zeros((7, n, 3))
    count = np.zeros((7, n), int)
    for h in range(7):
        for k in range(h + 1, 7):
            g = idx[(a.run != h) & (a.run != k)]
            groups = [(h, idx[a.run == k])]
            if h:
                groups.append((k, idx[a.run == h]))
            test = np.concatenate([f for _, f in groups])
            assert len(np.intersect1d(g, test)) == 0
            XT = np.zeros((n, 4, 231))
            tmp = []
            for person in range(9):
                gi = g[a.s[g] == person]
                ti = test[a.s[test] == person]
                H = fun(C[gi].mean(0), -0.5)
                feat = logvec(C[gi], H)
                mu = feat.mean(0)
                XT[gi] = feat - mu
                XT[ti] = logvec(C[ti], H) - mu
                tmp.append(gi)
            L0 = maps(XT[g], a.y[g], h4.T)
            for person, gi in enumerate(tmp):
                L = maps(XT[gi], a.y[gi], h4.T)
                Q = apply(XT[gi], L + 0.4 * L0)
                cov = Q.T @ Q / len(Q)
                tr = fun(0.75 * cov + 0.25 * cov.trace() / 3 * np.eye(3), -0.5)
                for h0, inds in groups:
                    ti = inds[a.s[inds] == person]
                    hist = gi[a.run[gi] < a.run[ti[0]]]
                    W = (
                        np.concatenate(
                            (
                                apply(XT[hist], L + 0.4 * L0),
                                apply(XT[ti], L) + 0.4 * apply(XT[ti], L0),
                            )
                        )
                        @ tr
                    )
                    coords[h0, ti] = _offline_whiten(W)[len(hist) :]
                    count[h0, ti] += 1
    for h in range(7):
        assert np.all(count[h] == (a.run != h))
    return coords


def _direction(features, model, center, transfer, variant):
    if variant == "N":
        return soft(unitrows(calc(features, model, "N")) @ model.O)
    if variant != "C":
        raise ValueError("方案必须为 C 或 N")
    z = calc(features, model, "V")
    return soft(unitrows((z @ model.O - center) @ transfer))


def _task_guides(x, a, test, users, variants):
    C, powers = rawmat(x)
    T = rawmat(test)[0]
    C2 = side(x)
    A = np.concatenate([C, T])
    aux = np.concatenate([C2, side(test)])
    sid = np.r_[a.s, users]
    train_ix = np.arange(len(x))
    test_ix = np.arange(len(x), len(A))
    cs = _nested_scores(C, a)
    guides = {k: np.zeros((len(A), 3)) for k in variants}
    checks = []
    for h in range(7):
        g = train_ix[a.run != h]
        dest = train_ix[a.run == h] if h else test_ix
        initial = fit(C, a, g, cs[h, g])
        models = [calibration(C, C2, a, g, i, m) for i, m in enumerate(initial)]
        means = np.stack([m.centroid for m in models])
        contrast = h4 @ means
        if np.linalg.matrix_rank(contrast).min() != 3:
            raise ValueError("四动作质心不满秩，无法按原公式进行对齐")
        transfer = np.linalg.solve(contrast, np.broadcast_to(contrast.mean(0), contrast.shape))
        center = means.mean(1)
        aligned = (means - center[:, None, :]) @ transfer
        err = float(abs(aligned - aligned.mean(0)).max())
        assert err < 1.0e-8
        checks.append(dict(h=h, maxerr=err, maxcond=float(np.linalg.cond(contrast).max())))
        for i, m in enumerate(models):
            ix = dest[sid[dest] == i]
            if not len(ix):
                continue
            feats = inputs(A[ix], aux[ix], m)
            for k in variants:
                guides[k][ix] = _direction(feats, m, center[i], transfer[i], k)
        if not h:
            frozen = Bag(models=models, center=center, transfer=transfer)
    for z in guides.values():
        assert np.max(abs(norms(z) - 1)) < 1e-9
    return powers, guides, frozen, checks


def _release(a, powers, guides, carriers, frozen):
    U = bandbeta(spec(carriers[0])[..., 13:30])[0]
    V = []
    for h in range(7):
        g = np.flatnonzero(a.run != h)
        V.append(h4 @ fitG(powers[g], U[g], Bag(s=a.s[g], y=a.y[g])))
    released = []
    for split, w in enumerate(carriers):
        signals = {}
        for k, q in guides.items():
            delta = np.empty((len(w), 22))
            for h in [0] if split else range(1, 7):
                ix = np.arange(len(w)) if split else np.flatnonzero(a.run == h)
                delta[ix] = q[split * len(a.s) + ix] @ V[h]
            signals[k] = gain(w, delta)
            ratio = norms(signals[k].astype(float) - w) / norms(w.astype(float))
            assert np.isfinite(signals[k]).all() and ratio.max() <= 0.10000001
        released.append(signals)
    state = Bag(**vars(frozen), V=V[0])
    return released[0], released[1], state


# ────────────────────────────────────────────────────────────────────
# 06  对外接口
# ────────────────────────────────────────────────────────────────────


def protect_trial(raw, carrier, profile, calibration, variant="C"):
    """对给定的已保护底波执行单条调节，返回 (22,750)。
    raw 和 carrier 必须来自同一条记录。profile 是已经校准的人员编号 0 到 8。
    calibration 取自 protect_split 返回的同一种子的对象。该函数只完成末段任务调节。
    """
    raw, carrier = np.asarray(raw), np.asarray(carrier)
    if not 0 <= profile < 9 or raw.shape != (22, 750) or carrier.shape != raw.shape:
        raise ValueError("档案编号或三秒波形尺寸不正确")
    m = calibration.models[profile]
    feat = inputs(rawmat(raw[None])[0], side(raw[None]), m)
    q = _direction(feat, m, calibration.center[profile], calibration.transfer[profile], variant)
    return gain(carrier[None], q @ calibration.V)[0]


def initial_coefficients(train_z, test_z, train_users, train_tasks, blocks):
    """生成初始五带系数。该入口支持按 BCI 历史环境分开执行数值分解。
    后续使用 protect_split 时，用 initial 传入这一组系数。不得交叉复用不同划分。
    """
    blank = np.full(len(test_z), -1, int)
    train = Data(
        train_z,
        train_users,
        train_tasks,
        blocks,
        np.zeros(len(train_z), int),
        np.arange(len(train_z)),
        FS,
        list(CHANNELS),
    )
    test = Data(
        test_z,
        blank,
        blank,
        blank,
        np.ones(len(blank), int),
        np.arange(len(blank)),
        FS,
        list(CHANNELS),
    )
    with threadpool_limits(limits=2):
        return _initial_bands(train, test)


def reconstruct_carriers(
    train_z,
    test_z,
    train_users,
    train_tasks,
    blocks,
    initial,
    phase_policy=DEFAULT_PHASE,
    seeds=SEEDS,
):
    """第 51 轮的独立底波阶段。输入为已生成的五带系数和原频谱，不使用测试标签。"""
    missing = np.full(len(test_z), -1, int)
    tr = Data(
        train_z,
        train_users,
        train_tasks,
        blocks,
        np.zeros(len(train_z)),
        np.arange(len(train_z)),
        FS,
        list(CHANNELS),
    )
    te = Data(
        test_z,
        missing,
        missing,
        missing,
        np.ones(len(test_z)),
        np.arange(len(test_z)),
        FS,
        list(CHANNELS),
    )
    for seed in seeds:
        with threadpool_limits(limits=2):
            pair = _carrier(tr, te, initial, phase_policy, seed)
        yield seed, pair


def protect_split(
    train_wave,
    train_users,
    train_tasks,
    folds,
    test_wave,
    profiles,
    *,
    blocks=None,
    seeds=SEEDS,
    variants=("C", "N"),
    phase_policy=DEFAULT_PHASE,
    spectra=None,
    initial=None,
    frozen_carriers=None,
    carrier_threads=1,
) -> Iterator[ProtectedSplit]:
    """按第 51、52 轮规则生成一组独立划分的重构波形，每个种子返回一次。
    train_wave、test_wave 为 (试次数,22,750) 微伏。顺序见 CHANNELS。
    train_users 为九人的 0–8 编号，train_tasks 为训练侧的四类 0–3 动作。
    folds 为 1–6 的训练侧交叉拟合组，组内按采集顺序排列。
    blocks 是用于底波拟合的训练段编号。默认等于 folds。
    profiles 给每个测试试次选择离线个人参数，测试侧无需动作标签。
    spectra 可传原始档案中的两侧频谱以精确保留归档单精度，不传则从波形计算。
    initial 为训练、测试两侧的五带初始系数，frozen_carriers 为可选的已验证底波。
    carrier_threads 是底波数值计算的线程数。
    适用范围为原来研究的九人、四动作、六组校准。输出不构成隐私上界。
    """
    x, test = map(lambda v: np.ascontiguousarray(v, dtype="f4"), (train_wave, test_wave))
    if any(
        w.ndim != 3 or w.shape[1:] != (22, 750) or not len(w) or not np.isfinite(w).all()
        for w in [x, test]
    ):
        raise ValueError("需要有限值 EEG 数组，形状为 (试次数,22,750)")

    def vector(v, n, name):
        z = np.asarray(v)
        if z.shape != (n,) or z.dtype.kind not in "iu":
            raise ValueError(f"{name} 必须为长度 {n} 的整数向量")
        return z.astype(int)

    a = Bag(
        s=vector(train_users, len(x), "train_users"),
        y=vector(train_tasks, len(x), "train_tasks"),
        run=vector(folds, len(x), "folds"),
    )
    groups = vector(folds if blocks is None else blocks, len(x), "blocks")
    users = vector(profiles, len(test), "profiles")
    for v, want in [(a.s, np.arange(9)), (a.y, np.arange(4)), (a.run, np.arange(1, 7))]:
        if not np.array_equal(np.unique(v), want):
            raise ValueError("训练编号要求为 0–8、0–3、1–6")
    if users.min() < 0 or users.max() > 8:
        raise ValueError("缺少个人校准参数")
    if len(np.unique(groups)) < 2:
        raise ValueError("底波校正需要至少两个不同训练段")
    for group in np.unique(groups):
        ix = groups == group
        if np.bincount(4 * a.s[ix] + a.y[ix], minlength=36).min() < 2:
            raise ValueError("各底波训练段每人每动作至少需要两条记录")
    if not variants or not set(variants) <= {"N", "C"}:
        raise ValueError("请选择 C 或 N")
    from_archive = spectra is not None
    if spectra is None:
        spectra = (to_z(x, FS), to_z(test, FS))
    for w, z in zip((x, test), spectra, strict=True):
        if z.shape != (len(w), 3, 22, 126) or not np.isfinite(z).all():
            raise ValueError("档案频谱形状或数值异常")
    tr = Data(
        spectra[0], a.s, a.y, groups, np.zeros(len(x), int), np.arange(len(x)), FS, list(CHANNELS)
    )
    unknown = np.full(len(test), -1, int)
    te = Data(
        spectra[1],
        unknown,
        unknown,
        unknown,
        np.ones(len(test), int),
        np.arange(len(test)) + len(x),
        FS,
        list(CHANNELS),
    )
    with threadpool_limits(limits=1):
        if initial is None and frozen_carriers is None:
            initial = _initial_bands(tr, te)
        if initial is not None and set(initial) != set(ORDER):
            raise ValueError("五带缓存不完整")
        powers, guides, frozen, checks = _task_guides(x, a, test, users, variants)
    for order, seed in enumerate(seeds):
        # 与最初的数据存档顺序一致，避免浮点归约的顺序随平台变化。
        if frozen_carriers is None and (from_archive or order):
            initial = {k: tuple(np.ascontiguousarray(z) for z in v) for k, v in initial.items()}
        with threadpool_limits(limits=carrier_threads):
            carriers = (
                _carrier(tr, te, initial, phase_policy, seed)
                if frozen_carriers is None
                else frozen_carriers[seed]
            )
            if len(carriers) != 2 or any(
                v.shape != w.shape or not np.isfinite(v).all() for v, w in zip(carriers, (x, test))
            ):
                raise ValueError("底波形状或数值异常")
        with threadpool_limits(limits=1):
            train, out, state = _release(a, powers, guides, carriers, frozen)
        yield ProtectedSplit(seed, train, out, carriers, state, dict(folds=checks))
