"""Frozen three-blade composite functions, byte-identical to replication/scp_full_us.py.
Shared by the referee-fix analysis scripts so every recomputation uses the same operator."""
import numpy as np

W, STEP, KBASE, NSUR = 120, 5, 60, 60
ALPHA, KM, TAU_DETECT = 0.05, (3, 5), 1.0

def sym(M): return .5 * (M + M.T)
def offd(M):
    Mo = M.copy(); np.fill_diagonal(Mo, 0); return Mo
def corr(a, b):
    a = a - a.mean(); b = b - b.mean(); da = np.sqrt((a * a).sum()); db = np.sqrt((b * b).sum())
    return 0. if da < 1e-9 or db < 1e-9 else float((a * b).sum() / (da * db))
def lead(M):
    w = np.sort(np.clip(np.linalg.eigvalsh(sym(M)), 0, None))[::-1]; return w[0] / (w.sum() + 1e-12)
def erank(M):
    w = np.clip(np.linalg.eigvalsh(sym(M)), 0, None); s = w.sum(); return (s * s) / (np.sum(w * w) + 1e-18) if s > 0 else 1.
def avgcorr(X):
    C = np.corrcoef(X.T); C = np.nan_to_num(C); return C[np.triu_indices(X.shape[1], 1)].mean()
def _std(X):
    s = X.std(0); s = np.where(s < 1e-12, 1., s); return (X - X.mean(0)) / s
def resid(X):
    m = X.mean(1); b = (X.T @ m) / (m @ m + 1e-12); return X - np.outer(m, b)
def fitB(Xs, r=1e-3):
    Xl = Xs[:-1]; dX = Xs[1:] - Xs[:-1]; G = Xl.T @ Xl + r * np.eye(Xs.shape[1]); return (dX.T @ Xl) @ np.linalg.inv(G)
def tlB(B, bq):
    w1 = np.linalg.eigh(sym(B))[1][:, -1]; off = offd(B); Pq = offd(np.outer(bq, bq))
    return float(w1 @ (off - (np.sum(off * Pq) / (np.sum(Pq * Pq) + 1e-12)) * Pq) @ w1)
def rhoB(B): return corr(np.diag(B), (np.linalg.eigh(sym(offd(B)))[1][:, -1]) ** 2)

def wfeat(Rmat, t, W=W, residualize=True, do_perm=True, rng=None, nsur=NSUR):
    Xw = Rmat[t - W:t]; X = resid(Xw) if residualize else Xw; Xs = _std(X); n = Xs.shape[1]
    bq = np.linalg.eigh(sym(np.corrcoef(Xs.T)))[1][:, -1]; B = fitB(Xs)
    tl = tlB(B, bq)
    cm = Xw.mean(1); cm = cm - cm.mean(); ac = float(np.sum(cm[1:] * cm[:-1]) / (np.sum(cm * cm) + 1e-12))
    ptl = np.nan
    if do_perm:
        ge = 0
        for _ in range(nsur):
            sh = Xs[(np.arange(W)[:, None] - rng.integers(1, W, n)) % W, np.arange(n)]
            if tlB(fitB(sh), bq) >= tl: ge += 1
        ptl = ge / nsur
    return dict(ac=ac, tl=tl, ptl=ptl)

def causal_z(x, K=KBASE):
    z = np.zeros_like(x, float)
    for i in range(len(x)):
        ref = x[max(0, i - K):i] if i > 5 else x[:max(2, i + 1)]; z[i] = (x[i] - np.mean(ref)) / (np.std(ref) + 1e-9)
    return z

def hard_sys(z, ptl, k=KM[0], m=KM[1]):
    sig = (z > TAU_DETECT) & (ptl < ALPHA); s = np.zeros(len(sig), bool)
    for i in range(len(sig)): s[i] = sig[max(0, i - m + 1):i + 1].sum() >= k
    return sig, s

def series(Rmat, W=W, residualize=True, do_perm=True, rng=None, nsur=NSUR):
    TS = list(range(W, len(Rmat), STEP))
    out = {k: [] for k in ('ac', 'tl', 'ptl')}
    for t in TS:
        f = wfeat(Rmat, t, W, residualize, do_perm, rng, nsur)
        for k in out: out[k].append(f[k])
    return {k: np.array(v) for k, v in out.items()}, np.array(TS)
