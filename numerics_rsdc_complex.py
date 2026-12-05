"""Numerical illustration for restricted SDC (Algorithm 1, Constructions 1 and 2):
complex Hermitian families.

Usage:
    python numerics_rsdc_complex.py

For random complex Hermitian families C_1,...,C_m of order n,
the script builds SDC extensions Ct_i of order n+d and a nonsingular Q with
Q^* Ct_i Q real diagonal, by Construction 1 (three pivots, Proposition 3.8),
Construction 2 (rank-sum with the input basis, Proposition 3.12) and
Construction 3 (coordinate generators, Proposition 3.10). For each (n, m)
it reports, over 10 families, the extension dimension d (the same for all families
of a row), the mean and the maximum of kappa(Q) (2-norm), and
  maxres = max over families, constructions and i of
           ||offdiag(Q^* Ct_i Q)||_F / max(1, ||Ct_i||_F),
  and, for Constructions 1 and 3, of the representation error
           ||V diag(a_i) V^* - C_i||_F / max(1, ||C_i||_F).
Values of maxres at rounding level certify the extensions.
@Thanh Hieu LE @MQNU - DEC 1, 2026
"""
import numpy as np
import scipy.linalg as sl

CPLX = True   # complex Hermitian data
rng = np.random.default_rng(2026)


def H(A):
    """Conjugate transpose."""
    return A.conj().T


def randn(*shape):
    A = rng.standard_normal(shape)
    if CPLX:
        A = A + 1j * rng.standard_normal(shape)
    return A


def dense(n):
    A = randn(n, n)
    return (A + H(A)) / 2


def lowrank(n, r):
    W = randn(n, r)
    s = rng.choice([-1, 1], r) * (1 + rng.random(r))
    return W @ np.diag(s) @ H(W)


def sqrtm_psd(S):
    w, U = np.linalg.eigh(S)
    return U @ np.diag(np.sqrt(w)) @ H(U)


def ext_check(Cs, V, A):
    """Steps 9-11 of Algorithm 1: C_i = V diag(a_i) V^*, a_i real.
    Returns d, kappa(Q) and the largest relative off-diagonal residual."""
    n, N = V.shape
    _, _, piv = sl.qr(V, pivoting=True, mode="economic")
    piv = np.r_[piv[:n], np.setdiff1d(np.arange(N), piv[:n])]
    V, A = V[:, piv], A[:, piv]
    V1, V2 = V[:, :n], V[:, n:]
    X = H(V2)
    d = N - n
    V1is = H(np.linalg.inv(V1))                       # V_1^{-*}
    Q = np.block([[V1is, np.zeros((n, d))], [X @ V1is, np.eye(d)]])
    res = 0.0
    for C, a in zip(Cs, A):
        F = np.diag(a[n:])
        Ct = np.block([[C, -H(X) @ F], [-F @ X, F]])  # extension (3.3)
        D = H(Q) @ Ct @ Q
        off = np.linalg.norm(D - np.diag(np.diag(D)))
        res = max(res, off / max(1.0, np.linalg.norm(Ct)))
    return d, np.linalg.cond(Q), res


def construction1(Cs):
    """Three-pivot construction of Proposition 3.8, optimized over the index b
    in the role of 2 (step 3 of Algorithm 1)."""
    n, m = Cs[0].shape[0], len(Cs)
    best = None
    for b in range(m):
        beta = np.linalg.eigvalsh(Cs[b]).max() + 1.0
        S = beta * np.eye(n) - Cs[b]
        Sh = sqrtm_psd(S)
        Sih = np.linalg.inv(Sh)
        others = [j for j in range(m) if j != b]
        t, dec = {}, {}
        for j in others:
            w, Z = np.linalg.eigh(Sih @ Cs[j] @ Sih)
            tol = 1e-9 * max(1.0, np.abs(w).max())
            mult = [np.sum(np.abs(w - x) <= tol) for x in w]
            eta = w[int(np.argmax(mult))]               # eigenvalue of maximal multiplicity
            keep = np.abs(w - eta) > tol
            t[j] = int(keep.sum())
            dec[j] = (eta, w[keep] - eta, Z[:, keep], w, Z)
        order = sorted(others, key=lambda j: -t[j])
        j1, j3, rest = order[0], order[1], order[2:]
        d = n + sum(t[j] for j in rest)
        if best is None or d < best[0]:
            best = (d, b, j1, j3, rest, beta, Sh, dec)
    d, b, j1, j3, rest, beta, Sh, dec = best
    w1, U = np.linalg.eigh(Cs[j1])                    # first pivot: unitary U
    _, _, _, g3, R = dec[j3]                          # third pivot relative to S
    V = np.hstack([U, Sh @ R] + [Sh @ dec[j][2] for j in rest])
    A = np.zeros((m, V.shape[1]))
    A[j1, :n] = w1
    A[b, :n] = beta
    A[b, n:2 * n] = -1.0
    A[j3, n:2 * n] = g3
    off = 2 * n
    for j in rest:
        eta, lam, _, _, _ = dec[j]
        A[j, n:2 * n] = eta
        A[j, off:off + len(lam)] = lam
        off += len(lam)
    err = max(np.linalg.norm(V @ np.diag(A[i]) @ H(V) - Cs[i])
              / max(1.0, np.linalg.norm(Cs[i])) for i in range(m))
    return V, A, err


def construction2(Cs):
    """Rank-sum construction of Proposition 3.12 with the input basis."""
    m = len(Cs)
    blocks = []
    for i, C in enumerate(Cs):
        w, U = np.linalg.eigh(C)
        k = np.abs(w) > 1e-9 * max(1.0, np.abs(w).max())
        blocks.append((i, w[k], U[:, k]))
    W = np.hstack([U for _, _, U in blocks])
    Uk, sv, _ = np.linalg.svd(W)
    r = int(np.sum(sv > 1e-9 * sv[0]))
    K = Uk[:, r:]                                     # basis of the common kernel
    V = np.hstack([W, K])
    A = np.zeros((m, V.shape[1]))
    off = 0
    for i, w, _ in blocks:
        A[i, off:off + len(w)] = w
        off += len(w)
    return V, A


def construction3(Cs):
    """Coordinate construction of Proposition 3.10: generators e_a,
    e_a + e_b and, in the complex case, e_a + i e_b (a < b)."""
    n, m = Cs[0].shape[0], len(Cs)
    I = np.eye(n)
    gens, coef = [], []
    diag = [C.diagonal().real.copy() for C in Cs]
    for a in range(n):
        for b in range(a + 1, n):
            gens.append(I[:, a] + I[:, b])
            al = np.array([C[a, b].real for C in Cs])
            coef.append(al)
            for i in range(m):
                diag[i][a] -= al[i]; diag[i][b] -= al[i]
            if CPLX:
                gens.append(I[:, a] + 1j * I[:, b])
                ga = np.array([-C[a, b].imag for C in Cs])
                coef.append(ga)
                for i in range(m):
                    diag[i][a] -= ga[i]; diag[i][b] -= ga[i]
    V = np.column_stack([I[:, a] for a in range(n)] + gens).astype(complex if CPLX else float)
    A = np.column_stack([np.array([diag[i][a] for i in range(m)]) for a in range(n)] + coef)
    err = max(np.linalg.norm(V @ np.diag(A[i]) @ H(V) - Cs[i])
              / max(1.0, np.linalg.norm(Cs[i])) for i in range(m))
    return V, A, err


rows = []
for kind in ["dense", "lowrank"]:
    for n in (5, 10, 20):
        for m in (3, 4, 6):
            d1s, k1, d2s, k2, d3s, k3, res = [], [], [], [], [], [], []
            for _ in range(10):
                if kind == "dense":
                    Cs = [dense(n) for _ in range(m)]
                else:
                    Cs = [lowrank(n, (n + 1) // 2) for _ in range(m)]
                V, A, err = construction1(Cs)
                d, k, r = ext_check(Cs, V, A)
                d1s.append(d); k1.append(k); res.append(max(r, err))
                V, A = construction2(Cs)
                d, k, r = ext_check(Cs, V, A)
                d2s.append(d); k2.append(k); res.append(r)
                V, A, err = construction3(Cs)
                d, k, r = ext_check(Cs, V, A)
                d3s.append(d); k3.append(k); res.append(max(r, err))
            assert len(set(d1s)) == 1 and len(set(d2s)) == 1 and len(set(d3s)) == 1
            rows.append((kind, n, m, (m - 1) * n, (m - 2) * (n - 1) + 1,
                         d1s[0], np.mean(k1), np.max(k1),
                         d2s[0], np.mean(k2), np.max(k2),
                         d3s[0], np.mean(k3), np.max(k3), max(res)))

print(f"field: {'complex Hermitian' if CPLX else 'real symmetric'}")
print(f"{'family':9}{'n':>4}{'m':>3}{'(m-1)n':>8}{'beta':>6}{'d1':>5}{'kQ1mean':>9}"
      f"{'kQ1max':>9}{'d2':>5}{'kQ2mean':>9}{'kQ2max':>9}{'d3':>5}{'kQ3mean':>9}{'kQ3max':>9}{'maxres':>10}")
for r in rows:
    print(f"{r[0]:9}{r[1]:4}{r[2]:3}{r[3]:8}{r[4]:6}{r[5]:5}{r[6]:9.1f}{r[7]:9.1f}"
          f"{r[8]:5}{r[9]:9.1f}{r[10]:9.1f}{r[11]:5}{r[12]:9.1f}{r[13]:9.1f}{r[14]:10.1e}")
