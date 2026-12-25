"""Numerical checks of the paper's statements, independent of the code that uses them."""
import itertools

import numpy as np
import pytest

import diagnostic as C


def modal_variances(mu, omega, h):
    return omega * sum((1 + mu) ** (2 * k) for k in range(h))


def random_covariance(rng, n):
    X = rng.standard_normal((n, n + 2))
    return X @ X.T / (n + 2) + 0.05 * np.eye(n)


def sqrtm(G):
    w, V = np.linalg.eigh(G)
    return (V * np.sqrt(w)) @ V.T, (V / np.sqrt(w)) @ V.T


@pytest.mark.parametrize("norm", [0.3, 0.9, 0.999, 1.001, 1.4])
def test_theorem1a_noise_is_positive_exactly_below_norm_one(norm):
    rng = np.random.default_rng(0)
    for n in (2, 5, 9):
        G = random_covariance(rng, n)
        half, inv = sqrtm(G)
        K = rng.standard_normal((n, n))
        K *= norm / np.linalg.norm(K, 2)
        A = half @ K @ inv
        Om = G - A @ G @ A.T
        assert (np.linalg.eigvalsh((Om + Om.T) / 2)[0] > 0) == (norm < 1)
        if norm < 1:
            state = np.zeros((n, n))
            for _ in range(20000 if norm > 0.99 else 400):
                state = A @ state @ A.T + Om
            assert np.allclose(state, G, rtol=1e-6, atol=1e-8)


def test_theorem1b_which_uncoupled_systems_fit():
    rng = np.random.default_rng(1)
    for _ in range(4000):
        r, a, b = rng.uniform(-0.999, 0.999, 3)
        G = np.array([[1, r], [r, 1]])
        ok = np.linalg.eigvalsh(G * (1 - np.outer([a, b], [a, b])))[0] > 0
        assert ok == (abs(r) < np.sqrt((1 - a * a) * (1 - b * b)) / (1 - a * b))


@pytest.mark.parametrize("n,a", [(2, 0.8), (2, -0.6), (7, 0.95), (30, 0.3)])
def test_theorem1c_coupled_twin_of_an_uncoupled_system(n, a):
    G = random_covariance(np.random.default_rng(n), n)
    w = np.zeros(n)
    w[:2] = 1, -1
    tau = 1.0
    while np.linalg.eigvalsh(G - (a * np.eye(n) - tau * np.outer(w, w)) @ G @ (a * np.eye(n) - tau * np.outer(w, w)))[0] <= 0:
        tau /= 2
    A = a * np.eye(n) - tau * np.outer(w, w)
    one = np.ones(n)
    assert abs(A[0, 1] - tau) < 1e-12 and tau > 0                              # coupled
    assert np.linalg.eigvalsh((A + A.T) / 2)[-1] == pytest.approx(a)           # margin 1 - a
    power = np.eye(n)
    for k in range(8):                                                          # market autocovariances
        assert one @ power @ G @ one == pytest.approx(a ** k * (one @ G @ one), rel=1e-9)
        power = A @ power


def test_theorem2_factor_model_has_a_feedback_twin():
    """A first-order system with the factor model's operator, covariance and first autocovariance."""
    b = np.random.default_rng(4).uniform(-1.5, 1.5, 12)
    phi, v, s2 = 0.9, 2.0, 0.7
    cov, cross = v * np.outer(b, b) + s2 * np.eye(12), phi * v * np.outer(b, b)
    A = cross @ np.linalg.inv(cov)
    noise = cov - A @ cov @ A.T
    assert np.linalg.eigvalsh(noise)[0] >= s2 - 1e-10
    state = np.zeros((12, 12))
    for _ in range(600):
        state = A @ state @ A.T + noise
    assert np.allclose(state, cov) and np.allclose(A @ state, cross)
    kappa = v * (b @ b) / (s2 + v * (b @ b))
    assert np.allclose(np.linalg.matrix_power(A, 3) @ cov, (phi * kappa) ** 2 * phi * v * np.outer(b, b))
    assert kappa < 1 and np.abs(C.offd(A)).max() > 0


@pytest.mark.parametrize("h", [2, 5, 20])
@pytest.mark.parametrize("m", [0.0, 0.05, 0.3])
def test_theorem3_derivative_identity(h, m):
    """dD/dm from the closed form equals a finite difference of S^2/Q."""
    mu2 = np.array([-0.3, -0.45, -0.6, -0.9])
    omega = np.array([1.3, 1.0, 0.8, 1.1, 0.9])
    slope = np.array([0.4, -0.2, 0.1, 0.3])            # the other modes also move with m

    def sigma(x):
        return modal_variances(np.concatenate([[-x], mu2 + slope * x]), omega, h)

    def capacity(x):
        s = sigma(x)
        return s.sum() ** 2 / (s ** 2).sum()

    eps = 1e-5
    numeric = (capacity(m + eps) - capacity(m - eps)) / (2 * eps)
    s, ds = sigma(m), (sigma(m + eps) - sigma(m - eps)) / (2 * eps)
    S, Q = s.sum(), (s ** 2).sum()
    closed = 2 * S / Q ** 2 * ((S * s[0] - Q) * abs(ds[0]) + ((Q - S * s[1:]) * ds[1:]).sum())
    assert ds[0] < 0
    assert closed == pytest.approx(numeric, rel=1e-5)
    if m == 0.0:
        assert ds[0] == pytest.approx(-omega[0] * h * (h - 1), rel=1e-4)


def test_theorem3_capacity_is_forward_effective_rank():
    rng = np.random.default_rng(0)
    U = np.linalg.qr(rng.standard_normal((6, 6)))[0]
    mu, omega = np.array([-0.05, -0.3, -0.4, -0.5, -0.7, -0.9]), rng.uniform(0.5, 1.5, 6)
    A, Om = np.eye(6) + U @ np.diag(mu) @ U.T, U @ np.diag(omega) @ U.T
    cov = sum(np.linalg.matrix_power(A, k) @ Om @ np.linalg.matrix_power(A, k).T for k in range(12))
    s = modal_variances(mu, omega, 12)
    assert C.erank(cov) == pytest.approx(s.sum() ** 2 / (s ** 2).sum(), rel=1e-10)


def test_theorem3_long_horizon_slope():
    mu2, slope = np.array([-0.5, -0.3]), np.array([-5.0, 2.0])
    omega = np.array([1.0, 2.0, 0.7])

    def capacity(x, h):
        s = modal_variances(np.concatenate([[-x], mu2 + slope * x]), omega, h)
        return s.sum() ** 2 / (s ** 2).sum()

    limit = 2 / omega[0] * np.sum(omega[1:] / (1 - (1 + mu2) ** 2))
    assert (capacity(1e-7, 4000) - capacity(0, 4000)) / 1e-7 == pytest.approx(limit, rel=2e-3)


def test_theorem3_capacity_can_rise_at_a_short_horizon():
    def capacity(m):
        s = modal_variances(np.array([-m, -0.5 - 5 * m]), np.array([4.0, 1.0]), 2)
        return s.sum() ** 2 / (s ** 2).sum()

    assert capacity(0.0) > capacity(0.005) > capacity(0.01)


def all_shift_p(X, stat):
    """p-value over every choice of column offsets."""
    W, N = X.shape
    obs = stat(X)
    hits = [stat(np.column_stack([np.roll(X[:, j], o[j]) for j in range(N)])) >= obs - 1e-12
            for o in itertools.product(range(W), repeat=N)]
    return float(np.mean(hits))


def test_theorem4a_exact_size_for_a_dependent_but_invariant_window():
    """Columns sharing one random scale are dependent, and their law is still invariant under shifts."""
    rng = np.random.default_rng(3)

    def stat(Y):
        return abs(float(Y[:, 0] @ Y[:, 1]))

    p = np.array([all_shift_p(rng.lognormal() * rng.standard_normal((6, 2)), stat) for _ in range(1500)])
    for alpha in (0.05, 0.1, 0.25):
        assert np.mean(p <= alpha) <= alpha + 3 * np.sqrt(alpha * (1 - alpha) / len(p))


def test_theorem4b_same_day_correlation_breaks_the_size():
    rng = np.random.default_rng(4)
    L = np.linalg.cholesky(np.array([[1.0, 0.9], [0.9, 1.0]]))

    def stat(Y):
        return float(Y[:, 0] @ Y[:, 1])

    p = np.array([all_shift_p(rng.standard_normal((6, 2)) @ L.T, stat) for _ in range(400)])
    # only the 6 relative offsets matter here, so the smallest p-value is 1/6
    assert p.min() == pytest.approx(1 / 6)
    assert np.mean(p <= 1 / 6 + 1e-9) > 0.6


def test_theorem4b_needs_more_than_non_invariance_for_discrete_laws():
    """Windows that a shift leaves unchanged: this law is not invariant, and no statistic exceeds its level."""
    shifts = lambda x: [tuple(np.roll(x, k)) for k in range(6)]
    law = {s: 0.3 for s in set(shifts((1, 0, 0, 1, 0, 0)))}
    law[(1, 0, 1, 0, 1, 0)], law[(0, 1, 0, 1, 0, 1)] = 0.06, 0.04
    assert len(law) == 5 and sum(law.values()) == pytest.approx(1)
    points = list(law)
    for values in itertools.product(range(5), repeat=5):              # every ordering of the five windows, ties too
        stat = dict(zip(points, values))
        p = {x: np.mean([stat[y] >= stat[x] for y in shifts(x)]) for x in points}
        for alpha in set(p.values()):
            assert sum(law[x] for x in points if p[x] <= alpha) <= alpha + 1e-12


def operator_rho(b):
    """rho of the one-factor model in original units: diag B = -1 + c b^2 and C = c (bb' - diag)."""
    H = np.outer(b, b) - np.diag(b ** 2)
    return C.rhoB(0.5 * H / (b @ b) + np.diag(0.5 * b ** 2 / (b @ b)))


@pytest.mark.parametrize("seed", range(5))
def test_theorem5_factor_operator(seed):
    rng = np.random.default_rng(seed)
    b = rng.uniform(0.1, 1.5, 40) * rng.choice([-1, 1], 40)
    phi, v, s2 = rng.uniform(0.1, 0.99), rng.uniform(0.1, 20), rng.uniform(0.1, 5)
    cov = v * np.outer(b, b) + s2 * np.eye(40)
    B = (phi - 1) * v * np.outer(b, b) - s2 * np.eye(40)
    B = B @ np.linalg.inv(cov)
    mu = np.linalg.eigvalsh(np.outer(b, b) - np.diag(b ** 2))[-1]
    p = b ** 2 / (mu + b ** 2)
    assert p.sum() == pytest.approx(1)
    assert C.rhoB(B) == pytest.approx(np.corrcoef(p / (1 - p), p * (1 - p))[0, 1], abs=1e-9)


def test_theorem5a_rho_is_positive_for_any_loadings():
    rng = np.random.default_rng(12)
    for _ in range(3000):
        n = rng.integers(3, 12)
        b = np.exp(rng.uniform(-6, 6, n) * rng.uniform(0.1, 1)) * rng.choice([-1, 1], n)
        assert operator_rho(b) > 0


def test_theorem5b_lower_bound_up_to_one_half():
    rng = np.random.default_rng(11)
    tried = 0
    while tried < 2000:
        n = rng.integers(3, 12)
        b = rng.uniform(0, 1, n) ** rng.uniform(0.2, 4)
        beta = (b ** 2).max() / (b @ b)
        if beta >= 0.5 or np.std(b ** 2) < 1e-6:
            continue
        a = (1 - 2 * beta) * (1 - beta) ** 2
        assert operator_rho(b) >= 2 * np.sqrt(a) / (1 + a) - 1e-9
        tried += 1


@pytest.mark.parametrize("n", [3, 5, 20, 200])
def test_theorem5c_family_reaching_the_limit(n):
    b = np.zeros(n)
    b[0], b[1] = 1e4, 1.0
    assert operator_rho(b) == pytest.approx(np.sqrt((n - 2) / (2 * (n - 1))), abs=1e-5)


@pytest.mark.parametrize("r", [-1.0, -0.3, 0.0, 0.8, 1.0])
def test_theorem5d_feedback_can_give_any_value(r):
    rng = np.random.default_rng(2)
    u = rng.standard_normal(20)
    u /= np.linalg.norm(u)
    H = np.outer(u, u) - np.diag(u * u)
    y = np.linalg.eigh(H)[1][:, -1] ** 2
    z = y - y.mean()
    z /= np.linalg.norm(z)
    w = rng.standard_normal(20)
    w -= w.mean()
    w -= (w @ z) * z
    w /= np.linalg.norm(w)
    B = np.diag(-0.5 + 0.05 * (r * z + np.sqrt(1 - r ** 2) * w)) + 0.1 * H
    assert np.abs(np.linalg.eigvals(np.eye(20) + B)).max() < 1
    assert C.rhoB(B) == pytest.approx(r, abs=1e-9)


def test_several_factors_lower_rho_without_feedback():
    from rho_factors import NOISE, baskets, operator
    rng = np.random.default_rng(5)
    med = [np.median([C.rhoB(operator(m.T @ m, NOISE ** 2)) for m in (baskets(rng, k) for _ in range(40))])
           for k in (1, 3, 8)]
    assert med[0] > 0.98 > med[1] > 0.3 > med[2]


def test_size_when_the_whole_map_is_applied_to_raw_shifts():
    """Independent columns, shifted before the market is removed: false positives stay near 5%."""
    from size_order import W, rejects
    rng = np.random.default_rng(3)
    released = corrected = 0
    for _ in range(60):
        a, b = rejects(rng.standard_normal((W, 12)), rng)
        released, corrected = released + a, corrected + b
    assert released == 60                 # the released order fails on a narrow white-noise panel
    assert corrected <= 9                 # P(more than 9 of 60 | 5%) is below 0.002
