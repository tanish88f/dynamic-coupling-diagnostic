"""Numerical checks of the paper's formulas, independent of the code that uses them."""
import numpy as np
import pytest

import composite as C


def modal_variances(mu, omega, h):
    return omega * sum((1 + mu) ** (2 * k) for k in range(h))


@pytest.mark.parametrize("h", [2, 5, 20])
@pytest.mark.parametrize("m", [0.0, 0.05, 0.3])
def test_theorem1_derivative_identity(h, m):
    """dD/dm from the closed form equals a finite difference of S^2/Q."""
    mu2 = np.array([-0.3, -0.45, -0.6, -0.9])
    omega = np.array([1.3, 1.0, 0.8, 1.1, 0.9])
    slope = np.array([0.4, -0.2, 0.1, 0.3])            # subdominant modes also move with m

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


def test_theorem1_capacity_is_forward_effective_rank():
    """The modal formula equals the effective rank of the summed forward covariance."""
    rng = np.random.default_rng(0)
    U = np.linalg.qr(rng.standard_normal((6, 6)))[0]
    mu, omega = np.array([-0.05, -0.3, -0.4, -0.5, -0.7, -0.9]), rng.uniform(0.5, 1.5, 6)
    A, Om = np.eye(6) + U @ np.diag(mu) @ U.T, U @ np.diag(omega) @ U.T
    cov = sum(np.linalg.matrix_power(A, k) @ Om @ np.linalg.matrix_power(A, k).T for k in range(12))
    s = modal_variances(mu, omega, 12)
    assert C.erank(cov) == pytest.approx(s.sum() ** 2 / (s ** 2).sum(), rel=1e-10)


@pytest.mark.parametrize("m,theta", [(0.05, 0.3), (0.2, 0.7), (0.9, 0.5)])
def test_theorem2a_same_summaries_different_coupling(m, theta):
    """Same covariance, margin and autocorrelation of the mean; only one system is coupled."""
    B1 = -m * np.eye(2)
    B2 = np.array([[-m - theta, theta], [theta, -m - theta]])
    assert np.abs(C.offd(B1)).max() == 0 < np.abs(C.offd(B2)).max()
    for B in (B1, B2):
        A = np.eye(2) + B
        assert np.linalg.eigvalsh(np.eye(2) - A @ A.T)[0] > 0        # valid shock covariance for Cov(X) = I
        assert -np.linalg.eigvalsh(B)[-1] == pytest.approx(m)
        one = np.ones(2)
        assert one @ A @ one / (one @ one) == pytest.approx(1 - m)   # autocorrelation of the mean


def test_theorem2b_factor_model_has_a_feedback_twin():
    """A first-order system with the factor model's operator, covariance and first autocovariance."""
    b = np.random.default_rng(4).uniform(-1.5, 1.5, 12)
    phi, v, s2 = 0.9, 2.0, 0.7
    cov, cross = v * np.outer(b, b) + s2 * np.eye(12), phi * v * np.outer(b, b)
    A = cross @ np.linalg.inv(cov)
    shocks = cov - A @ cov @ A.T
    assert np.linalg.eigvalsh(shocks)[0] >= s2 - 1e-10
    assert np.abs(np.linalg.eigvals(A)).max() < 1
    state = np.zeros((12, 12))
    for _ in range(600):
        state = A @ state @ A.T + shocks
    assert np.allclose(state, cov) and np.allclose(A @ state, cross)


def test_theorem4_common_factor_operator():
    """The Sherman-Morrison form of the population operator, and rho -> +1."""
    b = np.random.default_rng(1).uniform(0.4, 1.6, 40)
    phi, v, s2 = 0.98, 50.0, 1.0
    cov = v * np.outer(b, b) + s2 * np.eye(40)
    cross = (phi - 1) * v * np.outer(b, b) - s2 * np.eye(40)
    B = cross @ np.linalg.inv(cov)
    c = v * phi / (s2 + v * (b @ b))
    assert np.allclose(B, c * np.outer(b, b) - np.eye(40), atol=1e-10)
    assert C.rhoB(B) > 0.99


@pytest.mark.parametrize("seed", range(5))
def test_theorem4a_lower_bound(seed):
    """rho >= 1 - 4 beta / (1 - beta) for one factor, at any persistence and noise level."""
    rng = np.random.default_rng(seed)
    b = rng.uniform(0.1, 1.5, 40) * rng.choice([-1, 1], 40)
    phi, v, s2 = rng.uniform(0.1, 0.99), rng.uniform(0.1, 20), rng.uniform(0.1, 5)
    beta = (b ** 2).max() / (b @ b)
    c = phi * v / (s2 + v * (b @ b))
    assert beta < 0.2
    assert C.rhoB(c * np.outer(b, b) - np.eye(40)) >= 1 - 4 * beta / (1 - beta)


def test_several_factors_lower_rho_without_feedback():
    from fix13_rho_factors import baskets, operator, NOISE
    rng = np.random.default_rng(5)
    med = [np.median([C.rhoB(operator(m.T @ m, NOISE ** 2)) for m in (baskets(rng, k) for _ in range(40))])
           for k in (1, 3, 8)]
    assert med[0] > 0.98 > med[1] > 0.3 > med[2]


def test_theorem4_coupling_branch_diagonal_is_own_reversion():
    rng = np.random.default_rng(2)
    u = rng.standard_normal(30)
    u /= np.linalg.norm(u)
    d = rng.uniform(-0.8, -0.2, 30)
    B = np.diag(d) + 0.5 * (np.outer(u, u) - np.diag(u * u))
    assert np.allclose(np.diag(B), d)
    assert C.rhoB(B) == pytest.approx(
        np.corrcoef(d, np.linalg.eigh(C.offd(B))[1][:, -1] ** 2)[0, 1], abs=1e-10)


def test_theorem3_size_when_the_whole_map_is_applied_to_raw_shifts():
    """Independent columns, shift before residualizing: false positives stay near 5%."""
    from fix12_residualization_size import rejects, W
    rng = np.random.default_rng(3)
    released = corrected = 0
    for _ in range(60):
        a, b = rejects(rng.standard_normal((W, 12)), rng)
        released, corrected = released + a, corrected + b
    assert released == 60                 # the released order fails on a narrow white-noise panel
    assert corrected <= 9                 # P(more than 9 of 60 | 5%) is below 0.002
