# Lean proofs

Lean 4 with Mathlib (v4.37.1). Every file is checked without `sorry` and without new axioms.

**What these files do not prove.** Existence and stability of the stationary process (only the matrix
statements are proved), Theorem 1(b), Theorems 2 and 3, Theorem 5(d), the Monte Carlo p-value in
Theorem 4(a), and, in Theorem 5, that the given vector belongs to the *largest* eigenvalue and that `rho`
equals the correlation of `p/(1-p)` and `p(1-p)` (the proofs start from that form).

| Lean theorem | Statement in the paper | Differences |
|---|---|---|
| `noise_posDef_iff` | Theorem 1(a): `Gamma - A Gamma A'` is positive definite iff the operator norm of `S^-1 A S` is below 1, where `Gamma = S S'` | any invertible `S`, not only the symmetric square root |
| `noise_posDef_of_norm_lt_one` | Theorem 1(a), converse: every `K` with norm below 1 gives such a system | |
| `coupled_twin` | Theorem 1(c): the coupled system `a I - tau w w'` has positive definite noise, the same autocovariances of the sum, the same margin and a non-zero off-diagonal entry | `w = e_i - e_j` for any two stocks `i != j` |
| `size_le` | Theorem 4(a): under invariance the p-value over all shifts has size at most its level | finite sample space, any finite group |
| `invariant_of_valid` | Theorem 4(b): if every statistic has the right size, the law is invariant | finite sample space, no shift fixes a point (the paper assumes a density) |
| `eigenvector` | the eigenvector `b_i / (mu + b_i^2)` in the proof of Theorem 5 | |
| `share_le` | `p_i <= beta` in the proof of Theorem 5(b) | for the stock with the largest loading; `p_i` grows with `b_i^2` |
| `cross_pos` | Theorem 5(a): the covariance of `p/(1-p)` and `p(1-p)` is positive | any probability vector with entries below 1, not all equal |
| `bound` | Theorem 5(b), as the inequality `corr^2 >= 4a/(1+a)^2` cleared of denominators | |
| `spike_value`, `spike_limit` | Theorem 5(c): the attaining family and its limit | |

Build with `lake exe cache get` and `lake build`; `lake env lean Axioms.lean` prints the axioms
(`propext`, `Classical.choice`, `Quot.sound` only).
