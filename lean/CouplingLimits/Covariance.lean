import Mathlib.Analysis.CStarAlgebra.Matrix
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Analysis.Normed.Module.FiniteDimension
import Mathlib.Tactic

/-!
Same-day covariance and the one-step operator.

A stationary VAR(1) with covariance `Γ = S Sᵀ` has noise covariance `Γ - A Γ Aᵀ`.
It is positive definite exactly when `‖S⁻¹ A S‖ < 1` (spectral norm).
A coupled system with the same covariance, margin and autocovariances of the sum
is built by a rank-one correction of `a • 1`.
-/

open Matrix
open scoped Matrix.Norms.L2Operator

namespace CouplingLimits

variable {n : Type*} [Fintype n] [DecidableEq n]

theorem dotProduct_self_eq_norm_sq (x : EuclideanSpace ℝ n) :
    WithLp.ofLp x ⬝ᵥ WithLp.ofLp x = ‖x‖ ^ 2 := by
  rw [EuclideanSpace.norm_sq_eq]
  simp [dotProduct, sq]

theorem quad_one_sub (K : Matrix n n ℝ) (x : n → ℝ) :
    x ⬝ᵥ ((1 - K * Kᵀ) *ᵥ x) = x ⬝ᵥ x - (Kᵀ *ᵥ x) ⬝ᵥ (Kᵀ *ᵥ x) := by
  rw [sub_mulVec, one_mulVec, dotProduct_sub, ← mulVec_mulVec, dotProduct_mulVec x K,
    ← mulVec_transpose]

/-- A linear map of a finite-dimensional space shrinks every non-zero vector iff its norm is `< 1`. -/
theorem forall_norm_lt_iff_opNorm_lt_one {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [FiniteDimensional ℝ E] [NormedAddCommGroup F] [NormedSpace ℝ F] (T : E →L[ℝ] F) :
    (∀ x : E, x ≠ 0 → ‖T x‖ < ‖x‖) ↔ ‖T‖ < 1 := by
  constructor
  · intro h
    rcases subsingleton_or_nontrivial E with hE | hE
    · have : T = 0 := by
        ext x
        rw [Subsingleton.elim x 0, map_zero]
        rfl
      simp [this]
    · have hs : IsCompact (Metric.sphere (0 : E) 1) := isCompact_sphere 0 1
      have hne : (Metric.sphere (0 : E) 1).Nonempty := NormedSpace.sphere_nonempty.mpr zero_le_one
      obtain ⟨x0, hx0, hmax⟩ := hs.exists_isMaxOn hne T.continuous.norm.continuousOn
      have hx0n : ‖x0‖ = 1 := mem_sphere_zero_iff_norm.mp hx0
      have hlt : ‖T x0‖ < 1 := by
        have := h x0 (by
          intro h0
          rw [h0, norm_zero] at hx0n
          exact zero_ne_one hx0n)
        rwa [hx0n] at this
      refine lt_of_le_of_lt ?_ hlt
      refine T.opNorm_le_bound (norm_nonneg _) (fun x => ?_)
      rcases eq_or_ne x 0 with rfl | hx
      · simp
      have hpos : 0 < ‖x‖ := norm_pos_iff.mpr hx
      have hu : ‖x‖⁻¹ • x ∈ Metric.sphere (0 : E) 1 := by
        rw [mem_sphere_zero_iff_norm, norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ hpos.ne']
      have := hmax hu
      simp only [Set.mem_setOf_eq, map_smul, norm_smul, norm_inv, norm_norm] at this
      rwa [inv_mul_le_iff₀ hpos, mul_comm] at this
  · intro h x hx
    calc ‖T x‖ ≤ ‖T‖ * ‖x‖ := T.le_opNorm x
      _ < 1 * ‖x‖ := mul_lt_mul_of_pos_right h (norm_pos_iff.mpr hx)
      _ = ‖x‖ := one_mul _

theorem posDef_one_sub_iff_forall (K : Matrix n n ℝ) :
    (1 - K * Kᵀ).PosDef ↔
      ∀ x : EuclideanSpace ℝ n, x ≠ 0 → ‖toEuclideanCLM (𝕜 := ℝ) Kᵀ x‖ < ‖x‖ := by
  have herm : (1 - K * Kᵀ).IsHermitian := by
    apply IsHermitian.sub isHermitian_one
    rw [← conjTranspose_eq_transpose_of_trivial]
    exact isHermitian_mul_conjTranspose_self K
  have key : ∀ x : EuclideanSpace ℝ n,
      star (WithLp.ofLp x) ⬝ᵥ ((1 - K * Kᵀ) *ᵥ (WithLp.ofLp x))
        = ‖x‖ ^ 2 - ‖toEuclideanCLM (𝕜 := ℝ) Kᵀ x‖ ^ 2 := by
    intro x
    rw [star_trivial, quad_one_sub, dotProduct_self_eq_norm_sq, ← ofLp_toEuclideanCLM,
      dotProduct_self_eq_norm_sq]
  rw [posDef_iff_dotProduct_mulVec]
  constructor
  · rintro ⟨_, h⟩ x hx
    have h0 : WithLp.ofLp x ≠ 0 := fun hc => hx ((WithLp.ofLp_eq_zero 2).mp hc)
    have := h h0
    rw [key] at this
    exact lt_of_pow_lt_pow_left₀ 2 (norm_nonneg _) (by linarith)
  · intro h
    refine ⟨herm, fun y hy => ?_⟩
    have hx : WithLp.toLp 2 y ≠ 0 := fun hc => hy ((WithLp.toLp_eq_zero 2).mp hc)
    have hlt := h _ hx
    have k := key (WithLp.toLp 2 y)
    rw [show WithLp.ofLp (WithLp.toLp 2 y) = y from rfl] at k
    rw [k]
    have := pow_lt_pow_left₀ hlt (norm_nonneg _) two_ne_zero
    linarith

/-- `1 - K Kᵀ` is positive definite iff the spectral norm of `K` is below one. -/
theorem posDef_one_sub_iff_norm_lt_one (K : Matrix n n ℝ) :
    (1 - K * Kᵀ).PosDef ↔ ‖K‖ < 1 := by
  rw [posDef_one_sub_iff_forall, forall_norm_lt_iff_opNorm_lt_one, l2_opNorm_toEuclideanCLM,
    ← conjTranspose_eq_transpose_of_trivial, l2_opNorm_conjTranspose]

/-- **Theorem 1(a).** With `Γ = S Sᵀ` and `S` invertible, the noise covariance `Γ - A Γ Aᵀ` of a
stationary VAR(1) with covariance `Γ` is positive definite iff `‖S⁻¹ A S‖ < 1`. -/
theorem noise_posDef_iff (S A : Matrix n n ℝ) (hS : IsUnit S) :
    (S * Sᵀ - A * (S * Sᵀ) * Aᵀ).PosDef ↔ ‖S⁻¹ * A * S‖ < 1 := by
  have hdet : IsUnit S.det := (isUnit_iff_isUnit_det S).mp hS
  have key : S * (1 - (S⁻¹ * A * S) * (S⁻¹ * A * S)ᵀ) * star S
      = S * Sᵀ - A * (S * Sᵀ) * Aᵀ := by
    rw [star_eq_conjTranspose, conjTranspose_eq_transpose_of_trivial, mul_sub, sub_mul, mul_one]
    congr 1
    have h1 : S * S⁻¹ = 1 := mul_nonsing_inv S hdet
    have h2 : (Sᵀ)⁻¹ * Sᵀ = 1 := nonsing_inv_mul _ (by rwa [det_transpose])
    rw [transpose_mul, transpose_mul, transpose_nonsing_inv]
    calc S * (S⁻¹ * A * S * (Sᵀ * (Aᵀ * (Sᵀ)⁻¹))) * Sᵀ
        = (S * S⁻¹) * A * (S * Sᵀ) * Aᵀ * ((Sᵀ)⁻¹ * Sᵀ) := by
          simp only [Matrix.mul_assoc]
      _ = A * (S * Sᵀ) * Aᵀ := by rw [h1, h2, Matrix.one_mul, Matrix.mul_one]
  rw [← key, hS.posDef_star_right_conjugate_iff, posDef_one_sub_iff_norm_lt_one]

/-- Every operator with `‖K‖ < 1` gives one: `A = S K S⁻¹`. -/
theorem noise_posDef_of_norm_lt_one (S K : Matrix n n ℝ) (hS : IsUnit S) (hK : ‖K‖ < 1) :
    (S * Sᵀ - (S * K * S⁻¹) * (S * Sᵀ) * (S * K * S⁻¹)ᵀ).PosDef := by
  have hdet : IsUnit S.det := (isUnit_iff_isUnit_det S).mp hS
  rw [noise_posDef_iff S _ hS]
  have : S⁻¹ * (S * K * S⁻¹) * S = K := by
    simp only [← Matrix.mul_assoc, nonsing_inv_mul S hdet, Matrix.one_mul]
    rw [Matrix.mul_assoc, nonsing_inv_mul S hdet, Matrix.mul_one]
  rwa [this]

/-- **Theorem 1(c).** For `Γ = S Sᵀ`, `|a| < 1`, two stocks `i ≠ j` and `w = eᵢ - eⱼ`, a small
`τ > 0` gives a coupled system `A = a • 1 - τ w wᵀ` with positive definite noise, the same mean of
`A ^ k z` as `a • 1` at every lag `k` (so the same autocovariances of the market return), symmetric
part bounded by `a` with equality on `1` (the same margin), and a non-zero effect of `j` on `i`. -/
theorem coupled_twin (S : Matrix n n ℝ) (hS : IsUnit S) (i j : n) (hij : i ≠ j) (a : ℝ)
    (ha : |a| < 1) :
    let w : n → ℝ := Pi.single i 1 - Pi.single j 1
    ∃ τ : ℝ, 0 < τ ∧
      (S * Sᵀ - (a • 1 - τ • vecMulVec w w) * (S * Sᵀ) * (a • 1 - τ • vecMulVec w w)ᵀ).PosDef ∧
      (∀ (k : ℕ) (z : n → ℝ),
        1 ⬝ᵥ (((a • (1 : Matrix n n ℝ) - τ • vecMulVec w w) ^ k) *ᵥ z) = a ^ k * (1 ⬝ᵥ z)) ∧
      (∀ x : n → ℝ, x ⬝ᵥ ((a • 1 - τ • vecMulVec w w) *ᵥ x) ≤ a * (x ⬝ᵥ x)) ∧
      (a • (1 : Matrix n n ℝ) - τ • vecMulVec w w) *ᵥ 1 = a • 1 ∧
      (a • (1 : Matrix n n ℝ) - τ • vecMulVec w w) i j = τ := by
  intro w
  have hdet : IsUnit S.det := (isUnit_iff_isUnit_det S).mp hS
  have h1w : (1 : n → ℝ) ⬝ᵥ w = 0 := by
    simp [w, dotProduct_sub, dotProduct_single]
  have hw1 : w ⬝ᵥ (1 : n → ℝ) = 0 := by rw [dotProduct_comm, h1w]
  set M : Matrix n n ℝ := S⁻¹ * vecMulVec w w * S with hM
  set τ : ℝ := (1 - |a|) / (2 * (‖M‖ + 1)) with hτ
  have hden : 0 < 2 * (‖M‖ + 1) := by positivity
  have hτpos : 0 < τ := div_pos (by linarith) hden
  have rank_one : ∀ z : n → ℝ, vecMulVec w w *ᵥ z = (w ⬝ᵥ z) • w := by
    intro z
    funext k
    simp only [mulVec, dotProduct, vecMulVec_apply, Pi.smul_apply, smul_eq_mul, Finset.sum_mul]
    exact Finset.sum_congr rfl fun l _ => by ring
  have act : ∀ z : n → ℝ, (a • (1 : Matrix n n ℝ) - τ • vecMulVec w w) *ᵥ z
      = a • z - τ • ((w ⬝ᵥ z) • w) := by
    intro z
    rw [sub_mulVec, smul_mulVec, one_mulVec, smul_mulVec, rank_one]
  refine ⟨τ, hτpos, ?_, ?_, ?_, ?_, ?_⟩
  · rw [noise_posDef_iff S _ hS]
    have hK : S⁻¹ * (a • 1 - τ • vecMulVec w w) * S = a • 1 - τ • M := by
      rw [Matrix.mul_sub, Matrix.sub_mul, mul_smul_comm, mul_smul_comm, smul_mul_assoc,
        smul_mul_assoc, Matrix.mul_one, nonsing_inv_mul S hdet, ← hM]
    have h1 : ‖(1 : Matrix n n ℝ)‖ ≤ 1 := by
      rw [← l2_opNorm_toEuclideanCLM, map_one]
      exact ContinuousLinearMap.norm_id_le
    have hτM : τ * ‖M‖ < 1 - |a| := by
      have : τ * (2 * (‖M‖ + 1)) = 1 - |a| := div_mul_cancel₀ _ hden.ne'
      nlinarith [norm_nonneg M, hτpos]
    rw [hK]
    calc ‖a • (1 : Matrix n n ℝ) - τ • M‖
        ≤ ‖a • (1 : Matrix n n ℝ)‖ + ‖τ • M‖ := norm_sub_le _ _
      _ = |a| * ‖(1 : Matrix n n ℝ)‖ + τ * ‖M‖ := by
          rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_pos hτpos]
      _ ≤ |a| * 1 + τ * ‖M‖ := by
          have := mul_le_mul_of_nonneg_left h1 (abs_nonneg a)
          linarith
      _ < 1 := by linarith
  · intro k
    induction k with
    | zero => intro z; simp
    | succ k ih =>
      intro z
      have one : (1 : n → ℝ) ⬝ᵥ ((a • (1 : Matrix n n ℝ) - τ • vecMulVec w w) *ᵥ z)
          = a * (1 ⬝ᵥ z) := by
        rw [act, dotProduct_sub, dotProduct_smul, dotProduct_smul, dotProduct_smul, h1w]
        simp
      rw [pow_succ, ← mulVec_mulVec, ih, one, pow_succ, mul_assoc]
  · intro x
    have h2 : x ⬝ᵥ ((w ⬝ᵥ x) • w) = (w ⬝ᵥ x) ^ 2 := by
      rw [dotProduct_smul, smul_eq_mul, dotProduct_comm x w, sq]
    rw [act, dotProduct_sub, dotProduct_smul, dotProduct_smul, h2, smul_eq_mul, smul_eq_mul]
    nlinarith [sq_nonneg (w ⬝ᵥ x), hτpos]
  · rw [act, hw1]
    simp
  · have h0 : (1 : Matrix n n ℝ) i j = 0 := Matrix.one_apply_ne hij
    simp [w, vecMulVec_apply, h0, hij, hij.symm]

end CouplingLimits
