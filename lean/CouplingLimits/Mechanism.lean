import Mathlib.Data.Matrix.Mul
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Tactic

/-!
The mechanism statistic for one common factor.

With loadings `b` and `μ > 0` solving `∑ bᵢ² / (μ + bᵢ²) = 1`, the numbers
`pᵢ = bᵢ² / (μ + bᵢ²)` form a probability vector, the diagonal of the operator is an increasing
affine function of `x = p / (1 - p)`, and the squared leading eigenvector is proportional to
`y = p (1 - p)`. So `ρ = Corr(x, y)`.

`cross x y` is the sum over ordered pairs of `(xᵢ - xⱼ)(yᵢ - yⱼ)`, which is `2N²` times the
covariance.
-/

open Finset Matrix

namespace CouplingLimits

variable {n : Type*} [Fintype n]

def cross (x y : n → ℝ) : ℝ := ∑ i, ∑ j, (x i - x j) * (y i - y j)

/-- The leading eigenvector of `b bᵀ - diag(b²)`. -/
theorem eigenvector [DecidableEq n] (b : n → ℝ) (μ : ℝ) (hμ : 0 < μ)
    (hsec : ∑ i, b i ^ 2 / (μ + b i ^ 2) = 1) :
    (vecMulVec b b - diagonal fun i => b i ^ 2) *ᵥ (fun i => b i / (μ + b i ^ 2))
      = μ • fun i => b i / (μ + b i ^ 2) := by
  funext i
  have hpos : ∀ j, 0 < μ + b j ^ 2 := fun j => by positivity
  have hdot : b ⬝ᵥ (fun j => b j / (μ + b j ^ 2)) = 1 := by
    rw [dotProduct, ← hsec]
    refine sum_congr rfl fun j _ => ?_
    ring
  rw [sub_mulVec, Pi.sub_apply, vecMulVec_mulVec, hdot, mulVec_diagonal]
  simp only [op_smul_eq_smul, one_smul, Pi.smul_apply, smul_eq_mul]
  field_simp [(hpos i).ne']
  ring

/-- No share `pᵢ` exceeds the largest share of one stock in the squared loadings. -/
theorem share_le (b : n → ℝ) (μ : ℝ) (hμ : 0 < μ) (hsec : ∑ i, b i ^ 2 / (μ + b i ^ 2) = 1)
    (k : n) (hk : ∀ j, b j ^ 2 ≤ b k ^ 2) :
    b k ^ 2 / (μ + b k ^ 2) ≤ b k ^ 2 / ∑ j, b j ^ 2 := by
  have hden : 0 < μ + b k ^ 2 := by positivity
  have h : (∑ j, b j ^ 2) / (μ + b k ^ 2) ≤ 1 := by
    rw [sum_div, ← hsec]
    refine sum_le_sum fun j _ => ?_
    exact div_le_div_of_nonneg_left (sq_nonneg _) (by positivity) (by linarith [hk j])
  rw [div_le_one hden] at h
  have hne : 0 < ∑ j, b j ^ 2 := by
    by_contra hc
    have hz : ∑ j, b j ^ 2 = 0 := le_antisymm (not_lt.mp hc) (sum_nonneg fun j _ => sq_nonneg _)
    have : ∀ j, b j ^ 2 = 0 := fun j =>
      (sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg _).mp hz j (mem_univ _)
    simp [this] at hsec
  exact div_le_div_of_nonneg_left (sq_nonneg _) hne h

/-- The two differences have a common factor. -/
theorem diff_x (s t : ℝ) (hs : s < 1) (ht : t < 1) :
    s / (1 - s) - t / (1 - t) = (s - t) / ((1 - s) * (1 - t)) := by
  have h1 : (1 - s) ≠ 0 := by linarith
  have h2 : (1 - t) ≠ 0 := by linarith
  field_simp
  ring

theorem diff_y (s t : ℝ) (hs : s < 1) (ht : t < 1) :
    s * (1 - s) - t * (1 - t)
      = (s / (1 - s) - t / (1 - t)) * ((1 - s - t) * ((1 - s) * (1 - t))) := by
  have h1 : (1 - s) ≠ 0 := by linarith
  have h2 : (1 - t) ≠ 0 := by linarith
  rw [diff_x s t hs ht]
  field_simp
  ring

variable (p : n → ℝ)

theorem pair_nonneg [DecidableEq n] (h0 : ∀ i, 0 ≤ p i) (h1 : ∀ i, p i < 1) (hsum : ∑ i, p i = 1)
    (i j : n) :
    0 ≤ (p i / (1 - p i) - p j / (1 - p j)) * (p i * (1 - p i) - p j * (1 - p j)) := by
  rcases eq_or_ne i j with rfl | hij
  · simp
  have hle : p i + p j ≤ 1 := by
    rw [← hsum, ← sum_pair (f := p) hij]
    exact sum_le_sum_of_subset_of_nonneg (subset_univ _) fun k _ _ => h0 k
  rw [diff_y _ _ (h1 i) (h1 j)]
  have h3 : 0 ≤ (1 - p i - p j) * ((1 - p i) * (1 - p j)) := by
    have := h1 i
    have := h1 j
    exact mul_nonneg (by linarith) (mul_nonneg (by linarith) (by linarith))
  have e : ∀ u m : ℝ, u * (u * m) = u ^ 2 * m := fun u m => by ring
  rw [e]
  exact mul_nonneg (sq_nonneg _) h3

/-- **Theorem 5(a).** With three or more stocks and shares that are not all equal, the covariance of
the diagonal and the squared eigenvector is positive, whatever the loadings. -/
theorem cross_pos [DecidableEq n] (h0 : ∀ i, 0 ≤ p i) (h1 : ∀ i, p i < 1) (hsum : ∑ i, p i = 1)
    (i j k : n) (hij : i ≠ j) (hik : i ≠ k) (hjk : j ≠ k) (hne : p i ≠ p j) :
    0 < cross (fun i => p i / (1 - p i)) (fun i => p i * (1 - p i)) := by
  have strict : ∀ a b : n, p a ≠ p b → p a + p b < 1 →
      0 < cross (fun i => p i / (1 - p i)) (fun i => p i * (1 - p i)) := by
    intro a b hab hlt
    have term : 0 < (p a / (1 - p a) - p b / (1 - p b)) * (p a * (1 - p a) - p b * (1 - p b)) := by
      rw [diff_y _ _ (h1 a) (h1 b)]
      have hx : p a / (1 - p a) - p b / (1 - p b) ≠ 0 := by
        rw [diff_x _ _ (h1 a) (h1 b)]
        have := h1 a
        have := h1 b
        exact div_ne_zero (sub_ne_zero.mpr hab)
          (mul_ne_zero (by linarith) (by linarith))
      have h3 : 0 < (1 - p a - p b) * ((1 - p a) * (1 - p b)) := by
        have := h1 a
        have := h1 b
        exact mul_pos (by linarith) (mul_pos (by linarith) (by linarith))
      have e : ∀ u m : ℝ, u * (u * m) = u ^ 2 * m := fun u m => by ring
      rw [e]
      exact mul_pos (pow_two_pos_of_ne_zero hx) h3
    unfold cross
    refine sum_pos' (fun i _ => sum_nonneg fun j _ => pair_nonneg p h0 h1 hsum i j)
      ⟨a, mem_univ _, ?_⟩
    exact sum_pos' (fun j _ => pair_nonneg p h0 h1 hsum a j) ⟨b, mem_univ _, term⟩
  have three : p i + p j + p k ≤ 1 := by
    have : p i + p j + p k = ∑ t ∈ ({i, j, k} : Finset n), p t := by
      rw [sum_insert (by simp [hij, hik]), sum_pair hjk, add_assoc]
    rw [this, ← hsum]
    exact sum_le_sum_of_subset_of_nonneg (subset_univ _) fun t _ _ => h0 t
  rcases lt_or_ge (p i + p j) 1 with h | h
  · exact strict i j hne h
  have hk0 : p k = 0 := le_antisymm (by linarith) (h0 k)
  rcases eq_or_ne (p i) 0 with hi | hi
  · have hj1 : p j < 1 := h1 j
    exact absurd h (by rw [hi, zero_add]; exact not_le.mpr hj1)
  · refine strict i k (by rw [hk0]; exact hi) ?_
    rw [hk0, add_zero]
    exact h1 i

/-- **Theorem 5(b).** If no share exceeds `β < 1/2`, the squared correlation is at least
`4a / (1+a)²` with `a = (1 - 2β)(1 - β)²`. -/
theorem bound (h0 : ∀ i, 0 ≤ p i) (β : ℝ) (hβ : ∀ i, p i ≤ β) (hβ2 : β < 1 / 2) :
    4 * ((1 - 2 * β) * (1 - β) ^ 2) / (1 + (1 - 2 * β) * (1 - β) ^ 2) ^ 2
        * (cross (fun i => p i / (1 - p i)) (fun i => p i / (1 - p i))
          * cross (fun i => p i * (1 - p i)) (fun i => p i * (1 - p i)))
      ≤ cross (fun i => p i / (1 - p i)) (fun i => p i * (1 - p i)) ^ 2 := by
  set a : ℝ := (1 - 2 * β) * (1 - β) ^ 2 with ha
  set x : n → ℝ := fun i => p i / (1 - p i) with hx
  set y : n → ℝ := fun i => p i * (1 - p i) with hy
  have h1 : ∀ i, p i < 1 := fun i => by linarith [hβ i]
  have ha0 : 0 ≤ a := mul_nonneg (by linarith) (sq_nonneg _)
  have pair : ∀ i j, (y i - y j) ^ 2 - (1 + a) * ((x i - x j) * (y i - y j))
      + a * (x i - x j) ^ 2 ≤ 0 := by
    intro i j
    have e : y i - y j = (x i - x j) * ((1 - p i - p j) * ((1 - p i) * (1 - p j))) :=
      diff_y _ _ (h1 i) (h1 j)
    set m := (1 - p i - p j) * ((1 - p i) * (1 - p j)) with hm
    have hi := hβ i
    have hj := hβ j
    have hβ0 : 0 ≤ 1 - 2 * β := by linarith
    have hml : a ≤ m := by
      rw [ha, hm, sq]
      refine mul_le_mul (by linarith) ?_ (mul_nonneg (by linarith) (by linarith)) (by linarith)
      exact mul_le_mul (by linarith) (by linarith) (by linarith) (by linarith)
    have hmu : m ≤ 1 := by
      have h01 : (1 - p i) * (1 - p j) ≤ 1 := by
        have := h0 i
        have := h0 j
        nlinarith
      have h02 : 0 ≤ (1 - p i) * (1 - p j) := mul_nonneg (by linarith) (by linarith)
      have h03 : 1 - p i - p j ≤ 1 := by
        have := h0 i
        have := h0 j
        linarith
      have h04 : 0 ≤ 1 - p i - p j := by linarith
      rw [hm]
      exact mul_le_one₀ h03 h02 h01
    have : (y i - y j) ^ 2 - (1 + a) * ((x i - x j) * (y i - y j)) + a * (x i - x j) ^ 2
        = (x i - x j) ^ 2 * ((m - a) * (m - 1)) := by
      rw [e]
      ring
    rw [this]
    exact mul_nonpos_of_nonneg_of_nonpos (sq_nonneg _)
      (mul_nonpos_of_nonneg_of_nonpos (by linarith) (by linarith))
  have summed : cross y y - (1 + a) * cross x y + a * cross x x ≤ 0 := by
    have : cross y y - (1 + a) * cross x y + a * cross x x
        = ∑ i, ∑ j, ((y i - y j) ^ 2 - (1 + a) * ((x i - x j) * (y i - y j))
          + a * (x i - x j) ^ 2) := by
      unfold cross
      simp only [sum_add_distrib, sum_sub_distrib, mul_sum, sq]
    rw [this]
    exact sum_nonpos fun i _ => sum_nonpos fun j _ => pair i j
  have hxx : 0 ≤ cross x x :=
    sum_nonneg fun i _ => sum_nonneg fun j _ => mul_self_nonneg _
  have hyy : 0 ≤ cross y y :=
    sum_nonneg fun i _ => sum_nonneg fun j _ => mul_self_nonneg _
  have h2 : cross y y + a * cross x x ≤ (1 + a) * cross x y := by linarith
  have h3 : 0 ≤ cross y y + a * cross x x := add_nonneg hyy (mul_nonneg ha0 hxx)
  have h4 : (cross y y + a * cross x x) ^ 2 ≤ ((1 + a) * cross x y) ^ 2 :=
    pow_le_pow_left₀ h3 h2 2
  have h5 : 4 * a * (cross x x * cross y y) ≤ ((1 + a) * cross x y) ^ 2 :=
    le_trans (by nlinarith [sq_nonneg (cross y y - a * cross x x)]) h4
  have hpos : (0:ℝ) < (1 + a) ^ 2 := by positivity
  rw [div_mul_eq_mul_div, div_le_iff₀ hpos]
  linarith [h5, show ((1 + a) * cross x y) ^ 2 = cross x y ^ 2 * (1 + a) ^ 2 by ring]

/-- The pairwise sum is `2 (N ∑ x y - (∑ x)(∑ y))`. -/
theorem cross_eq (x y : n → ℝ) :
    cross x y = 2 * (Fintype.card n * ∑ i, x i * y i - (∑ i, x i) * ∑ i, y i) := by
  unfold cross
  have e : ∀ i j, (x i - x j) * (y i - y j) = x i * y i - x i * y j - x j * y i + x j * y j :=
    fun i j => by ring
  simp only [e, sum_add_distrib, sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul,
    ← mul_sum, ← sum_mul]
  ring

/-- **Theorem 5(c), the attaining family.** Loadings `(B, 1, 0, …, 0)` give `x = (B, 1/B, 0, …)` and
`y` proportional to `(1, 1, 0, …)`; with `u = B + 1/B` the squared correlation is
`(N-2) u² / (2 ((N-1) u² - 2N))`. -/
theorem spike_value [DecidableEq n] (i0 i1 : n) (h01 : i0 ≠ i1) (B : ℝ) (hB : 0 < B) (w : ℝ) :
    let x : n → ℝ := Pi.single i0 B + Pi.single i1 B⁻¹
    let y : n → ℝ := Pi.single i0 w + Pi.single i1 w
    let N : ℝ := Fintype.card n
    let u := B + B⁻¹
    cross x y ^ 2 * (2 * ((N - 1) * u ^ 2 - 2 * N))
      = (N - 2) * u ^ 2 * (cross x x * cross y y) := by
  intro x y N u
  have sx : ∑ i, x i = B + B⁻¹ := by
    simp [x, sum_add_distrib]
  have sy : ∑ i, y i = w + w := by
    simp [y, sum_add_distrib]
  have val0 : x i0 = B ∧ y i0 = w := by simp [x, y, h01]
  have val1 : x i1 = B⁻¹ ∧ y i1 = w := by simp [x, y, h01.symm]
  have other : ∀ i, i ≠ i0 → i ≠ i1 → x i = 0 ∧ y i = 0 := by
    intro i h0 h1
    simp [x, y, h0, h1]
  have two : ∀ f : n → ℝ, (∀ i, i ≠ i0 → i ≠ i1 → f i = 0) → ∑ i, f i = f i0 + f i1 := by
    intro f hf
    rw [← sum_pair h01]
    refine (sum_subset (subset_univ _) fun i _ hi => ?_).symm
    simp only [mem_insert, mem_singleton, not_or] at hi
    exact hf i hi.1 hi.2
  have sxy : ∑ i, x i * y i = B * w + B⁻¹ * w := by
    rw [two _ fun i h0 h1 => by rw [(other i h0 h1).1, zero_mul]]
    rw [val0.1, val0.2, val1.1, val1.2]
  have sxx : ∑ i, x i * x i = B ^ 2 + B⁻¹ ^ 2 := by
    rw [two _ fun i h0 h1 => by rw [(other i h0 h1).1, zero_mul]]
    rw [val0.1, val1.1, sq, sq]
  have syy : ∑ i, y i * y i = w ^ 2 + w ^ 2 := by
    rw [two _ fun i h0 h1 => by rw [(other i h0 h1).2, zero_mul]]
    rw [val0.2, val1.2, sq]
  have hu : B ^ 2 + B⁻¹ ^ 2 = u ^ 2 - 2 := by
    simp only [u]
    field_simp
    ring
  rw [cross_eq, cross_eq, cross_eq, sx, sy, sxy, sxx, syy, hu]
  have : B * w + B⁻¹ * w = u * w := by simp only [u]; ring
  rw [this]
  change (2 * (N * (u * w) - u * (w + w))) ^ 2 * (2 * ((N - 1) * u ^ 2 - 2 * N))
    = (N - 2) * u ^ 2 * (2 * (N * (u ^ 2 - 2) - u * u) * (2 * (N * (w ^ 2 + w ^ 2) - (w + w) * (w + w))))
  ring

/-- The value of the family tends to `(N-2) / (2 (N-1))`, so no larger lower bound for the squared
correlation holds for every one-factor model. -/
theorem spike_limit (N : ℝ) (hN : 1 < N) :
    Filter.Tendsto (fun u : ℝ => (N - 2) * u ^ 2 / (2 * ((N - 1) * u ^ 2 - 2 * N)))
      Filter.atTop (nhds ((N - 2) / (2 * (N - 1)))) := by
  have h : Filter.Tendsto (fun u : ℝ => (N - 2) / (2 * ((N - 1) - 2 * N * (u⁻¹) ^ 2)))
      Filter.atTop (nhds ((N - 2) / (2 * ((N - 1) - 2 * N * 0 ^ 2)))) := by
    refine Filter.Tendsto.div tendsto_const_nhds ?_ ?_
    · exact (tendsto_const_nhds.sub ((tendsto_inv_atTop_zero.pow 2).const_mul _)).const_mul _
    · have : (0:ℝ) < N - 1 := by linarith
      simp
      linarith
  have e : (N - 2) / (2 * ((N - 1) - 2 * N * 0 ^ 2)) = (N - 2) / (2 * (N - 1)) := by
    norm_num
  rw [e] at h
  refine h.congr' ?_
  filter_upwards [Filter.eventually_gt_atTop 0] with u hu
  have hu2 : u ^ 2 ≠ 0 := pow_ne_zero 2 hu.ne'
  rw [inv_pow]
  have : (N - 1) - 2 * N * (u ^ 2)⁻¹ = ((N - 1) * u ^ 2 - 2 * N) / u ^ 2 := by
    field_simp
  rw [this, mul_div_assoc', div_div_eq_mul_div]

end CouplingLimits
