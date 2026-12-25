import Mathlib.GroupTheory.GroupAction.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic

/-!
The shift test as a randomization test over a finite group acting on a finite sample space.

`rank ℓ x` counts the group elements whose statistic is at least the observed one, so
`rank ℓ x / |G|` is the p-value that uses every shift.
-/

open Finset

namespace CouplingLimits

variable {G X : Type*} [Group G] [Fintype G] [MulAction G X]

/-- Number of group elements whose statistic is at least the observed one. -/
noncomputable def rank (ℓ : X → ℝ) (x : X) : ℕ :=
  (univ.filter fun g : G => ℓ x ≤ ℓ (g • x)).card

/-- At most `m` points can have at most `m` points at or above them. -/
theorem card_rank_le {α : Type*} [Fintype α] (f : α → ℝ) (m : ℕ) :
    (univ.filter fun h => (univ.filter fun g => f h ≤ f g).card ≤ m).card ≤ m := by
  classical
  set T := univ.filter fun h => (univ.filter fun g => f h ≤ f g).card ≤ m with hT
  rcases T.eq_empty_or_nonempty with h | h
  · simp [h]
  obtain ⟨h0, h0T, hmin⟩ := T.exists_min_image f h
  have hsub : T ⊆ univ.filter fun g => f h0 ≤ f g := fun g hg => by
    simpa using hmin g hg
  refine (card_le_card hsub).trans ?_
  rw [hT, mem_filter] at h0T
  exact h0T.2

theorem card_small_rank_le (ℓ : X → ℝ) (x : X) (m : ℕ) :
    (univ.filter fun h : G => rank (G := G) ℓ (h • x) ≤ m).card ≤ m := by
  classical
  have re : ∀ h : G, rank (G := G) ℓ (h • x)
      = (univ.filter fun g : G => ℓ (h • x) ≤ ℓ (g • x)).card := by
    intro h
    unfold rank
    refine card_bij (fun g _ => g * h) (fun g hg => ?_) (fun a _ b _ hab => mul_right_cancel hab)
      (fun b hb => ⟨b * h⁻¹, ?_, by simp⟩)
    · simpa [mul_smul] using hg
    · simpa [mul_smul] using hb
  simp_rw [re]
  exact card_rank_le (fun g : G => ℓ (g • x)) m

/-- **Theorem 4(a).** If the law `μ` is invariant under the group, then the probability that at most
`m` of the `|G|` shifted windows reach the observed statistic is at most `m / |G|`. -/
theorem size_le [Fintype X] (μ : X → ℝ) (hμ : ∀ x, 0 ≤ μ x) (h1 : ∑ x, μ x = 1)
    (hinv : ∀ (g : G) x, μ (g • x) = μ x) (ℓ : X → ℝ) (m : ℕ) :
    ∑ x ∈ univ.filter (fun x => rank (G := G) ℓ x ≤ m), μ x ≤ m / Fintype.card G := by
  classical
  have key : ∀ h : G, ∑ x ∈ univ.filter (fun x => rank (G := G) ℓ x ≤ m), μ x
      = ∑ x, if rank (G := G) ℓ (h • x) ≤ m then μ x else 0 := by
    intro h
    rw [sum_filter]
    refine Fintype.sum_equiv (MulAction.toPerm h).symm _ _ (fun x => ?_)
    simp [hinv]
  have hsum : (Fintype.card G : ℝ) * ∑ x ∈ univ.filter (fun x => rank (G := G) ℓ x ≤ m), μ x
      ≤ m := by
    rw [← card_univ, ← nsmul_eq_mul, ← sum_const, sum_congr rfl (fun h _ => key h), sum_comm]
    calc ∑ x, ∑ h : G, (if rank (G := G) ℓ (h • x) ≤ m then μ x else 0)
        = ∑ x, ((univ.filter fun h : G => rank (G := G) ℓ (h • x) ≤ m).card : ℝ) * μ x := by
          refine sum_congr rfl fun x _ => ?_
          rw [sum_ite, sum_const_zero, add_zero, sum_const, nsmul_eq_mul]
      _ ≤ ∑ x, (m : ℝ) * μ x := by
          refine sum_le_sum fun x _ => mul_le_mul_of_nonneg_right ?_ (hμ x)
          exact_mod_cast card_small_rank_le (G := G) ℓ x m
      _ = m := by rw [← mul_sum, h1, mul_one]
  have hG : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  rw [le_div_iff₀ hG, mul_comm]
  exact hsum

/-- **Theorem 4(b).** If no shifted window equals the window itself and the test with level
`1 / |G|` has size at most its level for every statistic, then the law is invariant. -/
theorem invariant_of_valid [Fintype X] (hfree : ∀ (g : G) (x : X), g • x = x → g = 1)
    (μ : X → ℝ) (h1 : ∑ x, μ x = 1)
    (hvalid : ∀ ℓ : X → ℝ,
      ∑ x ∈ univ.filter (fun x => rank (G := G) ℓ x ≤ 1), μ x ≤ 1 / Fintype.card G) :
    ∀ (g : G) (x : X), μ (g • x) = μ x := by
  classical
  let Q := MulAction.orbitRel.Quotient G X
  have : ∀ q : Q, ∃ x : X, (Quotient.mk'' x : Q) = q ∧ ∀ g : G, μ (g • x) ≤ μ x := by
    intro q
    obtain ⟨y, rfl⟩ := Quotient.exists_rep q
    obtain ⟨g0, -, hg0⟩ := (univ : Finset G).exists_max_image (fun g => μ (g • y)) univ_nonempty
    refine ⟨g0 • y, Quotient.sound (MulAction.mem_orbit y g0), fun g => ?_⟩
    rw [← mul_smul]
    exact hg0 _ (mem_univ _)
  choose r hr hmax using this
  have orb : ∀ (g : G) (q : Q), (Quotient.mk'' (g • r q) : Q) = q := fun g q =>
    (Quotient.sound (MulAction.mem_orbit (r q) g)).trans (hr q)
  have hbij : Function.Bijective (fun p : G × Q => p.1 • r p.2) := by
    constructor
    · rintro ⟨g, q⟩ ⟨g', q'⟩ h
      simp only at h
      have hq : q = q' := by
        have e := congrArg (fun z => (Quotient.mk'' z : Q)) h
        simp only [orb] at e
        exact e
      subst hq
      have h2 : (g'⁻¹ * g) • r q = r q := by rw [mul_smul, h, inv_smul_smul]
      have h3 := hfree _ _ h2
      rw [inv_mul_eq_one] at h3
      rw [h3]
    · intro x
      obtain ⟨g, hg⟩ := Quotient.exact (hr (Quotient.mk'' x : Q))
      refine ⟨(g⁻¹, Quotient.mk'' x), ?_⟩
      show g⁻¹ • r (Quotient.mk'' x) = x
      have hg' : g • x = r (Quotient.mk'' x) := hg
      rw [← hg', inv_smul_smul]
  have rinj : Function.Injective r := fun q q' h => by
    have := congrArg (fun z => (Quotient.mk'' z : Q)) h
    simpa [hr] using this
  set S : Finset X := univ.image r with hS
  have level : (univ.filter fun x => rank (G := G) (fun y => if y ∈ S then (1:ℝ) else 0) x ≤ 1)
      = S := by
    ext x
    rw [mem_filter]
    simp only [mem_univ, true_and]
    constructor
    · intro hx
      by_contra hxS
      have all : rank (G := G) (fun y => if y ∈ S then (1:ℝ) else 0) x = Fintype.card G := by
        unfold rank
        rw [← card_univ]
        congr 1
        refine filter_true_of_mem fun g _ => ?_
        simp only [hxS, if_false]
        split_ifs <;> norm_num
      rw [all] at hx
      apply hxS
      obtain ⟨⟨g, q⟩, hgq⟩ := hbij.2 x
      have hsub : Subsingleton G := Fintype.card_le_one_iff_subsingleton.mp hx
      have hg1 : g = 1 := Subsingleton.elim _ _
      simp only [hg1, one_smul] at hgq
      exact mem_image.mpr ⟨q, mem_univ _, hgq⟩
    · intro hx
      obtain ⟨q, -, rfl⟩ := mem_image.mp hx
      unfold rank
      refine card_le_one.mpr fun a ha b hb => ?_
      have fix : ∀ g : G, g ∈ (univ.filter fun g : G =>
          (if r q ∈ S then (1:ℝ) else 0) ≤ if g • r q ∈ S then (1:ℝ) else 0) → g = 1 := by
        intro g hg
        have hq : r q ∈ S := mem_image.mpr ⟨q, mem_univ _, rfl⟩
        rw [mem_filter] at hg
        have h4 := hg.2
        rw [if_pos hq] at h4
        by_cases hgS : g • r q ∈ S
        · obtain ⟨q', -, hq'⟩ := mem_image.mp hgS
          have : q' = q := by
            have e := congrArg (fun z => (Quotient.mk'' z : Q)) hq'
            simp only [hr, orb] at e
            exact e
          rw [this] at hq'
          exact hfree _ _ hq'.symm
        · rw [if_neg hgS] at h4
          exact absurd h4 (by norm_num)
      rw [fix a ha, fix b hb]
  have hsmall := hvalid (fun y => if y ∈ S then (1:ℝ) else 0)
  rw [level, hS, sum_image fun q _ q' _ h => rinj h] at hsmall
  have total : ∑ q : Q, ∑ g : G, μ (g • r q) = 1 := by
    rw [sum_comm, ← h1, ← Fintype.sum_prod_type']
    exact Fintype.sum_bijective _ hbij _ _ (fun _ => rfl)
  have bound : ∀ q : Q, ∑ g : G, μ (g • r q) ≤ ∑ _g : G, μ (r q) := fun q =>
    sum_le_sum fun g _ => hmax q g
  have hG : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  have upper : ∑ q : Q, ∑ _g : G, μ (r q) ≤ 1 := by
    simp only [sum_const, card_univ, nsmul_eq_mul]
    rw [← mul_sum]
    rw [le_div_iff₀ hG, mul_comm] at hsmall
    exact hsmall
  have eqall : ∀ q : Q, ∑ g : G, μ (g • r q) = ∑ _g : G, μ (r q) := by
    have hle : ∑ q : Q, ∑ _g : G, μ (r q) ≤ ∑ q : Q, ∑ g : G, μ (g • r q) := total ▸ upper
    intro q
    exact (sum_eq_sum_iff_of_le fun q _ => bound q).mp
      (le_antisymm (sum_le_sum fun q _ => bound q) hle) q (mem_univ _)
  have const : ∀ (q : Q) (g : G), μ (g • r q) = μ (r q) := fun q g =>
    (sum_eq_sum_iff_of_le fun g _ => hmax q g).mp (eqall q) g (mem_univ _)
  intro g x
  obtain ⟨⟨h, q⟩, hx⟩ := hbij.2 x
  simp only at hx
  rw [← hx, ← mul_smul, const, const]

end CouplingLimits
