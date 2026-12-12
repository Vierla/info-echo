import Mathlib.Analysis.Matrix.PosDef
import Mathlib.Algebra.Order.Star.Real
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NoncommRing
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Finite-dimensional scalar-value KDA columns. Unit keys mean kᵀk=1.
Passivity here concerns homogeneous storage and same-input state differences.
Matrix logarithms and physical resistor-only realizability are separate claims.
-/
open Matrix
open scoped BigOperators
noncomputable section
namespace MemoryEcho
namespace MatrixCircuit
variable {n : Type*} [Fintype n] [DecidableEq n]

def eraseMatrix (β : ℝ) (k : n → ℝ) : Matrix n n ℝ := 1 - β • vecMulVec k k
def transition (α : n → ℝ) (β : ℝ) (k : n → ℝ) : Matrix n n ℝ :=
  eraseMatrix β k * diagonal α
def sqrtDiagonal (α : n → ℝ) : Matrix n n ℝ := diagonal (fun i => Real.sqrt (α i))
def symmetricTransition (α : n → ℝ) (β : ℝ) (k : n → ℝ) : Matrix n n ℝ :=
  sqrtDiagonal α * eraseMatrix β k * sqrtDiagonal α
def erase (β : ℝ) (k x : n → ℝ) : n → ℝ := x - (β * (k ⬝ᵥ x)) • k
def deltaWrite (β v : ℝ) (k x : n → ℝ) : n → ℝ :=
  x + (β * (v - k ⬝ᵥ x)) • k
def hebbianStep (α : n → ℝ) (gain v : ℝ) (k x : n → ℝ) : n → ℝ :=
  diagonal α *ᵥ x + (gain * v) • k
def kdaStep (α : n → ℝ) (β v : ℝ) (k x : n → ℝ) : n → ℝ :=
  deltaWrite β v k (diagonal α *ᵥ x)

omit [DecidableEq n] in
theorem key_cauchy {k : n → ℝ} (hk : k ⬝ᵥ k = 1) (x : n → ℝ) :
    (k ⬝ᵥ x) ^ 2 ≤ x ⬝ᵥ x := by
  have h := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ k x
  have hc : (k ⬝ᵥ x) ^ 2 ≤ (k ⬝ᵥ k) * (x ⬝ᵥ x) := by
    simpa only [dotProduct, pow_two] using h
  simpa [hk] using hc

theorem eraseMatrix_mulVec (β : ℝ) (k x : n → ℝ) :
    eraseMatrix β k *ᵥ x = erase β k x := by
  unfold eraseMatrix erase
  rw [Matrix.sub_mulVec, Matrix.one_mulVec, Matrix.smul_mulVec, Matrix.vecMulVec_mulVec]
  ext i
  simp only [Pi.sub_apply, Pi.smul_apply, op_smul_eq_smul, smul_eq_mul]
  ring

omit [DecidableEq n] in
theorem erase_energy {k : n → ℝ} (hk : k ⬝ᵥ k = 1) (β : ℝ) (x : n → ℝ) :
    erase β k x ⬝ᵥ erase β k x = x ⬝ᵥ x - β * (2 - β) * (k ⬝ᵥ x) ^ 2 := by
  unfold erase
  simp only [sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul,
    smul_eq_mul, hk, dotProduct_comm x k]
  ring

omit [DecidableEq n] in
theorem erase_nonexpansive {k : n → ℝ} (hk : k ⬝ᵥ k = 1)
    {β : ℝ} (hβ0 : 0 ≤ β) (hβ1 : β ≤ 1) (x : n → ℝ) :
    erase β k x ⬝ᵥ erase β k x ≤ x ⬝ᵥ x := by
  rw [erase_energy hk]
  have h := mul_nonneg (mul_nonneg hβ0 (by linarith : 0 ≤ 2 - β))
    (sq_nonneg (k ⬝ᵥ x))
  linarith

theorem eraseMatrix_psd {k : n → ℝ} (hk : k ⬝ᵥ k = 1)
    {β : ℝ} (_hβ0 : 0 ≤ β) (hβ1 : β ≤ 1) : (eraseMatrix β k).PosSemidef := by
  have hp : (vecMulVec k k).PosSemidef := by
    simpa using Matrix.posSemidef_vecMulVec_self_star k
  refine Matrix.PosSemidef.of_dotProduct_mulVec_nonneg
    (Matrix.isHermitian_one.sub (hp.isHermitian.smul (by simp [IsSelfAdjoint]))) ?_
  intro x
  rw [eraseMatrix_mulVec]
  simp only [erase, star_trivial, dotProduct_sub, dotProduct_smul, smul_eq_mul]
  have hc := key_cauchy hk x
  have hβ := mul_nonneg (sub_nonneg.mpr hβ1) (sq_nonneg (k ⬝ᵥ x))
  rw [dotProduct_comm x k]
  nlinarith

theorem diagonal_nonexpansive (α x : n → ℝ) (hα0 : ∀ i, 0 ≤ α i)
    (hα1 : ∀ i, α i ≤ 1) :
    (diagonal α *ᵥ x) ⬝ᵥ (diagonal α *ᵥ x) ≤ x ⬝ᵥ x := by
  simp only [dotProduct, Matrix.mulVec_diagonal]
  apply Finset.sum_le_sum
  intro i _
  have hs : (α i) ^ 2 ≤ 1 := by
    nlinarith [mul_nonneg (hα0 i) (sub_nonneg.mpr (hα1 i))]
  nlinarith [mul_nonneg (sub_nonneg.mpr hs) (sq_nonneg (x i))]

theorem transition_nonexpansive (α : n → ℝ) {β : ℝ} {k : n → ℝ}
    (hk : k ⬝ᵥ k = 1) (hβ0 : 0 ≤ β) (hβ1 : β ≤ 1)
    (hα0 : ∀ i, 0 ≤ α i) (hα1 : ∀ i, α i ≤ 1) (x : n → ℝ) :
    (transition α β k *ᵥ x) ⬝ᵥ (transition α β k *ᵥ x) ≤ x ⬝ᵥ x := by
  simp only [transition, ← Matrix.mulVec_mulVec, eraseMatrix_mulVec]
  exact (erase_nonexpansive hk hβ0 hβ1 _).trans (diagonal_nonexpansive α x hα0 hα1)

theorem delta_state_space (β v : ℝ) (k x : n → ℝ) :
    deltaWrite β v k x = eraseMatrix β k *ᵥ x + (β * v) • k := by
  rw [eraseMatrix_mulVec]
  ext i
  simp only [deltaWrite, erase, Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  ring

theorem kda_state_space (α : n → ℝ) (β v : ℝ) (k x : n → ℝ) :
    kdaStep α β v k x = transition α β k *ᵥ x + (β * v) • k := by
  rw [kdaStep, delta_state_space, transition, Matrix.mulVec_mulVec]

omit [DecidableEq n] in
/-- For a unit key, only its component relaxes toward v; the complement is held. -/
theorem delta_charge_sharing (β v : ℝ) (k x : n → ℝ) :
    deltaWrite β v k x = (x - (k ⬝ᵥ x) • k) +
      ((1 - β) * (k ⬝ᵥ x) + β * v) • k := by
  ext i
  simp only [deltaWrite, Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  ring

omit [DecidableEq n] in
theorem delta_error_after {k : n → ℝ} (hk : k ⬝ᵥ k = 1) (β v : ℝ) (x : n → ℝ) :
    v - k ⬝ᵥ deltaWrite β v k x = (1 - β) * (v - k ⬝ᵥ x) := by
  simp only [deltaWrite, dotProduct_add, dotProduct_smul, smul_eq_mul, hk]
  ring

theorem kda_incremental_nonexpansive (α : n → ℝ) {β : ℝ} {k : n → ℝ}
    (hk : k ⬝ᵥ k = 1) (hβ0 : 0 ≤ β) (hβ1 : β ≤ 1)
    (hα0 : ∀ i, 0 ≤ α i) (hα1 : ∀ i, α i ≤ 1) (v : ℝ) (x y : n → ℝ) :
    let d := kdaStep α β v k x - kdaStep α β v k y
    d ⬝ᵥ d ≤ (x - y) ⬝ᵥ (x - y) := by
  have hd : kdaStep α β v k x - kdaStep α β v k y = transition α β k *ᵥ (x - y) := by
    rw [kda_state_space, kda_state_space, Matrix.mulVec_sub]
    abel
  dsimp
  rw [hd]
  exact transition_nonexpansive α hk hβ0 hβ1 hα0 hα1 _

theorem hebbian_incremental_nonexpansive (α : n → ℝ)
    (hα0 : ∀ i, 0 ≤ α i) (hα1 : ∀ i, α i ≤ 1) (gain v : ℝ) (k x y : n → ℝ) :
    let d := hebbianStep α gain v k x - hebbianStep α gain v k y
    d ⬝ᵥ d ≤ (x - y) ⬝ᵥ (x - y) := by
  have hd : hebbianStep α gain v k x - hebbianStep α gain v k y = diagonal α *ᵥ (x - y) := by
    unfold hebbianStep
    rw [Matrix.mulVec_sub]
    abel
  dsimp
  rw [hd]
  exact diagonal_nonexpansive α (x - y) hα0 hα1

theorem sqrtDiagonal_sq (α : n → ℝ) (hα : ∀ i, 0 ≤ α i) :
    sqrtDiagonal α * sqrtDiagonal α = diagonal α := by
  simp only [sqrtDiagonal, diagonal_mul_diagonal]
  congr 1
  funext i
  exact Real.mul_self_sqrt (hα i)

def sqrtUnit (α : n → ℝ) (hα : ∀ i, 0 < α i) : (Matrix n n ℝ)ˣ where
  val := sqrtDiagonal α
  inv := diagonal (fun i => (Real.sqrt (α i))⁻¹)
  val_inv := by
    simp only [sqrtDiagonal, diagonal_mul_diagonal]
    convert Matrix.diagonal_one using 1
    congr 1
    funext i
    exact mul_inv_cancel₀ (ne_of_gt (Real.sqrt_pos.mpr (hα i)))
  inv_val := by
    simp only [sqrtDiagonal, diagonal_mul_diagonal]
    convert Matrix.diagonal_one using 1
    congr 1
    funext i
    exact inv_mul_cancel₀ (ne_of_gt (Real.sqrt_pos.mpr (hα i)))

/-- The explicit diagonal-square-root similarity, valid also at β=1. -/
theorem kda_similarity (α : n → ℝ) (hα : ∀ i, 0 < α i) (β : ℝ) (k : n → ℝ) :
    transition α β k = (↑(sqrtUnit α hα)⁻¹ : Matrix n n ℝ) *
      symmetricTransition α β k * (↑(sqrtUnit α hα) : Matrix n n ℝ) := by
  have hinv : (↑(sqrtUnit α hα)⁻¹ : Matrix n n ℝ) * sqrtDiagonal α = 1 :=
    (sqrtUnit α hα).inv_val
  change eraseMatrix β k * diagonal α = _
  change _ = (↑(sqrtUnit α hα)⁻¹ : Matrix n n ℝ) *
    (sqrtDiagonal α * eraseMatrix β k * sqrtDiagonal α) * sqrtDiagonal α
  calc
    _ = ((↑(sqrtUnit α hα)⁻¹ : Matrix n n ℝ) * sqrtDiagonal α) *
        eraseMatrix β k * (sqrtDiagonal α * sqrtDiagonal α) := by
          rw [hinv, one_mul, sqrtDiagonal_sq α (fun i => (hα i).le)]
    _ = _ := by noncomm_ring

theorem symmetricTransition_psd (α : n → ℝ) {β : ℝ} {k : n → ℝ}
    (hk : k ⬝ᵥ k = 1) (hβ0 : 0 ≤ β) (hβ1 : β ≤ 1) :
    (symmetricTransition α β k).PosSemidef := by
  have h := (eraseMatrix_psd hk hβ0 hβ1).conjTranspose_mul_mul_same (sqrtDiagonal α)
  simpa [sqrtDiagonal, symmetricTransition] using h

theorem one_sub_symmetricTransition_psd (α : n → ℝ) {β : ℝ} {k : n → ℝ}
    (hα0 : ∀ i, 0 ≤ α i) (hα1 : ∀ i, α i ≤ 1) (hβ0 : 0 ≤ β) :
    (1 - symmetricTransition α β k).PosSemidef := by
  have hd : (1 - diagonal α).PosSemidef := by
    have hh := Matrix.PosSemidef.diagonal (fun i => sub_nonneg.mpr (hα1 i))
    convert hh using 1
    ext i j
    by_cases hij : i = j <;> simp [hij]
  have hp : (β • vecMulVec k k).PosSemidef := by
    have h : (vecMulVec k k).PosSemidef := by
      simpa using Matrix.posSemidef_vecMulVec_self_star k
    exact h.smul hβ0
  have hh := hd.add (hp.conjTranspose_mul_mul_same (sqrtDiagonal α))
  have hsq := sqrtDiagonal_sq α hα0
  convert hh using 1
  simp only [symmetricTransition, sqrtDiagonal, diagonal_conjTranspose, star_trivial,
    eraseMatrix]
  have hs : diagonal (fun i => Real.sqrt (α i)) * diagonal (fun i => Real.sqrt (α i)) =
      diagonal α := hsq
  noncomm_ring [hs]

/-- A PSD symmetric contraction has its entire real spectrum in [0,1]. -/
theorem spectrum_subset_unit_interval {M : Matrix n n ℝ}
    (hM : M.PosSemidef) (hI : (1 - M).PosSemidef) :
    spectrum ℝ M ⊆ Set.Icc (0 : ℝ) 1 := by
  intro lam hlam
  rw [hM.isHermitian.spectrum_real_eq_range_eigenvalues] at hlam
  obtain ⟨i, rfl⟩ := hlam
  refine ⟨hM.eigenvalues_nonneg i, ?_⟩
  let v : n → ℝ := hM.isHermitian.eigenvectorBasis i
  have hnorm : v ⬝ᵥ v = 1 := by
    calc
      v ⬝ᵥ v = ‖hM.isHermitian.eigenvectorBasis i‖ ^ 2 := by
        rw [EuclideanSpace.real_norm_sq_eq]
        simp only [dotProduct, pow_two, v]
      _ = 1 := by rw [hM.isHermitian.eigenvectorBasis.orthonormal.1 i, one_pow]
  have he : hM.isHermitian.eigenvalues i = v ⬝ᵥ (M *ᵥ v) := by
    simpa [v] using hM.isHermitian.eigenvalues_eq i
  have h := hI.dotProduct_mulVec_nonneg v
  simp only [star_trivial, Matrix.sub_mulVec, Matrix.one_mulVec, dotProduct_sub,
    hnorm, ← he] at h
  linarith

theorem kda_spectrum (α : n → ℝ) {β : ℝ} {k : n → ℝ}
    (hα0 : ∀ i, 0 < α i) (hα1 : ∀ i, α i ≤ 1)
    (hk : k ⬝ᵥ k = 1) (hβ0 : 0 ≤ β) (hβ1 : β ≤ 1) :
    (symmetricTransition α β k).IsHermitian ∧
      spectrum ℝ (transition α β k) ⊆ Set.Icc (0 : ℝ) 1 := by
  have hp := symmetricTransition_psd α hk hβ0 hβ1
  refine ⟨hp.isHermitian, ?_⟩
  rw [kda_similarity α hα0 β k, spectrum.units_conjugate']
  exact spectrum_subset_unit_interval hp
    (one_sub_symmetricTransition_psd α (fun i => (hα0 i).le) hα1 hβ0)

end MatrixCircuit
end MemoryEcho
