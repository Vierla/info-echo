import MemoryEcho.MatrixCircuit

/-! Euclidean-norm forms of the checked quadratic storage inequalities. -/
open Matrix
noncomputable section
namespace MemoryEcho.MatrixCircuit
variable {n : Type*} [Fintype n] [DecidableEq n]

omit [DecidableEq n] in
theorem euclidean_norm_le_of_energy_le (u v : n → ℝ) (h : u ⬝ᵥ u ≤ v ⬝ᵥ v) :
    ‖WithLp.toLp 2 u‖ ≤ ‖WithLp.toLp 2 v‖ := by
  apply (sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
  simp only [EuclideanSpace.real_norm_sq_eq]
  simpa only [dotProduct, pow_two] using h

theorem kda_norm_nonexpansive (α : n → ℝ) {β : ℝ} {k : n → ℝ}
    (hk : k ⬝ᵥ k = 1) (hβ0 : 0 ≤ β) (hβ1 : β ≤ 1)
    (hα0 : ∀ i, 0 ≤ α i) (hα1 : ∀ i, α i ≤ 1) (x : n → ℝ) :
    ‖WithLp.toLp 2 (transition α β k *ᵥ x)‖ ≤ ‖WithLp.toLp 2 x‖ :=
  euclidean_norm_le_of_energy_le _ _ (transition_nonexpansive α hk hβ0 hβ1 hα0 hα1 x)

theorem kda_distance_nonexpansive (α : n → ℝ) {β : ℝ} {k : n → ℝ}
    (hk : k ⬝ᵥ k = 1) (hβ0 : 0 ≤ β) (hβ1 : β ≤ 1)
    (hα0 : ∀ i, 0 ≤ α i) (hα1 : ∀ i, α i ≤ 1) (v : ℝ) (x y : n → ℝ) :
    ‖WithLp.toLp 2 (kdaStep α β v k x - kdaStep α β v k y)‖
      ≤ ‖WithLp.toLp 2 (x - y)‖ :=
  euclidean_norm_le_of_energy_le _ _
    (kda_incremental_nonexpansive α hk hβ0 hβ1 hα0 hα1 v x y)

/-- DeltaNet is the no-leak specialization of the same-input KDA estimate. -/
theorem delta_distance_nonexpansive {β : ℝ} {k : n → ℝ}
    (hk : k ⬝ᵥ k = 1) (hβ0 : 0 ≤ β) (hβ1 : β ≤ 1) (v : ℝ) (x y : n → ℝ) :
    ‖WithLp.toLp 2 (deltaWrite β v k x - deltaWrite β v k y)‖
      ≤ ‖WithLp.toLp 2 (x - y)‖ := by
  simpa [kdaStep, Matrix.diagonal_one, Matrix.one_mulVec] using
    kda_distance_nonexpansive (fun _ : n => 1) hk hβ0 hβ1
      (fun _ => zero_le_one) (fun _ => le_rfl) v x y

theorem hebbian_distance_nonexpansive (α : n → ℝ)
    (hα0 : ∀ i, 0 ≤ α i) (hα1 : ∀ i, α i ≤ 1) (gain v : ℝ) (k x y : n → ℝ) :
    ‖WithLp.toLp 2 (hebbianStep α gain v k x - hebbianStep α gain v k y)‖
      ≤ ‖WithLp.toLp 2 (x - y)‖ :=
  euclidean_norm_le_of_energy_le _ _
    (hebbian_incremental_nonexpansive α hα0 hα1 gain v k x y)

end MemoryEcho.MatrixCircuit
