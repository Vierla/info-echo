import MemoryEcho.MatrixCircuit
import MemoryEcho.GatedCircuit

/-! Coordinate-level ideal RC realizations for delta and Hebbian writes. -/
noncomputable section
namespace MemoryEcho
namespace MatrixCircuit
variable {n : Type*} [Fintype n] [DecidableEq n]

omit [DecidableEq n] in
/-- The delta branch is an RC relaxation along the key, holding the complement.
β=1 is the explicitly modelled ideal reset endpoint, not a finite RC exponential. -/
theorem delta_rc_step {C dt β : ℝ} (hC : 0 < C) (hdt : 0 < dt)
    (hβ0 : 0 ≤ β) (hβ1 : β ≤ 1) (v : ℝ) (k x : n → ℝ) :
    deltaWrite β v k x = (x - (k ⬝ᵥ x) • k) +
      (switchedRetention C dt (1 - β) * (k ⬝ᵥ x) + (C * β * v) / C) • k := by
  rw [switchedRetention_eq hC hdt (by linarith) (by linarith), charge_voltage hC]
  exact delta_charge_sharing β v k x

/-- Each Hebbian channel decays, then receives the signed charge Cᵢ gain v kᵢ. -/
theorem hebbian_rc_step (C α : n → ℝ) {dt : ℝ} (hC : ∀ i, 0 < C i)
    (hdt : 0 < dt) (hα0 : ∀ i, 0 ≤ α i) (hα1 : ∀ i, α i ≤ 1)
    (gain v : ℝ) (k x : n → ℝ) (i : n) :
    switchedRetention (C i) dt (α i) * x i + (C i * (gain * v) * k i) / C i
      = hebbianStep α gain v k x i := by
  rw [switchedRetention_eq (hC i) hdt (hα0 i) (hα1 i), charge_voltage (hC i)]
  simp [hebbianStep, Matrix.mulVec_diagonal]

/-- Matrix-valued memory is a family of independent scalar-value columns. -/
theorem matrix_column_state_space {m : Type*} (α : n → ℝ) (β : ℝ)
    (k : n → ℝ) (v : m → ℝ) (S : Matrix n m ℝ) (j : m) :
    kdaStep α β (v j) k (fun i => S i j) =
      fun i => (transition α β k * S + β • Matrix.vecMulVec k v) i j := by
  rw [kda_state_space]
  ext i
  simp [Matrix.mul_apply, Matrix.mulVec, dotProduct, Matrix.vecMulVec, mul_comm, mul_left_comm]

end MatrixCircuit
end MemoryEcho
