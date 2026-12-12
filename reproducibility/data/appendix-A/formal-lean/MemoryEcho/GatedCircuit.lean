import MemoryEcho.Circuit
import MemoryEcho.GRU
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Analysis.Complex.Trigonometric

/-! Ideal switched circuits, including open-switch hold and ideal reset endpoints.
Gates/candidates are prescribed during each step. No assertion about their learned dynamics.
-/
open scoped BigOperators
noncomputable section
namespace MemoryEcho

/-- Retention 0 is ideal reset; 1 is an open switch; interior values use finite RC decay. -/
def switchedRetention (C dt f : ℝ) : ℝ :=
  if f = 0 then 0 else if f = 1 then 1 else
    Real.exp (-dt / (resistance C dt f * C))

theorem switchedRetention_eq {C dt f : ℝ} (hC : 0 < C) (hdt : 0 < dt)
    (hf0 : 0 ≤ f) (hf1 : f ≤ 1) : switchedRetention C dt f = f := by
  by_cases h0 : f = 0
  · simp [switchedRetention, h0]
  by_cases h1 : f = 1
  · simp [switchedRetention, h1]
  simpa [switchedRetention, h0, h1] using
    rc_decay_factor hC hdt (lt_of_le_of_ne hf0 (Ne.symm h0)) (lt_of_le_of_ne hf1 h1)

theorem lstm_circuit_step {C dt f : ℝ} (hC : 0 < C) (hdt : 0 < dt)
    (hf0 : 0 ≤ f) (hf1 : f ≤ 1) (c i g o : ℝ) :
    let voltage := switchedRetention C dt f * c + (C * i * g) / C
    voltage = f * c + i * g ∧ o * Real.tanh voltage = o * Real.tanh (f * c + i * g) := by
  dsimp
  rw [switchedRetention_eq hC hdt hf0 hf1, charge_voltage hC]
  exact ⟨rfl, rfl⟩

theorem gru_circuit_step {C dt z : ℝ} (hC : 0 < C) (hdt : 0 < dt)
    (hz0 : 0 ≤ z) (hz1 : z ≤ 1) (h candidate : ℝ) :
    switchedRetention C dt (1 - z) * h + (C * z * candidate) / C
      = gruStep z h candidate := by
  rw [switchedRetention_eq hC hdt (by linarith) (by linarith), charge_voltage hC]
  rfl

def gatedTrajectory (f u : ℕ → ℝ) (initial : ℝ) : ℕ → ℝ
  | 0 => initial
  | n + 1 => f n * gatedTrajectory f u initial n + u n

/-- Each write is multiplied by exactly the gates AFTER that write. -/
theorem gatedTrajectory_closed_form (f u : ℕ → ℝ) (initial : ℝ) (N : ℕ) :
    gatedTrajectory f u initial N =
      (∏ t ∈ Finset.range N, f t) * initial +
        ∑ j ∈ Finset.range N, u j * ∏ t ∈ Finset.Ico (j + 1) N, f t := by
  induction N with
  | zero => simp [gatedTrajectory]
  | succ N ih =>
    rw [gatedTrajectory, ih, Finset.prod_range_succ, Finset.sum_range_succ]
    have hsum : (∑ j ∈ Finset.range N,
        u j * ∏ t ∈ Finset.Ico (j + 1) (N + 1), f t) =
        (∑ j ∈ Finset.range N, u j * ∏ t ∈ Finset.Ico (j + 1) N, f t) * f N := by
      rw [Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro j hj
      rw [Finset.prod_Ico_succ_top (by simpa using Finset.mem_range.mp hj)]
      ring
    rw [hsum]
    simp only [Finset.Ico_self, Finset.prod_empty, mul_one]
    ring

/-- Time-varying gates AND candidates: weighted charge-sharing history. -/
theorem gru_varying_closed_form (z candidate : ℕ → ℝ) (initial : ℝ) (N : ℕ) :
    gatedTrajectory (fun t => 1 - z t) (fun t => z t * candidate t) initial N =
      (∏ t ∈ Finset.range N, (1 - z t)) * initial +
        ∑ j ∈ Finset.range N, (z j * candidate j) *
          ∏ t ∈ Finset.Ico (j + 1) N, (1 - z t) :=
  gatedTrajectory_closed_form _ _ _ _

/-- A fixed source voltage permits a product-only formula even with varying gates. -/
theorem gru_varying_fixed_candidate (z : ℕ → ℝ) (candidate initial : ℝ) (N : ℕ) :
    gatedTrajectory (fun t => 1 - z t) (fun t => z t * candidate) initial N =
      candidate + (∏ t ∈ Finset.range N, (1 - z t)) * (initial - candidate) := by
  induction N with
  | zero => simp [gatedTrajectory]
  | succ N ih =>
    rw [gatedTrajectory, ih, Finset.prod_range_succ]
    ring

end MemoryEcho
