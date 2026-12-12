import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
Tier 1: scalar, ideal, switched RC identities.
Build and axiom-audit status for every theorem is recorded in README.md.
The exponential discharge law is the model here; solving its ODE is outside this file.
Gates are held fixed during discharge, followed by instantaneous charge injection.
-/

noncomputable section

namespace MemoryEcho

/-- Resistance chosen to implement retention `f` over duration `dt`. -/
def resistance (C dt f : ℝ) : ℝ := -dt / (C * Real.log f)

/-- Time constant in units of one write interval. Used only for `0 < f < 1`. -/
def timeConstant (f : ℝ) : ℝ := -1 / Real.log f

/-- LSTM-CIRCUIT §1: the chosen ideal leak resistance is positive. -/
theorem resistance_pos {C dt f : ℝ} (hC : 0 < C) (hdt : 0 < dt)
    (hf0 : 0 < f) (hf1 : f < 1) : 0 < resistance C dt f := by
  unfold resistance
  exact div_pos_of_neg_of_neg (by linarith)
    (mul_neg_of_pos_of_neg hC (Real.log_neg hf0 hf1))

/-- LSTM-CIRCUIT §1: `exp (−dt / (R C)) = f` for the specified `R`. -/
theorem rc_decay_factor {C dt f : ℝ} (hC : 0 < C) (hdt : 0 < dt)
    (hf0 : 0 < f) (hf1 : f < 1) :
    Real.exp (-dt / (resistance C dt f * C)) = f := by
  have hlog : Real.log f ≠ 0 := ne_of_lt (Real.log_neg hf0 hf1)
  have hexponent : -dt / (resistance C dt f * C) = Real.log f := by
    unfold resistance
    field_simp [ne_of_gt hC, ne_of_gt hdt, hlog]
  rw [hexponent, Real.exp_log hf0]

/-- LSTM-CIRCUIT §1: `ΔQ = C i g` gives `ΔV = ΔQ / C = i g`. -/
theorem charge_voltage {C : ℝ} (hC : 0 < C) (i g : ℝ) :
    (C * i * g) / C = i * g := by
  field_simp [ne_of_gt hC]

/-- LSTM-CIRCUIT §1, §6 Tier 1: decay first, then inject; no loading readout. -/
theorem switched_rc_step {C dt f : ℝ} (hC : 0 < C) (hdt : 0 < dt)
    (hf0 : 0 < f) (hf1 : f < 1) (c i g : ℝ) :
    Real.exp (-dt / (resistance C dt f * C)) * c + (C * i * g) / C
      = f * c + i * g := by
  rw [rc_decay_factor hC hdt hf0 hf1, charge_voltage hC]

/-- FORMAL §7.1: a retention strictly between zero and one gives positive `τ`. -/
theorem timeConstant_pos {f : ℝ} (hf0 : 0 < f) (hf1 : f < 1) :
    0 < timeConstant f := by
  unfold timeConstant
  exact div_pos_of_neg_of_neg (by norm_num) (Real.log_neg hf0 hf1)

/-- FORMAL §7.1: symbolic inverse `f = exp (−1 / τ)`. No numeric approximation. -/
theorem retention_of_timeConstant {f : ℝ} (hf0 : 0 < f) (hf1 : f < 1) :
    Real.exp (-1 / timeConstant f) = f := by
  have hlog : Real.log f ≠ 0 := ne_of_lt (Real.log_neg hf0 hf1)
  have hexponent : -1 / timeConstant f = Real.log f := by
    unfold timeConstant
    field_simp [hlog]
  rw [hexponent, Real.exp_log hf0]

/-- FORMAL §7.1: conversely, `f = exp (−1 / τ)` implies `τ = −1 / log f`. -/
theorem timeConstant_of_retention {f τ : ℝ} (hτ : 0 < τ)
    (hf : f = Real.exp (-1 / τ)) : τ = timeConstant f := by
  rw [timeConstant, hf, Real.log_exp]
  field_simp [ne_of_gt hτ]

end MemoryEcho
