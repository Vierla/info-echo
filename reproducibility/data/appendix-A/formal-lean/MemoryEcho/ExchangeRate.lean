import MemoryEcho.SignalNoise
import MemoryEcho.Circuit
import Mathlib.Analysis.Complex.Trigonometric

/-! Algebra and second moments of independent channels; no Gaussian Bayes theorem is asserted. -/
open MeasureTheory ProbabilityTheory
noncomputable section
namespace MemoryEcho

/-- Precision-weighted statistic of two independent channels: its squared SNR adds.
The two conditional signal amplitudes are m₁,m₂, with positive noise variances v₁,v₂. -/
theorem independent_channel_snr (m₁ m₂ v₁ v₂ : ℝ) (hv₁ : 0 < v₁) (hv₂ : 0 < v₂)
    (hm : m₁ ≠ 0 ∨ m₂ ≠ 0) :
    (m₁ ^ 2 / v₁ + m₂ ^ 2 / v₂) ^ 2 /
      ((m₁ / v₁) ^ 2 * v₁ + (m₂ / v₂) ^ 2 * v₂)
        = m₁ ^ 2 / v₁ + m₂ ^ 2 / v₂ := by
  have hpos : 0 < m₁ ^ 2 / v₁ + m₂ ^ 2 / v₂ := by
    rcases hm with h | h
    · exact add_pos_of_pos_of_nonneg (div_pos (sq_pos_of_ne_zero h) hv₁)
        (div_nonneg (sq_nonneg _) hv₂.le)
    · exact add_pos_of_nonneg_of_pos (div_nonneg (sq_nonneg _) hv₁.le)
        (div_pos (sq_pos_of_ne_zero h) hv₂)
  have hvar : (m₁ / v₁) ^ 2 * v₁ + (m₂ / v₂) ^ 2 * v₂ =
      m₁ ^ 2 / v₁ + m₂ ^ 2 / v₂ := by field_simp
  rw [hvar, sq, mul_div_cancel_right₀ _ (ne_of_gt hpos)]

theorem independent_weighted_variance {Ω : Type*} [MeasurableSpace Ω]
    {μ : Measure Ω} (X Y : Ω → ℝ) (a b : ℝ)
    (hX : MemLp X 2 μ) (hY : MemLp Y 2 μ) (hXY : IndepFun X Y μ) :
    variance (fun ω => a * X ω + b * Y ω) μ =
      a ^ 2 * variance X μ + b ^ 2 * variance Y μ := by
  have hi := hXY.comp (φ := fun x : ℝ => a * x) (ψ := fun y : ℝ => b * y)
    (measurable_const.mul measurable_id) (measurable_const.mul measurable_id)
  rw [IndepFun.variance_fun_add (hX.const_mul a) (hY.const_mul b) hi,
    variance_const_mul, variance_const_mul]

/-- FORMAL §2(d′), §3.2: no outcome noise, nonzero fold gain; includes empty readout.
At k=1 the zero-write quotient is explicitly interpreted by total division as zero. -/
theorem exchange_rate (α κ : ℝ) (hκ : κ ≠ 0) (k : ℕ) :
    1 + κ ^ 2 * signalGain α (k - 1) ^ 2 / (κ ^ 2 * noiseGain α (k - 1))
      = 1 + effectiveRounds α (k - 1) := by
  unfold effectiveRounds
  by_cases hQ : noiseGain α (k - 1) = 0
  · simp [hQ]
  congr 1
  field_simp [hκ, hQ]

/-- Hyperbolic cotangent, with the same total-division convention as Mathlib. -/
def coth (x : ℝ) : ℝ := Real.cosh x / Real.sinh x

theorem coth_eq_inv_tanh (x : ℝ) : coth x = (Real.tanh x)⁻¹ := by
  rw [coth, Real.tanh_eq_sinh_div_cosh, inv_div]

theorem tanh_eq_decay (x : ℝ) :
    Real.tanh x = (1 - Real.exp (-(2 * x))) / (1 + Real.exp (-(2 * x))) := by
  rw [Real.tanh_eq]
  have h₁ : Real.exp x + Real.exp (-x) ≠ 0 := ne_of_gt (by positivity)
  have h₂ : 1 + Real.exp (-(2 * x)) ≠ 0 := ne_of_gt (by positivity)
  apply (div_eq_div_iff h₁ h₂).mpr
  have hmul : Real.exp x * Real.exp (-(2 * x)) = Real.exp (-x) := by
    rw [← Real.exp_add]
    congr 1
    ring
  nlinarith

/-- FORMAL §7.2: exact symbolic ramp with τ>0, including j=0. -/
theorem effectiveRounds_hyperbolic {τ : ℝ} (hτ : 0 < τ) (j : ℕ) :
    effectiveRounds (Real.exp (-1 / τ)) j =
      coth (1 / (2 * τ)) * Real.tanh ((j : ℝ) / (2 * τ)) := by
  have hf0 : 0 < Real.exp (-1 / τ) := Real.exp_pos _
  have hf1 : Real.exp (-1 / τ) < 1 := Real.exp_lt_one_iff.mpr
    (div_neg_of_neg_of_pos (by norm_num) hτ)
  have hexp₁ : Real.exp (-(2 * (1 / (2 * τ)))) = Real.exp (-1 / τ) := by
    congr 1
    field_simp
  have hexpⱼ : Real.exp (-(2 * ((j : ℝ) / (2 * τ)))) =
      Real.exp (-1 / τ) ^ j := by
    rw [← Real.exp_nat_mul]
    congr 1
    field_simp
  rw [coth_eq_inv_tanh, tanh_eq_decay, tanh_eq_decay, hexp₁, hexpⱼ]
  by_cases hj : j = 0
  · simp [hj, effectiveRounds, signalGain, noiseGain]
  rw [effectiveRounds_closed_form hf0 hf1 (Nat.pos_of_ne_zero hj), inv_div]
  have hden : 1 - Real.exp (-1 / τ) ≠ 0 := by linarith
  field_simp [hden]

end MemoryEcho
