import MemoryEcho.ExchangeRate

/-! First and second moments of the precision-weighted statistic, conditional on a fixed cue.
Independent Gaussian channels satisfy these hypotheses; Gaussian sufficiency/Bayes accuracy
are not used or claimed in this second-moment statement.
-/
open MeasureTheory ProbabilityTheory
noncomputable section
namespace MemoryEcho

theorem precision_statistic_snr {Ω : Type*} [MeasurableSpace Ω]
    {μ : Measure Ω} [IsProbabilityMeasure μ] (X Y : Ω → ℝ)
    (y m₁ m₂ v₁ v₂ : ℝ) (hy : y ^ 2 = 1)
    (hv₁ : 0 < v₁) (hv₂ : 0 < v₂) (hm : m₁ ≠ 0 ∨ m₂ ≠ 0)
    (hX : MemLp X 2 μ) (hY : MemLp Y 2 μ) (hXY : IndepFun X Y μ)
    (hmeanX : ∫ ω, X ω ∂μ = y * m₁) (hmeanY : ∫ ω, Y ω ∂μ = y * m₂)
    (hvarX : variance X μ = v₁) (hvarY : variance Y μ = v₂) :
    let T := fun ω => (m₁ / v₁) * X ω + (m₂ / v₂) * Y ω
    (∫ ω, T ω ∂μ) ^ 2 / variance T μ = m₁ ^ 2 / v₁ + m₂ ^ 2 / v₂ := by
  dsimp
  rw [independent_weighted_variance X Y _ _ hX hY hXY, hvarX, hvarY]
  rw [integral_add (((hX.integrable (by norm_num)).const_mul _))
      (((hY.integrable (by norm_num)).const_mul _)),
    integral_const_mul, integral_const_mul, hmeanX, hmeanY]
  have hsignal : m₁ / v₁ * (y * m₁) + m₂ / v₂ * (y * m₂) =
      y * (m₁ ^ 2 / v₁ + m₂ ^ 2 / v₂) := by ring
  rw [hsignal, mul_pow, hy, one_mul]
  exact independent_channel_snr m₁ m₂ v₁ v₂ hv₁ hv₂ hm

end MemoryEcho
