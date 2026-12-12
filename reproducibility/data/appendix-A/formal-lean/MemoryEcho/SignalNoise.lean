import MemoryEcho.Accumulator
import Mathlib.Probability.Moments.Variance

/-!
Tier 1: the signal and actual noise variance after N writes.
Build and axiom-audit status for every theorem is recorded in README.md.

The scalar model is the cue projection after undoing the known orthogonal write map:
  x_j = gain * (γ * y + ε_j),  ε_j independent, centered, variance σ².
`y` is FIXED in these theorems, so probability describes noise conditional on the cue.
Gaussianity is unnecessary for these first two moments. No Bayes/MI theorem is claimed.
The finite variance result uses Mathlib's existing probability infrastructure; it does
not attempt the Tier 3 sign-symmetry or conditional-expectation claims.
-/

open scoped BigOperators
open MeasureTheory ProbabilityTheory

noncomputable section

namespace MemoryEcho

/-- FORMAL §2(c) derivation, §7.2: split the state into cue signal and weighted noise. -/
theorem state_signal_noise (f gain γ y : ℝ) (ε : ℕ → ℝ) (N : ℕ) :
    trajectory f (fun j => gain * (γ * y + ε j)) 0 N
      = gain * γ * y * signalGain f N + gain * discounted f ε N := by
  rw [trajectory_eq_discounted]
  simp only [mul_zero, zero_add]
  unfold discounted signalGain
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro k _
  ring

/-- FORMAL §7.2 signal voltage `g γ y (1-f^N)/(1-f)`. -/
theorem signal_voltage_closed_form {f : ℝ} (hf : f ≠ 1) (gain γ y : ℝ) (N : ℕ) :
    gain * γ * y * signalGain f N
      = gain * γ * y * (1 - f ^ N) / (1 - f) := by
  rw [signalGain_closed_form hf]
  ring

section Noise

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}

/-- Centered round noises remain centered under the finite discounted sum. -/
theorem discounted_mean_zero [IsProbabilityMeasure μ] (f : ℝ) (ε : ℕ → Ω → ℝ) (N : ℕ)
    (hL2 : ∀ j, MemLp (ε j) 2 μ)
    (hmean : ∀ j, ∫ ω, ε j ω ∂μ = 0) :
    (∫ ω, discounted f (fun j => ε j ω) N ∂μ) = 0 := by
  unfold discounted
  rw [integral_finsetSum]
  · simp_rw [integral_const_mul, hmean, mul_zero]
    simp
  · intro k _
    exact ((hL2 _).integrable (by norm_num)).const_mul _

/-- FORMAL §2(c): variance is `σ² Q_N`, with independence stated explicitly.
The reversal `N-1-k` is injective on `range N`, so distinct ages use independent writes. -/
theorem discounted_noise_variance [IsProbabilityMeasure μ] (f σ : ℝ)
    (ε : ℕ → Ω → ℝ) (N : ℕ)
    (hL2 : ∀ j, MemLp (ε j) 2 μ)
    (hind : ∀ i j, i ≠ j → IndepFun (ε i) (ε j) μ)
    (hvar : ∀ j, variance (ε j) μ = σ ^ 2) :
    variance (fun ω => discounted f (fun j => ε j ω) N) μ
      = σ ^ 2 * noiseGain f N := by
  let X : ℕ → Ω → ℝ := fun k ω => f ^ k * ε (N - 1 - k) ω
  have hmem : ∀ k ∈ Finset.range N, MemLp (X k) 2 μ := by
    intro k _
    exact (hL2 _).const_mul _
  have hpair : Set.Pairwise (↑(Finset.range N) : Set ℕ)
      (fun i j => IndepFun (X i) (X j) μ) := by
    intro i hi j hj hij
    have hi' : i < N := Finset.mem_range.mp hi
    have hj' : j < N := Finset.mem_range.mp hj
    have hindex : N - 1 - i ≠ N - 1 - j := by omega
    simpa only [X, Function.comp_def] using
      (hind _ _ hindex).comp
        (φ := fun v : ℝ => f ^ i * v) (ψ := fun v : ℝ => f ^ j * v)
        (measurable_const.mul measurable_id) (measurable_const.mul measurable_id)
  calc
    variance (fun ω => discounted f (fun j => ε j ω) N) μ
        = variance (∑ k ∈ Finset.range N, X k) μ := by
            congr 1
            ext ω
            simp [discounted, X]
    _ = ∑ k ∈ Finset.range N, variance (X k) μ :=
      IndepFun.variance_sum hmem hpair
    _ = σ ^ 2 * noiseGain f N := by
      simp only [X, variance_const_mul, hvar]
      unfold noiseGain
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro k _
      rw [← pow_mul, Nat.mul_comm k 2]
      ring

/-- FORMAL §7.2: gain scales variance quadratically; the noise sum is geometric. -/
theorem noise_voltage_variance_closed_form [IsProbabilityMeasure μ]
    {f : ℝ} (hf : f ^ 2 ≠ 1)
    (gain σ : ℝ) (ε : ℕ → Ω → ℝ) (N : ℕ)
    (hL2 : ∀ j, MemLp (ε j) 2 μ)
    (hind : ∀ i j, i ≠ j → IndepFun (ε i) (ε j) μ)
    (hvar : ∀ j, variance (ε j) μ = σ ^ 2) :
    variance (fun ω => gain * discounted f (fun j => ε j ω) N) μ
      = gain ^ 2 * σ ^ 2 * (1 - f ^ (2 * N)) / (1 - f ^ 2) := by
  rw [variance_const_mul, discounted_noise_variance f σ ε N hL2 hind hvar,
    noiseGain_closed_form hf]
  ring

end Noise

/-- FORMAL §2(c): gain and noise scale cancel in the normalized signal/noise ratio.
The numerator is the squared cue amplitude (without its sign); `σ`, `gain`,
and `γ` must be nonzero. This is algebra, not a claim about optimal decoding. -/
theorem normalized_signal_noise_ratio (f gain γ σ : ℝ) (N : ℕ)
    (hg : gain ≠ 0) (hγ : γ ≠ 0) (hσ : σ ≠ 0) (hQ : noiseGain f N ≠ 0) :
    ((gain * γ * signalGain f N) ^ 2 / (gain ^ 2 * σ ^ 2 * noiseGain f N))
        / (γ ^ 2 / σ ^ 2) = effectiveRounds f N := by
  unfold effectiveRounds
  field_simp [hg, hγ, hσ, hQ]

end MemoryEcho
