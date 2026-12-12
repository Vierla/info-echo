import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Lean.Elab.Tactic.Omega

/-!
Tier 1: finite geometric sums, constant gates, and the write/read index.
Build and axiom-audit status for every theorem is recorded in README.md.
`x 0` is the first write; `trajectory ... N` is the state AFTER N writes.
An age `k` in `discounted` refers to write `N - 1 - k` (zero based).
-/

open scoped BigOperators
open Filter

noncomputable section

namespace MemoryEcho

/-- FORMAL §1.1: `S_N = ∑_{k=0}^{N-1} f^k`. Empty sums are zero. -/
def signalGain (f : ℝ) (N : ℕ) : ℝ := ∑ k ∈ Finset.range N, f ^ k

/-- FORMAL §1.1: `Q_N = ∑_{k=0}^{N-1} f^(2k)`. -/
def noiseGain (f : ℝ) (N : ℕ) : ℝ := ∑ k ∈ Finset.range N, f ^ (2 * k)

/-- Scalar leaky recurrence, with an explicit initial value and arbitrary writes. -/
def trajectory (f : ℝ) (x : ℕ → ℝ) (initial : ℝ) : ℕ → ℝ
  | 0 => initial
  | n + 1 => f * trajectory f x initial n + x n

/-- The same writes, weighted by their ages at the end of the session. -/
def discounted (f : ℝ) (x : ℕ → ℝ) (N : ℕ) : ℝ :=
  ∑ k ∈ Finset.range N, f ^ k * x (N - 1 - k)

/-- FORMAL §1.4: at round `k ≥ 1`, read before the round's write. -/
def readBeforeWrite (f : ℝ) (x : ℕ → ℝ) (initial : ℝ) (k : ℕ) : ℝ :=
  trajectory f x initial (k - 1)

/-- Finite signal sum, including `N = 0`; only the nondegenerate denominator is needed. -/
theorem signalGain_closed_form {f : ℝ} (hf : f ≠ 1) (N : ℕ) :
    signalGain f N = (1 - f ^ N) / (1 - f) := by
  unfold signalGain
  rw [geom_sum_eq hf]
  have hden : f - 1 ≠ 0 := sub_ne_zero.mpr hf
  have hden' : 1 - f ≠ 0 := sub_ne_zero.mpr (Ne.symm hf)
  field_simp [hden, hden']
  ring

/-- The noise sum is the signal sum with retention squared. -/
theorem noiseGain_eq_signalGain_sq (f : ℝ) (N : ℕ) :
    noiseGain f N = signalGain (f ^ 2) N := by
  unfold noiseGain signalGain
  apply Finset.sum_congr rfl
  intro k _
  exact pow_mul f 2 k

/-- FORMAL §2(c), §7.2: exact geometric noise gain. -/
theorem noiseGain_closed_form {f : ℝ} (hf : f ^ 2 ≠ 1) (N : ℕ) :
    noiseGain f N = (1 - f ^ (2 * N)) / (1 - f ^ 2) := by
  rw [noiseGain_eq_signalGain_sq, signalGain_closed_form hf, ← pow_mul]

/-- Adding one write decays all old contributions and adds the new one. -/
theorem discounted_step (f : ℝ) (x : ℕ → ℝ) (N : ℕ) :
    discounted f x (N + 1) = f * discounted f x N + x N := by
  unfold discounted
  rw [Finset.sum_range_succ']
  simp only [pow_zero, one_mul, Nat.add_sub_cancel, Nat.sub_zero]
  rw [Finset.mul_sum]
  congr 1
  apply Finset.sum_congr rfl
  intro k _
  have hindex : N - (k + 1) = N - 1 - k := by omega
  rw [hindex, pow_succ]
  ring

/-- FORMAL §1.4: unroll the recurrence, including an arbitrary initial state. -/
theorem trajectory_eq_discounted (f : ℝ) (x : ℕ → ℝ) (initial : ℝ) (N : ℕ) :
    trajectory f x initial N = f ^ N * initial + discounted f x N := by
  induction N with
  | zero => simp [trajectory, discounted]
  | succ N ih =>
    rw [trajectory, ih, discounted_step, pow_succ]
    ring

/-- Constant writes give signal gain times the write value. -/
theorem discounted_constant (f u : ℝ) (N : ℕ) :
    discounted f (fun _ => u) N = u * signalGain f N := by
  unfold discounted signalGain
  rw [← Finset.sum_mul]
  ring

/-- LSTM-CIRCUIT §3(1), §6: constant-gate recursion, also allowing nonzero `c₀`. -/
theorem constantGate_closed_form {f : ℝ} (hf : f ≠ 1) (u initial : ℝ) (N : ℕ) :
    trajectory f (fun _ => u) initial N
      = f ^ N * initial + u * (1 - f ^ N) / (1 - f) := by
  rw [trajectory_eq_discounted, discounted_constant, signalGain_closed_form hf]
  ring

/-- The requested zero-initial-state formula `c_N = u (1-f^N)/(1-f)`. -/
theorem constantGate_zero_closed_form {f : ℝ} (hf : f ≠ 1) (u : ℝ) (N : ℕ) :
    trajectory f (fun _ => u) 0 N = u * (1 - f ^ N) / (1 - f) := by
  simpa using constantGate_closed_form hf u 0 N

/-- Any sequence satisfying the stated recursion and zero initial condition has this form. -/
theorem constantGate_sequence_closed_form {f u : ℝ} (hf : f ≠ 1) (c : ℕ → ℝ)
    (hzero : c 0 = 0) (hstep : ∀ n, c (n + 1) = f * c n + u) (N : ℕ) :
    c N = u * (1 - f ^ N) / (1 - f) := by
  have htrajectory : ∀ n, c n = trajectory f (fun _ => u) 0 n := by
    intro n
    induction n with
    | zero => simpa [trajectory] using hzero
    | succ n ih => rw [hstep, trajectory, ih]
  rw [htrajectory, constantGate_zero_closed_form hf]

/-- FORMAL §7.1: the constant-input steady state is a fixed point. -/
theorem constantGate_steady_state {f : ℝ} (hf : f ≠ 1) (u : ℝ) :
    f * (u / (1 - f)) + u = u / (1 - f) := by
  have hden : 1 - f ≠ 0 := sub_ne_zero.mpr (Ne.symm hf)
  field_simp [hden]
  ring

/-- LSTM-CIRCUIT §6: for `0 < f < 1`, the sequence converges to `u/(1-f)`. -/
theorem constantGate_limit {f : ℝ} (hf0 : 0 < f) (hf1 : f < 1) (u initial : ℝ) :
    Tendsto (trajectory f (fun _ => u) initial) atTop (nhds (u / (1 - f))) := by
  have hp : Tendsto (fun n : ℕ => f ^ n) atTop (nhds (0 : ℝ)) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one hf0.le hf1
  have hone : Tendsto (fun _ : ℕ => (1 : ℝ)) atTop (nhds 1) := tendsto_const_nhds
  have h := (hp.mul_const initial).add
    (((hone.sub hp).const_mul u).div_const (1 - f))
  have hclosed : trajectory f (fun _ => u) initial =
      (fun n : ℕ => f ^ n * initial + u * (1 - f ^ n) / (1 - f)) := by
    funext n
    exact constantGate_closed_form (ne_of_lt hf1) u initial n
  rw [hclosed]
  simpa only [zero_mul, sub_zero, mul_one, zero_add] using h

/-- LSTM-CIRCUIT §6: the voltage fraction is `1-f^N` when steady state is nonzero. -/
theorem constantGate_fraction {f u : ℝ} (hf : f ≠ 1) (hu : u ≠ 0) (N : ℕ) :
    trajectory f (fun _ => u) 0 N / (u / (1 - f)) = 1 - f ^ N := by
  rw [constantGate_zero_closed_form hf]
  have hden : 1 - f ≠ 0 := sub_ne_zero.mpr (Ne.symm hf)
  field_simp [hu, hden]

/-- FORMAL §2(c′): a read at round `k+1` sees exactly `k` writes. -/
theorem readBeforeWrite_succ (f : ℝ) (x : ℕ → ℝ) (initial : ℝ) (k : ℕ) :
    readBeforeWrite f x initial (k + 1) = trajectory f x initial k := by
  simp [readBeforeWrite]

/-- FORMAL §1.4: in particular the first round reads the initial state. -/
theorem readBeforeWrite_first (f : ℝ) (x : ℕ → ℝ) (initial : ℝ) :
    readBeforeWrite f x initial 1 = initial := by
  simp [readBeforeWrite, trajectory]

/-- FORMAL §2(c): algebraic rounds-equivalent. The statistical interpretation is external. -/
def effectiveRounds (f : ℝ) (N : ℕ) : ℝ := signalGain f N ^ 2 / noiseGain f N

/-- FORMAL §2(c): closed form for positive write counts and `0 < f < 1`. -/
theorem effectiveRounds_closed_form {f : ℝ} (hf0 : 0 < f) (hf1 : f < 1)
    {N : ℕ} (hN : 0 < N) :
    effectiveRounds f N = (1 + f) * (1 - f ^ N) / ((1 - f) * (1 + f ^ N)) := by
  have hf : f ≠ 1 := ne_of_lt hf1
  have hf2 : f ^ 2 < 1 := by
    nlinarith [mul_pos (sub_pos.mpr hf1) (by linarith : 0 < 1 + f)]
  have hp : f ^ N < 1 := pow_lt_one₀ hf0.le hf1 (Nat.ne_of_gt hN)
  have hden : 1 - f ≠ 0 := by linarith
  have hden2 : 1 - f ^ 2 ≠ 0 := by linarith
  have hpow : 0 ≤ f ^ N := pow_nonneg hf0.le N
  have hpminus : 1 - f ^ N ≠ 0 := by linarith
  have hpplus : 1 + f ^ N ≠ 0 := by positivity
  have hfactor : 1 - f ^ (2 * N) = (1 - f ^ N) * (1 + f ^ N) := by
    rw [Nat.mul_comm 2 N, pow_mul]
    ring
  unfold effectiveRounds
  rw [signalGain_closed_form hf, noiseGain_closed_form (ne_of_lt hf2), hfactor]
  field_simp [hden, hden2, hpminus, hpplus]
  ring

end MemoryEcho
