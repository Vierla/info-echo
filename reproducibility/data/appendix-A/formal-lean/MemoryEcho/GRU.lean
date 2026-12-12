import MemoryEcho.Accumulator

/-!
Tier 1: GRU interpolation with fixed gate and fixed candidate, component by component.
Build and axiom-audit status for every theorem is recorded in README.md.
This does not assert that a trained GRU's gate/candidate stay constant in a session.
-/

open Filter

noncomputable section

namespace MemoryEcho

/-- LSTM-CIRCUIT §3(4): the convention in the source is that `z` weights the candidate. -/
def gruStep (z h candidate : ℝ) : ℝ := (1 - z) * h + z * candidate

/-- The GRU update contracts displacement from the candidate by `1-z`. -/
theorem gru_displacement (z h candidate : ℝ) :
    gruStep z h candidate - candidate = (1 - z) * (h - candidate) := by
  unfold gruStep
  ring

/-- LSTM-CIRCUIT §3(4): join two ideal capacitors, preserving total charge.
The initial capacitor holds `h`; a source capacitor holds `candidate`.
Then `z = Csource / (Chold + Csource)` gives exactly the GRU interpolation. -/
theorem gru_charge_sharing {Chold Csource : ℝ} (hhold : 0 < Chold)
    (hsource : 0 ≤ Csource) (h candidate : ℝ) :
    (Chold * h + Csource * candidate) / (Chold + Csource)
      = gruStep (Csource / (Chold + Csource)) h candidate := by
  have htotal : Chold + Csource ≠ 0 := ne_of_gt (by linarith)
  unfold gruStep
  field_simp [htotal]
  ring

/-- Fixed gate and candidate: after N steps, relax geometrically toward the candidate.
Valid even for `z = 0` or `z = 1`; no division by a possibly zero gate. -/
theorem gru_closed_form (z candidate initial : ℝ) (N : ℕ) :
    trajectory (1 - z) (fun _ => z * candidate) initial N
      = candidate + (1 - z) ^ N * (initial - candidate) := by
  induction N with
  | zero =>
    simp only [trajectory, pow_zero, one_mul]
    ring
  | succ N ih =>
    rw [trajectory, ih, pow_succ]
    ring

/-- For `0 < z ≤ 1`, the constant-gate GRU tends to its candidate. -/
theorem gru_limit {z : ℝ} (hz0 : 0 < z) (hz1 : z ≤ 1) (candidate initial : ℝ) :
    Tendsto (trajectory (1 - z) (fun _ => z * candidate) initial) atTop
      (nhds candidate) := by
  have hp : Tendsto (fun n : ℕ => (1 - z) ^ n) atTop (nhds (0 : ℝ)) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one (by linarith) (by linarith)
  have hc : Tendsto (fun _ : ℕ => candidate) atTop (nhds candidate) := tendsto_const_nhds
  have h := hc.add (hp.mul_const (initial - candidate))
  have hclosed : trajectory (1 - z) (fun _ => z * candidate) initial =
      (fun n : ℕ => candidate + (1 - z) ^ n * (initial - candidate)) := by
    funext n
    exact gru_closed_form z candidate initial n
  rw [hclosed]
  simpa only [zero_mul, add_zero] using h

end MemoryEcho
