import MemoryEcho.MatrixCircuit

/-! Full complex-spectrum statement, excluding hidden nonreal eigenvalues. -/
open Matrix
open scoped BigOperators
noncomputable section
namespace MemoryEcho.MatrixCircuit
variable {n : Type*} [Fintype n] [DecidableEq n]

omit [DecidableEq n] in
theorem key_unit_of_norm (k : EuclideanSpace ℝ n) (hk : ‖k‖ = 1) :
    (fun i => k i) ⬝ᵥ (fun i => k i) = 1 := by
  have h := EuclideanSpace.real_norm_sq_eq k
  rw [hk, one_pow] at h
  simpa [dotProduct, pow_two] using h.symm

theorem kda_charpoly (α : n → ℝ) (hα : ∀ i, 0 < α i) (β : ℝ) (k : n → ℝ) :
    (transition α β k).charpoly = (symmetricTransition α β k).charpoly := by
  rw [kda_similarity α hα β k, Matrix.coe_units_inv, Matrix.charpoly_units_conj']

/-- Every eigenvalue over ℂ is real and lies in [0,1]; β=1 is included. -/
theorem kda_complex_spectrum (α : n → ℝ) {β : ℝ} {k : n → ℝ}
    (hα0 : ∀ i, 0 < α i) (hα1 : ∀ i, α i ≤ 1)
    (hk : k ⬝ᵥ k = 1) (hβ0 : 0 ≤ β) (hβ1 : β ≤ 1)
    {lam : ℂ} (hlam : lam ∈ spectrum ℂ ((transition α β k).map Complex.ofRealHom)) :
    ∃ r : ℝ, r ∈ Set.Icc (0 : ℝ) 1 ∧ lam = (r : ℂ) := by
  let M := symmetricTransition α β k
  have hp : M.PosSemidef := symmetricTransition_psd α hk hβ0 hβ1
  let e : n → ℝ := hp.isHermitian.eigenvalues
  have hfactor : M.charpoly = ∏ i, (Polynomial.X - Polynomial.C (e i)) := by
    simpa [e] using hp.isHermitian.charpoly_eq
  have hpoly : ((transition α β k).map Complex.ofRealHom).charpoly =
      ∏ i, (Polynomial.X - Polynomial.C (e i : ℂ)) := by
    rw [Matrix.charpoly_map, kda_charpoly α hα0 β k]
    change Polynomial.map Complex.ofRealHom M.charpoly = _
    rw [hfactor]
    simp only [Polynomial.map_prod, Polynomial.map_sub, Polynomial.map_X, Polynomial.map_C]
    rfl
  have hz : (∏ i, (lam - (e i : ℂ))) = 0 := by
    have hr := Matrix.mem_spectrum_iff_isRoot_charpoly.mp hlam
    simpa [Polynomial.IsRoot, hpoly, Polynomial.eval_prod] using hr
  obtain ⟨i, _, hi⟩ := Finset.prod_eq_zero_iff.mp hz
  refine ⟨e i, ?_, sub_eq_zero.mp hi⟩
  exact spectrum_subset_unit_interval hp
    (one_sub_symmetricTransition_psd α (fun i => (hα0 i).le) hα1 hβ0)
    (hp.isHermitian.eigenvalues_mem_spectrum_real i)

end MemoryEcho.MatrixCircuit
