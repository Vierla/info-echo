<div align="center">

# Information Echo

### State Recoverability in Memory as Channels

**Ameer M. Ibrahim Osman**&nbsp;<a href="https://orcid.org/0009-0007-5092-725X"><img src="https://img.shields.io/badge/-0009--0007--5092--725X-A6CE39?logo=orcid&logoColor=white&style=flat-square" alt="ORCID" height="16"></a>
&nbsp;·&nbsp;
**Amjad Osman**&nbsp;<a href="https://orcid.org/0009-0003-5727-9022"><img src="https://img.shields.io/badge/-0009--0003--5727--9022-A6CE39?logo=orcid&logoColor=white&style=flat-square" alt="ORCID" height="16"></a>

<a href="https://github.com/Vierla"><img src="paper/figures/vierla.png" alt="Vierla" height="26" align="absmiddle"></a>&nbsp; Vierla Inc.

[![Preprint v1.2](https://img.shields.io/badge/preprint-v1.2-2f7fbf)](information-echo.pdf)
[![Zenodo DOI 10.5281/zenodo.25112748](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25112748-19619b?logo=zenodo&logoColor=white)](https://doi.org/10.5281/zenodo.25112748)
[![CPU replay](https://img.shields.io/badge/replay-CPU-147766)](reproducibility/README.md)
[![GPL-3.0-only](https://img.shields.io/badge/license-GPL--3.0--only-blue)](LICENSE)

[**Read the paper**](information-echo.pdf) · [**Reproduce the results**](reproducibility/README.md) · [**Evidence map**](reproducibility/claims.tsv) · [**Citation**](#citation)

</div>

How much of an earlier write can you recover after a model stops reporting it? Two memories can give the same answer to every query even if one retains a written bit and the other erases it.

Information Echo treats memory as a communication channel. We give each write a public address and a known information budget, control which inputs each party sees, then pair the model's own answers with a recording of its state on the same episode.

![Four tagged writes, four blank steps and paired reads during evaluation](assets/overview-v1.2.png)

## Where the information goes

A student sees four two-bit symbols through independent 10% bit flips. Its input carries 4.248 bits about the clean table. After 1,000 forward-KL updates with a teacher whose memory is cleared before every event, the GRU's input budget divides as follows.

| What an observer learns | Bits |
|---|---:|
| From the student's four greedy answers | 0.202 |
| From the state recording after seeing those answers | 3.976 |
| Still unresolved after both reads | 0.070 |

The oldest write alone remains readable at 1.033 of its 1.062 available bits. With an intact teacher the answers already carry 4.247 bits. Table 6 reports the complete comparison, averaged over six seeds at the prepared network's recording scale. The state reading is still declining at this training horizon.

## How the design separates routes

* **Reset schedule.** A reset limits which writes can reach the reader. On 120 nonzero-budget settings the GRU's mean absolute error against the scheduled budget was 0.0122 bits. Section 4.2 reports the pilot qualifications.
* **State handover.** A fresh receiver sees a writer's state and the current observation. For a linear writer at retention 0.7, a direct decoder recovers 5.78 of 5.80 predicted equivalent observations at round eight. The trained receiver recovers 5.27.
* **Repeated content.** All twelve intact-teacher checkpoints recall their assigned table from queries alone. The six distinct cleared networks fail on both assignments. Section 6.7 separates free recall from scoring with the true previous symbols.

## When histories reach the same state

Write +1 and then −1, or reverse the order. A running sum ends at zero in both cases. A memory that keeps 70% of its previous value ends at −0.3 or +0.3. After eight blanks, the two values are still distinct, but their magnitudes have fallen to about 0.017. Recording noise can hide that difference.

<p align="center">
  <img src="assets/information-echo.gif" width="88%" alt="Animation: reachable states of M_t = zeta M_{t-1} + x_t building up write by write, then the pole angle sweeping from 0 to 180 degrees.">
</p>
<p align="center"><sub><b>Animation.</b> Every reachable state of M<sub>t</sub> = ζ M<sub>t−1</sub> + x<sub>t</sub> for signed writes x<sub>t</sub> = ±1, coloured by the two newest writes.
Each new sign shifts a scaled, rotated copy of the previous set of states. As the angle changes, histories that coincide on a line can separate in the plane. Generated from the paper's recurrence by
<a href="assets/make_echo_gif.py"><code>assets/make_echo_gif.py</code></a>.</sub></p>

---

## Paper and reproducibility

* [LaTeX source](paper/) builds with `sh paper/build.sh` using pdfLaTeX and BibTeX.
* [Reproduction instructions](reproducibility/README.md) cover CPU checkpoint replay and checks on archived observations. The checks run locally without a GPU. They do not repeat every training campaign.
* [Evidence map](reproducibility/claims.tsv) links the main findings to measurements, assumptions and limitations.

## Citation

```bibtex
@misc{ibrahimosman2026informationecho,
  title     = {Information Echo: State Recoverability in Memory as Channels},
  author    = {Ibrahim Osman, Ameer M. and Osman, Amjad},
  year      = {2026},
  publisher = {Zenodo},
  version   = {1.2},
  doi       = {10.5281/zenodo.25112748},
  url       = {https://doi.org/10.5281/zenodo.25112748}
}
```

[All versions](https://doi.org/10.5281/zenodo.24406358) · [v1.1 preprint](https://zenodo.org/records/24563326) · [v1.1 repository](https://github.com/Vierla/info-echo/tree/8b855f31b350ceb14d74ab714afae629df0ff99b)

## License

The authors' paper, figures, code, data and weights are released under the
[GNU General Public License v3.0 only](https://www.gnu.org/licenses/gpl-3.0.html) (GPL-3.0-only).
Third-party material retains its own licence.
