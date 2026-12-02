<div align="center">

# Information Echo

### State Recoverability in Memory as Channels

**Ameer M. Ibrahim Osman**&nbsp;<a href="https://orcid.org/0009-0007-5092-725X"><img src="https://img.shields.io/badge/-0009--0007--5092--725X-A6CE39?logo=orcid&logoColor=white&style=flat-square" alt="ORCID" height="16"></a>
&nbsp;·&nbsp;
**Amjad Osman**&nbsp;<a href="https://orcid.org/0009-0003-5727-9022"><img src="https://img.shields.io/badge/-0009--0003--5727--9022-A6CE39?logo=orcid&logoColor=white&style=flat-square" alt="ORCID" height="16"></a>

Vierla Inc.

## Public since November 20, 2026

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24406358.svg)](https://doi.org/10.5281/zenodo.24406358)
[![Preprint](https://img.shields.io/badge/preprint-v1.1-2f7fbf)](https://zenodo.org/records/24563326)
[![License: GPL-3.0-only](https://img.shields.io/badge/license-GPL--3.0--only-blue)](https://www.gnu.org/licenses/gpl-3.0.html)
![Code](https://img.shields.io/badge/code-coming%20soon-lightgrey)
![Full paper](https://img.shields.io/badge/full%20paper-v1.2-lightgrey)

[**Paper (PDF, v1.1)**](information-echo.pdf) · [**Zenodo**](https://zenodo.org/records/24563326) · [**Cite**](#citation)

</div>

> [!NOTE]
> **Code is coming soon, and the full paper arrives in v1.2.**
> This repository currently holds the **v1.1 preprint**: the main text and the proofs of all twelve propositions (Appendix A).
> Appendices B–E (noisy discharge, the four-family reverse-KL comparison, cue transfer and producer replacement) and the
> replication package (training and analysis code, result rows, codebooks and datasets) will be released with **v1.2**,
> both here and on Zenodo.

<p align="center">
  <img src="assets/fig1-memory-channel.png" width="92%" alt="Figure 1: a memory modelled as a channel between a transmitter and a receiver, and self-distillation where memory supplies the training targets.">
</p>
<p align="center"><sub><b>Figure 1.</b> Two ways a past event reaches a receiver: (a) a state is recorded and passed to another system; (b) a frozen self-teacher supplies the training targets.</sub></p>

---

## What is memory?

We started from a simple question: what persists, what is lost, and what can another system recover? Answering it brought
together machine learning, information theory, signals and systems, and circuit theory.

We model memory as a **communication channel**. A transmitter writes events into a recurrent state $M_t$, a recording
$Z$ of that state is handed to a receiver, and the receiver produces an answer $\hat U$. At fixed parameters, data
processing along $U \to M_t \to Z \to \hat U$ gives

```math
I(U;\hat U)\;\le\;I(U;Z)\;\le\;I(U;M_t).
```

We measure all three links on the same trained systems, using information measures, controlled interventions and
$z$-domain analysis. They give different answers.

**The claim in one sentence:** a memory state carries more of its past than its writer was trained to use or its
reader expresses. Causal build-up writes that past into the state's geometry, and the $z$-domain gives that geometry's
evidence, order and collisions in closed form.

<p align="center">
  <img src="assets/information-echo.gif" width="88%" alt="Animation: reachable states of M_t = zeta M_{t-1} + x_t building up write by write, then the pole angle sweeping from 0 to 180 degrees.">
</p>
<p align="center"><sub><b>Animation.</b> Every reachable state of M<sub>t</sub> = ζ M<sub>t−1</sub> + x<sub>t</sub> for signed writes x<sub>t</sub> = ±1, coloured by the two newest writes.
Each write places a scaled, rotated copy of the previous state inside the next one. Sweeping the pole angle shows the RC case,
where the copies overlap on one line, and how an angle unfolds them into the plane. Generated from the paper's recurrence by
<a href="assets/make_echo_gif.py"><code>assets/make_echo_gif.py</code></a>.</sub></p>

---

## Three findings

### (i) Recoverability exceeds use and expression

| | Result |
|---|---|
| **One snapshot, priced exactly** | A late receiver's gain is proportional to its producer's accumulated evidence, with through-origin slopes **0.88–1.00** in eight trained or fixed memories. For the leaky reference a direct decoder recovers **5.78** equivalent observations against **5.80** predicted *without fitting* (Prop. 1). Attention (0.554) and three frozen random memories (0.276–0.699) fall outside this law. |
| **Facts nobody asked for** | GRU and LSTM trained *only* on the session sign still keep an independent round-six fact: **57.7%** and **58.9%** (chance 50%). |
| **The state knows, the answer doesn't** | GRU students of a cleared teacher hold **4.17 of 4.25** available bits about a new episode in their state, yet their answers carry **0.12** bits, at **25.3%** per tag (chance 25%; intact teachers 80.9%). Four other families (LSTM, KDA, selective SSM and transformer) give 24.3–25.1% against 52.1–80.3% intact. |
| **Shared content moves into the weights** | Content repeated across episodes changes the zero-input response from a fresh state by **0.3798**, against **0.3824** predicted from the memory's gain at $z=1$. |

<p align="center">
  <img src="assets/fig4-snapshot-evidence.png" width="88%" alt="Figure 4: incidental retention of earlier facts and proportional recovery across horizons and retentions.">
</p>
<p align="center">
  <img src="assets/fig24-state-vs-answers.png" width="88%" alt="Figure 24: information in teacher answers, noisy student state and student answers.">
</p>
<p align="center"><sub><b>Figures 4 and 24.</b> Top: one snapshot carries a decision and the individual facts behind it. Bottom: cleared-teacher students hold 4.17 bits in the state and express 0.12 in their answers.</sub></p>

### (ii) Causal build-up nests the history in every memory tested

Every state is a function of the previous state and the current event (Prop. 5). This holds in all four memory classes
tested (time-invariant linear, input-gated linear, schedule-varying and state-gated) and in the RC circuit, so the history
is nested in the state as relations among events.

- **Joint exceeds summed.** Under equal weights, four two-bit writes leave **4.06** joint bits but only **1.75** summed per write.
- **Clear, and only the last write survives.** Cleared before each write, all **160** producers keep exactly the last write's **2 bits** in the noiseless partition. Every intact producer holds more.
- **The causal link is measurable.** The state before the last write is recovered from the state after it plus the last event with $R^2$ **0.76–1.00**, and only **0.01–0.13** with the link cut.
- **State-dependent steps reshape the geometry.** Only GRU and LSTM discharge through modes with an angle (**71%** and **72%** of the variance), and only in them do later events reshape earlier ones (15.5% and 13.9%, against at most 1.5% elsewhere).
- **Circuits, exactly.** The leaky memory is a sampled RC circuit, and each gated step is a switched RC step given its gates (to $5\times10^{-14}$ in simulation). The delta-rule write $I-\beta kk^\top$ is a generalized Householder transformation, nonexpansive exactly for $0\le\beta\le2$.

<p align="center">
  <img src="assets/fig21-causal-buildup.png" width="88%" alt="Figure 21: causal build-up across the sixteen shared-coordinate variants.">
</p>
<p align="center">
  <img src="assets/fig14-nested-states.png" width="80%" alt="Figure 14: reachable states of a linear memory for signed writes, copies inside copies.">
</p>
<p align="center"><sub><b>Figures 21 and 14.</b> Causal build-up across 160 producers in nine families, and the self-similar geometry it leaves: each state is the previous state scaled by |ζ|, rotated by ψ, plus the newest write.</sub></p>

### (iii) Evidence and order are two parts of one frequency response

For a leaky memory with pole $\alpha$ over a long session, the evidence about a sign rotating at frequency $\Omega$ is

```math
n_{\mathrm{eff}}(\Omega)\;=\;\operatorname{Re}\frac{1+\alpha e^{-i\Omega}}{1-\alpha e^{-i\Omega}}\;=\;1+2\,\delta(\Omega),
```

which is one round for the newest write plus twice the group delay $\delta$ (Prop. 8). The imaginary part depends only on
earlier writes, so it exists only because the response is causal.

- **A conserved budget.** For any weights on $j$ rounds, the evidence summed over the $j$ harmonics equals $j$ (Prop. 7). All of it lands on a constant sign *only* under equal weights, and equal weights erase order.
- **Collisions are polynomial roots.** Two histories reach the same state exactly when the pole is a root of their difference polynomial, whose coefficients lie in $\lbrace -1,0,1\rbrace$ (Prop. 10). A unit-circle pole off every collision root separates all histories. At $e^{i75^\circ}$, **8.00 bits** survive eight blanks at noise 0.1, against **4.56** for the best pair of RC poles, but that pole carries only 0.38 rounds of evidence where summation carries 7.00.
- **Reduced circuits lose bits in the write, not the discharge.** For GRU and LSTM, single-pole and FIR models forecast **2.83** and **3.33** of the observed **7.71** and **7.50** bits. Carried from the true post-write state, the linear discharge keeps 7.89 and 7.81 bits, and a state-dependent write forecasts **6.87** and **7.17**.

<p align="center">
  <img src="assets/fig17-poles-evidence-vs-order.png" width="92%" alt="Figure 17: constructed poles on the z-plane coloured by bits kept, and the exchange between evidence and order.">
</p>
<p align="center"><sub><b>Figure 17.</b> Poles on the z-plane, coloured by the bits of eight they keep after eight blanks (left), and the exchange between evidence about a constant sign and history kept (right).</sub></p>

---

## What was tested

| Experiment | Units | What is measured |
|---|---|---|
| Gaussian handoff | 10 seeds × 3 core memories × 2 lengths × 4 retentions | Receiver gain, session sign, earlier round signs |
| Shared-coordinate identification | 160 frozen producers (16 variants of 9 families) | Source information in a 32-coordinate export |
| Poles with an angle | 10 seeds at each of 42 poles and banks, plus 145 real-pole pairs | Joint information and evidence about a constant sign |
| Causal build-up and discharge poles | The same 160 producers | Recovery of the previous state; discharge poles via matrix pencil |
| Tagged distillation | 6 paired GRU preparations × 14 adaptations | State information, answer information, log loss, exact recall |
| Spreading-code forecast | 50 trained producers, 60 code-defined references | Forecast against observed information under reset schedules |
| Spreading-code acquisition | 10 seeds × 4 conditions per architecture | Accuracy on independent, graded and redundant sources |

**Memory families:** leaky reference (RC), summation, uniform average, decay bank, Hebbian, Kimi Delta Attention (KDA),
selective SSM, attention, GRU and LSTM, plus a transformer student and a frozen pretrained Mamba-130M pilot.

**Scope.** The results come from separate controlled experiments, each with its own source and readout, on synthetic
sources with exact entropies. They establish neither an information capacity of any architecture in unrestricted use nor
a scaling law for natural language. Section 8 of the paper states the limits in full.

---

## Roadmap

- [x] **v1.1**: preprint with main text and proofs of all propositions ([Zenodo](https://zenodo.org/records/24563326))
- [ ] **v1.2**: full paper, including Appendices B–E
- [ ] Code and replication package: training and analysis code, result rows, producer codebooks, student datasets

Watch or star the repository to be notified when the code lands.

## Citation

If you use this work, please cite it:

```bibtex
@misc{ibrahimosman2026informationecho,
  title     = {Information Echo: State Recoverability in Memory as Channels},
  author    = {Ibrahim Osman, Ameer M. and Osman, Amjad},
  year      = {2026},
  publisher = {Zenodo},
  version   = {1.1},
  doi       = {10.5281/zenodo.24563326},
  url       = {https://doi.org/10.5281/zenodo.24563326}
}
```

The DOI above pins v1.1. To always cite the latest version, use the concept DOI
[10.5281/zenodo.24406358](https://doi.org/10.5281/zenodo.24406358).

## License

The authors' paper, figures, code, data and weights are released under the
[GNU General Public License v3.0 only](https://www.gnu.org/licenses/gpl-3.0.html) (GPL-3.0-only).
Third-party material retains its own licence.
