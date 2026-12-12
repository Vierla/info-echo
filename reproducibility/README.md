# Information Echo

## Reproduce the checkpoint and measurement checks

Use a Linux CPU host with Python 3.12. The six workers share the saved model inputs. A GPU and a parent checkout are unnecessary. From this directory, install the locked versions in a new environment and run the checks.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-lock.txt
sh reproduce.sh
```

The tested environment was built with `uv venv --python /usr/bin/python3 env` and `uv pip install --python env/bin/python --torch-backend cpu -r requirements.txt`. The lock records the versions installed. A clean CPU run took about one minute on the audit host. After installation the checks use local files only. Run without Python optimisation so assertions are enabled.

The script verifies MANIFEST.sha256, runs the controls, evaluates frozen networks and writes to recomputed/. Repeated runs replace only this output. The scripts compare against the original measurements and against reference/. If the sibling paper directory is present they check table bodies as well. Floating-point rounding can vary across platforms, including greedy ties. A mismatch stops the run for inspection.

## What is checked

* **checks/replay.py** constructs the eight-bit flip channel independently from all bit patterns. It checks constant, identity and parity readings, then evaluates all 240 final networks and 24 random initialisations. The model code and weights are shared with the study. The posterior calculation is a separate implementation. The legacy column recreates the original random stream, including cache draws. The balanced calculation visits every received table in each public order four times with independent Gaussian noise. The answer classes are enumerated exactly. The four adds columns are numerical repeats, and se is their sample standard deviation divided by two.
* **checks/routes.py** enumerates the previous-token distribution for queries 2 through 4. It averages over earlier tokens under the prepared receiver and uses the clean-symbol channel. The order field indexes lexicographic permutations from zero. It also reconstructs all 72 fixed-table records at updates 0, 500 and 1000. Recall starts at the zero state with no writes and feeds back greedy answers. The separate loss supplies previous true tokens. It checks tensor equality between the two cleared runs of each seed at both saved updates.
* **checks/imprint.py** measures the share of the GRU state energy that varies across received tables at fixed order. It reconstructs the ten fresh-content arms and the initial baseline. This is the source for the imprint column of Table 16.
* **checks/records.py** checks 104,652 clock records, the paired endpoints, frozen and scheduled-reset readings, the 25,920 Gaussian evaluation records, the 2,640 corrected historical-fact bounds, kernel detections, calibration ratios and additional student families. The calibration coefficients are evaluated from archived conversions. Fitting the isotonic maps again is outside this command.
* **checks/table.py** builds Tables 6 and 10. Its cache-plus-answers column uses the archived joint read. **checks/summary.py** intersects absolute information intervals with the known bounds for display. It leaves the original summaries and signed intervals intact. **checks/manuscript.py** compares the printed data with source measurements, including each seed in Table 11.
* **claims.tsv** connects the central statements with their evidence, assumptions and limitations. Appendix F maps the remaining figures and tables. Model aliases are archived-gru for GRU, tiny-jepa for JEPA-style GRU, tiny-bert for attention and tiny-rnn for vanilla RNN.

## Provenance and scope

The data/ and results/ directories contain saved inputs and outputs. The original 695-file deposit was materialised and checked against provenance/original-manifest.sha256 before changes. MANIFEST.sha256 is the authoritative manifest for this package. The original manifest is retained as history.

The public copy replaces local machine paths with relative labels and omits wall-clock timestamps from the GRU metadata. Elapsed times, model hashes and observations remain available. The Gaussian reanalysis summary keeps the sections relevant to this preprint. Its source IDs refer to historical inputs outside the package, except for the explicitly named data file. The legacy figure scripts omit panels for other studies. The two analysis notes under results/ describe the supplied tables.

Run `python -B paper-anc/figgen/appendixB.py` to rebuild the Appendix D access and self-teaching figure inputs under recomputed/figures/. The [additive fit instructions](results/compose/README.md) check the write weights separately.

Paths in the roundwise and round-referenced code were adjusted for local use. Missing JEPA preparation checkpoints were recovered from the same project. The fixed-table run source in provenance/tagged_learning.py differs from the analysis import copy only in two documentation paths. The SHA-256 of students-step1000.pt in experiment/roundwise/inputs/raw/tagged-students-dense/checkpoints/ matches provenance/fixed-summary.json. The historical greedy scoring script was unavailable. The supplied evaluator reconstructs its reported values from the saved weights. The training metadata and timing record apply only to the original GRU campaign.

The reset campaign was a pilot. Its GRU summary export failed at a structural-state step. The original exporter explicitly set prediction_accepted to null for the recovered rows. The 2,640 GRU observations match provenance/recovered-gru-switching.json. No observations are filtered by that field. Teacher qualification failed for seeds 5002, 5006 and 5007. Both inclusive and qualified-only results are reported.

This package supports checkpoint replay and analysis of stored measurements. It does not regenerate every training campaign. Gaussian session identifiers are unavailable for a disjointness audit. Original scripts under paper-anc/, experiment/ and provenance/ include historical paths, legacy table formats and dependencies from the research environment. They are supplied for inspection. Use reproduce.sh for the tested workflow. In particular, legacy figure scripts can target older paper layouts. The manuscript uses the figure inputs shipped with its own source. The Lean sources are included without a fresh compilation claim.

## Licence and attribution

The authors' paper, figures, code, data and weights are released under the [GNU General Public License version 3 only](LICENSE) (GPL-3.0-only). Third-party materials retain their own licences.

The kernel implementation r2_fdiv.py documents its adaptation of Google Research f_divergence_tests and the upstream revision. Its upstream Apache 2.0 terms are included in [provenance/Apache-2.0.txt](provenance/Apache-2.0.txt).
