# Lookback: what an observer can recover of each earlier round

Run on 2026-12-06 by `experiment/lookback/lookback.py` (about 1.5 min on CPU). No model was trained. The script loads the
saved final weights of all 240 junction runs (4 models × 6 seeds × 5 objectives × intact/cleared teacher), plus each
model's prepared start. It recomputes the noiseless state at every round on all 24 orders × 256 received tables.

- **Observers:**
  - the greedy answers;
  - the last pre-question state (B4, read with noise SD 0.1 × the prepared RMS, the experiment's ruler);
  - both together;
  - for the attention encoder, the answers plus the prefix keys and values.
- **Conditioning:** every quantity conditions on the public write order, so "knowing the order" is built into every row.
- **Recovered bits of round t:** I(X; Z_t) − I(X; Z_t | V), the part of what round t holds that the observer also holds.
  It is reported for X = the received table G and X = the clean table F. The posterior over the 256 received tables is
  exact; the recording noise is averaged by Monte Carlo (128 draws per order).
- **`lookback-writes.csv`:** the bits the observer holds about each write, by write position (0 = oldest).

## First reading (cleared teacher, forward KL, means over 6 seeds, bits about F)

| Model | B4 state holds | Answers alone recover | Last state recovers | Per-write, oldest → newest (last state) |
|---|---:|---:|---:|---|
| GRU | 4.17 | 0.19 | 4.17 | 1.03, 1.04, 1.04, 1.05 (ceiling 1.06) |
| JEPA-style GRU | 3.04 | 0.07 | 3.04 | 0.72, 0.62, 0.65, 0.78 |
| Attention encoder | 1.68 | 0.02 | 1.68 (keys/values: 1.06 per write) | last token 0.37 per write; keys/values 1.06 |
| RNN | 0.41 | 0.00 | 0.41 | 0.01, 0.02, 0.08, 0.27 |

1. **Recurrent memories:** the last state recovers everything any earlier round still holds. Adding the answers adds
   nothing, so the last state screens off the history.
2. **Attention encoder:** the last token recovers only about a third of each write; the prefix keys and values recover
   all of it.
3. **Answers alone:** after cleared teaching, the answers recover almost none of it.
4. **How far back:**
   - the GRU reaches every write at its ceiling;
   - the RNN reaches about one write back;
   - the JEPA-style model sits in between, without a clean age order.

## Untrained arm (added 2026-12-06)
`lookback-untrained.csv`, `lookback-writes-untrained.csv`: `lookback.py --untrained`. The untrained network is the
same fresh initialization as roundwise/controls.py (seed stream "random-baseline/<model>"); recording noise on the
prepared network's ruler. Untrained last-state bits at B4: GRU 0.26, JEPA 0.23, attention last token 0.58 (cache
2.32), RNN 0.73.
