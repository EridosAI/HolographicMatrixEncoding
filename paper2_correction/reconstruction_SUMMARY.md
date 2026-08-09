# CD-2 SUMMARY — fair-solo contrast on the original code: reconstruction attempted, not validated

**Campaign outcome: RECONSTRUCTION-FAILED at gate G2i → automatic fallback (option c).
No audit verdict was rendered on the original pipeline.** The correction note rests on
the CD-1 audit's honestly-stated scope, with the reconstruction attempt documented
below as supporting evidence. Campaign closed 2026-08-09; this document and
metrics.json are the self-contained supplementary record.

| Item | Outcome |
|---|---|
| Original runner recovery | **Impossible** — exhaustive search of the working archive, all backup archives, a 6.1 GB consolidated git-history bundle, and surviving session records: the script ran remotely, uncommitted, and was destroyed with the instance |
| Reconstruction assembled from | byte-exact original library (md5 `52850f93…`), the original target draws verbatim (`shared_targets.pt`, bit-exact to the seeded construction), log-pinned protocol |
| Gate G1 (step-0 fingerprint) | **PASS** — 0.7171932 vs logged 0.7172, relative error 9.5×10⁻⁶, all seeds |
| Gate G2i (early trajectory, per-seed 5%) | **FAIL** — 12/24 points outside band |
| Gate G2ii (endpoints, per-seed 25%) | PASS 6/6 |
| Gate G3 (published bracket + direction) | PASS — solo mean 0.0357 ∈ [0.021, 0.048]; helper-addition 0.0189 < solo (direction reproduces) |
| Main call (DEFLATES-CONFIRMED / ORIGINAL-SURVIVES / INDETERMINATE) | **NOT ADJUDICATED** — the frozen calls require a validated reconstruction; none exists |
| B-50 corollary | **NOT EVALUABLE** — requires a fair-solo baseline on the original code; no such runs were made |
| Fair-solo (S-fair) runs on the reconstruction | **None** — fallback forbids further runs after gate failure |

## Epistemic framing (for the correction note)

The audit was performed on a validated reimplementation that reproduces the
published contrast's shape; the original pipeline is unrecoverable; a
reconstruction was attempted and not validated. Concretely: the reimplementation
audit found that the Phase-D improvement over a plain solo encode reproduces
(3/3 seeds), but a solo baseline given restarts, a small learning-rate grid, and
3× budget reaches the same level without helper channels (means 0.0138 vs
0.0158) — the fair-tuning account. That finding is scoped to the
reimplementation; the reconstruction attempt below neither extends nor
contradicts it, because the reconstruction did not pass its validation gates and
no fair-solo baseline was run on it.

## The reconstruction attempt (documentation)

Assembled per the amendment: the original forward-model library byte-identical
to the published commit; the original target file verbatim (verified bit-exact
to its seeded construction); Phase A per the paper's protocol; Phase D per the
original run's own logs, which pin a **fixed 2000-iteration continuation
reported at the final state** — recovered from the surviving step traces.

**Why validation failed, and what that means.** The reconstructed trajectory
matched the original's initialization fingerprint exactly (G1) and landed inside
every 25% endpoint band (G2ii), reproducing the published directional contrast
(G3). It failed the per-seed 5% early-trajectory bands (G2i) for an instructive
reason: on the reconstruction stack, the three seed labels produced
**bit-identical runs** — the original's seed-to-seed spread did not come from
any seeded protocol element but from nondeterministic execution on its hardware
stack. That spread itself exceeds 5% between the original's own seeds, so no
deterministic reconstruction can pass per-seed 5% bands even in principle. Per
the frozen rules this is reported as evidence of an undocumented protocol
element (the effective randomness source), no gate-targeted fixes were
attempted, and the reconstruction is not used as an audit instrument.

**Protocol annotation for the earlier audit.** The log-pinned original Phase-D
continuation (fixed 2000 iterations, final-state reporting) retroactively
annotates the assumption the reimplementation audit had to log (3000 iterations
with patience, best-state reporting): the audit gave the helper continuation
*more* optimization budget than the original used, and applied its snapshot
convention symmetrically to both arms.

## Per-seed numbers

| Quantity | seed 42 | seed 123 | seed 456 | mean | published |
|---|---|---|---|---|---|
| Original Phase A final (solo) | 0.029462 | 0.030770 | 0.034527 | 0.0316 | 0.032 |
| Original Phase D final (+24 helpers) | 0.020022 | 0.019214 | 0.022916 | 0.0207 | 0.021 |
| Reconstruction Phase A final | 0.035707 | 0.035707 | 0.035707 | 0.0357 | — |
| Reconstruction Phase D final | 0.018865 | 0.018865 | 0.018865 | 0.0189 | — |

(Reconstruction values are identical across seed labels — see above. Best-state
diagnostics, ungated: Phase A 0.025052; Phase D 0.018141.)

Figure: `fig_cd2_reconstruction.png` — per-seed dot plot of the three sets
against the published means.

## Appendix — in-era evidence from related geometries (supporting context)

Two contemporaneous internal studies, run in the weeks after the original
mechanism experiments on related but smaller geometries, point the same
direction as the reimplementation audit. They are supporting context, not
audits of the published configuration:

- *Precision-robustness study* (April 2026; 8×8 targets, 32×64×16 volume),
  `coop_solving_SUMMARY.md` in the project's working archive: **"There is no
  cooperative precision benefit."** (N=8 was 625% worse than N=1 per channel;
  the interference-cancellation structure was present even at N=1.)
- *Cooperative-conditioning study* (April 2026; same family),
  `coop_conditioning/results/SUMMARY.md`: **"The worst-channel condition number
  does NOT improve with N."** (A bimodal split appears instead: a seed-dependent
  subset of channels becomes well-conditioned while the worst worsens.)

## Reproducibility

All gated numbers: `metrics.json` (reconstruction runs `recon_*`, gate record
`reconstruction_gates`, archive recon `stage0`). Original-side evidence integrity:
md5 manifests banked at spec time and re-verified at close (original log
`00d93657…`, target file `ef8149c5…`, library `52850f93…`, config `dcf71ecb…`).
Per-run final and best states are checkpointed. The read-only source archive was
verified untouched at open and close.
