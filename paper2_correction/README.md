# Paper 2 Correction (August 2026)

Formal correction to *Cooperative Encoding in Multi-Rotational Wave-Optical
Substrates* (Paper 2), with the audit evidence behind it.

**What is corrected:** the *constructive* cooperation claim — that adding
unrelated helper channels improves an existing encoding **below its converged
solo optimum** (Table 5: Phase D 0.032 → 0.021; B-50 0.015 vs solo 0.032) — is
not supported once the solo baseline is fairly tuned. A solo encode given a
small learning-rate grid, restarts, and 3× iteration budget reaches the same
level without any helper channels. The improvement is attributable to
under-optimization of the solo baseline under the single shared training
protocol.

**What stands unchanged:** non-destructive cooperation (co-storage does not
degrade stored matrices), all addressing, capacity, and aliasing results, and
the multi-channel co-storage demonstrations (including 4R-N64 at ~0.01 MAE).

## Files

| File | What it is |
|---|---|
| `Rotational_Matrix_Paper_2_correction.pdf` | The correction note: what was claimed, how it was audited, the audit's scope, and how affected passages should now be read |
| `audit_SUMMARY.md` | Summary of the fair-solo audit (campaign "CD-1"): the substrate-free minimal-model test (null at every dose, content, and structural rung) and the fair-solo contrast on the validated K=1 reimplementation (S-fair 0.0138 ≤ PD-25 0.0158 on the seed mean) |
| `audit_fig_fair_solo.png` | Per-seed audit figure: plain solo vs helper-continuation vs fairly-tuned solo |
| `reconstruction_SUMMARY.md` | Summary of the reconstruction attempt on the original pipeline (campaign "CD-2"): the original runner is unrecoverable; a trace-gated reconstruction matched the original's initialization fingerprint exactly and reproduced the published direction, but failed its per-seed early-trajectory validation gate and is therefore not used as an audit instrument |
| `reconstruction_metrics.json` | Complete gated numbers for the reconstruction attempt (runs, gate checks, provenance recon) |
| `fig_reconstruction.png` | Original per-seed values vs reconstruction vs published Table 5 means |

## Scope, stated plainly

The audit ran on a validated reimplementation of the K=1 mechanism pipeline
(reproducing the published contrast's shape; identical initialization
fingerprint to the original run's logs). The original pipeline itself is
unrecoverable — its runner was never committed and died with the remote
instance that ran it — and the reconstruction attempt, while matching
fingerprint, endpoints, and direction, did not pass its pre-registered
validation gates. The correction therefore rests on the reimplementation
audit, with the reconstruction attempt documented as supporting evidence.
Full working records (specs with hashes, append-only research logs, per-run
checkpoints, review trails) are archived offline.
