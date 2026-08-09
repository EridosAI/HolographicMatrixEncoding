# CD-1 SUMMARY — constructive cooperation, substrate-free

**CAMPAIGN COMPLETE.** 19:33 → 23:05 AWST, 2026-08-08 (~3.5 h of the 10 h cap).
Zero run failures; canonical files md5-verified untouched at start and close.

| Item | Verdict | Headline |
|---|---|---|
| Tier 0 — regime calibration | FROZEN: L=4, d=128, θ_max=0.1 | solo floor 0.474; cold-joint screen failed at every eligible config |
| Tier 1 — minimal-model call | **NULL-MINIMAL** | PD-25 − S-fair = **+0.176** [+0.166, +0.185], worse in 15/15 seeds |
| Tier 2 — fair-solo audit (original system) | **ORIGINAL-DEFLATES** | S-fair 0.0138 ≤ PD-25 0.0158 on the seed mean; PD beat fair solo in 1/3 seeds |
| Tier 3 — Branch N ladder | No rung fires | gap +0.33 → +0.27 → +0.30 → **+0.036**; shrinks 10×, never crosses zero |
| Tier 4 — stretch | rung-iv negative firmed | independent 15 seeds: +0.0350 [+0.0270, +0.0410] |

## The combined verdict (§7 matrix: NULL + ORIGINAL-DEFLATES)

**The constructive claim does not survive fair tuning anywhere tested tonight.**
In the minimal model — products of parameterized diagonal maps with fixed dense
mixing — adding unrelated targets to the shared parameterization always leaves
target 1 at or above its fully-tuned solo optimum, at every N, every helper
content, and every rung of reintroduced structure. On the original system's
validated K=1 pipeline, the Phase-D contrast reproduces against a *plain* solo
(3/3 seeds improve, ~40% relative) but deflates against a solo given the same
advantages the helpers implicitly provide: restarts, a small lr grid, and 3×
budget reach 0.0125–0.0145 without any helpers, matching or beating PD-25's
0.0121–0.0182. The helper continuation behaves like one more way of
re-optimizing the same problem — not like cooperation beyond what fair tuning
buys. This closes the thread as tested.

Two boundaries on that sentence, stated plainly:

1. **Scope.** The Tier-2 audit ran on the validated K=1 reimplementation (X1b
   lineage) as an internal contrast. Per the spec, before any conclusion about
   the published record is drawn, the designated follow-up (not run tonight) is
   retrieving the original CM3 mechanism runner from archive and repeating the
   contrast there. Published endpoints were context only, never the bar.
2. **The one seed.** In s42 PD-25 (0.0121) did land below S-fair (0.0142). The
   frozen call is by seed mean and 3/3 criterion, and the mean favors fair solo;
   a 1-in-3 flip is within what the within-seed S-fair spread (0.014–0.071
   across 15 tuned runs) would produce by tuning luck alone.

## What the minimal model established (Tiers 0/1/3/4)

1. **Direction is competition, not cooperation.** Interference grows with helper
   count (J-2 0.585 → J-25 0.709 → J-50 0.724; PD-5 0.643 < PD-25 0.706).
2. **It is content-blind and fully recoverable.** Random / orthogonal / copies
   within 0.008 of each other; removing helpers returns target 1 to its solo
   floor (C2: 0.5315 vs floor 0.5319) — a shared-capacity effect, not a
   landscape kick (matched kicks: no effect) and not a conditioning benefit.
3. **The solo floor is robust.** S ≈ S-fair ≈ S-cont ≈ S-kick (0.5305–0.5320)
   under lr grid, 5 restarts, 3× budget, extra steps, matched perturbations.
   The θ_max = 0.1 clamp creates the regime (all 6 eligible Tier-0 configs).
4. **Structure narrows but never flips the gap.** Reintroducing intensity
   readout, affine-tanh, structured mixing, and a 2D binned field collapses the
   penalty ~10× (to +0.035, firmed on 15 fresh seeds). Caveat: rung-iv
   near-parity comes from the solo baseline rising under the 36-bin readout
   (S-fair 0.43 vs 0.17 at rung iii), PD-25 stays ≈0.47.

## Figures (300 DPI)
- fig1_paired_differences.png — Tier-1 paired per-seed differences, 95% CIs
- fig2_improvement_vs_N.png — interference vs N, both floors below
- fig3_ladder.png — ladder levels + per-rung gap (incl. 15-seed repetition)
- fig4_tier2_audit.png — per-seed S-plain / PD-25 / S-fair bars, published
  value as context line only

## Where everything lives
research_log.md (append-only trail; every frozen interpretation logged before
its data existed) · metrics.json (every gated number; flock-guarded atomic
writes) · runs/ (checkpoints for every run incl. all 45 Tier-2 S-fair volumes)
· specs/SPEC_CD1.md (sha256 0713eebe…) · logs/review_findings.json (pre-spend
adversarial review: 3 MUST-FIX classes found and fixed before launch).
