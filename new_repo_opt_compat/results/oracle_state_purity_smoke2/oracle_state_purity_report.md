# NFA Internal State Purity vs. Baseline Randomness

- Split: `test_negative`
- Events analyzed: `60`
- Rare transitions analyzed: `18`
- Rare-transition source: `pair_frequency_q0.10_le_1`
- Lead-time definition: `t = -(lead_steps)` with `lead_steps=20`

## State-Latent Silhouette

- NFA silhouette: `0.743344`
- B3 (Naive ODE) silhouette: `-0.245934`
- Gap (NFA - B3): `0.989279`
- NFA shuffled-label control: `-0.250432 ± 0.035781`
- B3 shuffled-label control: `-0.476133 ± 0.078309`

## Rare-Transition Lead-Time (t-20 by default)

- NFA mean P(next|t-20): `0.481142`
- B3 mean P(next|t-20): `0.794070`
- NFA mean entropy spike: `0.003655`
- B3 mean entropy spike: `0.004422`

## Diagnostic

Diagnostic verdict: Evidence is mixed but leans toward NFA learning structured discrete logic. (votes=2/4, sil_gap=0.9893, nfa_vs_rand=0.9938, b3_vs_rand=0.2302, lead20_gap=-0.3129, entropy_spike_gap=-0.0008).

Question answered: Is the NFA learning discrete logic, or just a noisy ODE?
Diagnostic verdict: Evidence is mixed but leans toward NFA learning structured discrete logic. (votes=2/4, sil_gap=0.9893, nfa_vs_rand=0.9938, b3_vs_rand=0.2302, lead20_gap=-0.3129, entropy_spike_gap=-0.0008).
