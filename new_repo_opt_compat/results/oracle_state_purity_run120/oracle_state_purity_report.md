# NFA Internal State Purity vs. Baseline Randomness

- Split: `test_negative`
- Events analyzed: `120`
- Rare transitions analyzed: `2`
- Rare-transition source: `is_negative`
- Lead-time definition: `t = -(lead_steps)` with `lead_steps=20`

## State-Latent Silhouette

- NFA silhouette: `0.681559`
- B3 (Naive ODE) silhouette: `-0.260070`
- Gap (NFA - B3): `0.941629`
- NFA shuffled-label control: `-0.228833 ± 0.033602`
- B3 shuffled-label control: `-0.292021 ± 0.034246`

## Rare-Transition Lead-Time (t-20 by default)

- NFA mean P(next|t-20): `0.006105`
- B3 mean P(next|t-20): `0.001049`
- NFA mean entropy spike: `0.000773`
- B3 mean entropy spike: `0.000000`

## Diagnostic

Diagnostic verdict: NFA shows stronger discrete-logic structure than the Naive ODE baseline. (votes=4/4, sil_gap=0.9416, nfa_vs_rand=0.9104, b3_vs_rand=0.0320, lead20_gap=0.0051, entropy_spike_gap=0.0008).

Question answered: Is the NFA learning discrete logic, or just a noisy ODE?
Diagnostic verdict: NFA shows stronger discrete-logic structure than the Naive ODE baseline. (votes=4/4, sil_gap=0.9416, nfa_vs_rand=0.9104, b3_vs_rand=0.0320, lead20_gap=0.0051, entropy_spike_gap=0.0008).
