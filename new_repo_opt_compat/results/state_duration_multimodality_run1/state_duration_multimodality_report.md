# State-Duration Multimodality and Split Potential

## Step 1: Temporal-Latent Correlation Check

- Analysis split: `train`
- Events analyzed: `2953`
- States analyzed (min events/state=25): `43`
- Multimodal states (BIC 2-comp < 1-comp): `38`
- Multimodal event fraction: `0.9031`
- Weighted latent-vs-duration alignment accuracy (k=2): `0.6749`
- Weighted ARI (all states): `0.1628`
- Weighted ARI (multimodal states only): `0.1807`
- Separable event fraction within multimodal states: `0.2430`

## Step 2: Quantile-based 3-Class Timing Baseline

- Bins from `train` tau quantiles:
  - Class 0: `[0, 1.750000)`
  - Class 1: `[1.750000, 5.549995)`
  - Class 2: `[5.549995, +inf)`
- Evaluation split: `test_negative`
- Global majority accuracy / macro-F1: `0.3289` / `0.1650`
- State-majority accuracy / macro-F1: `0.7540` / `0.7542`
- Latent logistic-regression accuracy / macro-F1: `0.5796` / `0.5796`

## Recommendation

Recommended path: **MDN**
