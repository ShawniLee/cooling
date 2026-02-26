# Experiment Log: exp/timing-mdn-2comp-stable

## 1. Hypothesis
The failure of previous timing modules is due to multi-modal duration distributions (5 vs 500 steps) within individual states that latent features cannot separate.
A minimal 2-component MDN (Log-Normal) will accurately model these peaks while preserving the continuous resolution required for precise Timing Anomaly detection.

## 2. Methodology
Replaced single-component Weibull regression with a 2-component Mixture of Log-Normals.
Enforced strict numerical stability (clamping, Softplus, LogSumExp) to protect the ODE solver from gradient explosions.

## 3. Results & Verdict
[To be filled after execution]
