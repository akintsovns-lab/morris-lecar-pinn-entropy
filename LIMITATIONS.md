# LIMITATIONS.md

English translation of the original Russian list of limitations (translated 17 Dec 2026 for the code package; meaning unchanged). D-xx refers to DECISIONS.md.

1. A single parametrization of the Morris–Lecar model (SNIC, class I); class II (Hopf) was not studied.
2. PINN reconstruction window of 1000 ms (D-05): near I_crit (critical slowing down, T ∝ (I − I_c)^(−1/2)) the window contains 0–2 spikes; the entropies on it are not equal to the entropies of the long window.
3. CPU only; small networks (2 layers × 20 neurons per segment), mixed precision (D-01).
4. Reduced scenario matrix (D-13) and PINN current grid (D-06).
5. The main PINN is transductive (I known, one network per current); generalization across currents was tested in a separate parametric experiment.
6. The PINN architecture was developed in pilots with access to the reference at four currents (D-14); the pilot logs were not kept.
7. The "rest" convention (SD < 0.1 mV → all entropies = 0, D-08) introduces a threshold: with reconstruction noise, rest windows are no longer "rest", and the direction of the entropy jump at the transition changes (AUC → 0), although ε by |slope| can remain small. The sensitivity to the threshold was checked only in an exploratory way (D-23).
8. The ODE-LSQ baseline was run on 5 masks of two conditions (D-19); with known parameters it is more accurate than the PINN — the advantage of the PINN with unknown parameters was not tested.
9. With n = 10 realizations and a large number of exact ties of ε (the detector returns one of a few grid intervals), the power of the Wilcoxon tests is limited; ties are treated as "no difference" by the pre-registered rule.
10. The parametric PINN (t, I) → (V, w) with the budget of the main protocol does not generalize across currents through the threshold (relL2 V at the test currents ≈ 0.14, w not recovered); the conclusions of the benchmark rest only on the transductive setting.
11. Under noise, the network without the physics residual left smaller fluctuations in the rest windows than the PINN and kept the direction of the WPE/SpEn jump; an advantage of the physics residual under noise is not shown in this benchmark (it exists without noise: accuracy of V and estimate of w).
