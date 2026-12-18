# Table S1. SNIC verification criteria

| Criterion | Satisfied | Evidence |
|---|---|---|
| simple zero eigenvalue | yes | eigenvalues at the fold: 1.4e-17, -0.0985 ms^-1 |
| nondegenerate fold | yes | d2I/dV*2 = -0.1717 |
| transversal | yes | dF/dI = 0.05 |
| stable cycle above | yes | all nontrivial Floquet multipliers < 1 above I_SN (Poincare shooting) |
| orbit approaches SN | yes | minimum distance of the cycle to (V_SN, w_SN) decreases as I -> I_SN+ |
| period diverges | yes | free fit beta = 0.49990 +/- 2.1e-05 |
| no cycle below | yes | no sustained oscillation below I_SN in direct simulation from multiple initial conditions |
| Ic consistent | yes | |I_c(fit) - I_SN| = 2.0e-08 uA/cm^2 |

SNIC confirmed: True. Values from results/bifurcation.json.
