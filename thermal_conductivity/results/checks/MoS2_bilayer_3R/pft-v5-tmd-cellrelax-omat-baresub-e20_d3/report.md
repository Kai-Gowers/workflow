# kappa validation checks: MoS2_bilayer_3R, pft-v5-tmd-cellrelax-omat-baresub-e20_d3

kappa_sheet at 300 K (nW/K), projected FC2 unless noted; rel = relative to base

| check | k3 | amp | cutoff | mesh | supercells | κ_sheet | rel | extra |
|---|---|---|---|---|---|---|---|---|
| base | 4 | 0.03 | 6.0 | 32 | 2130 | 117.4 | +0.00% | sheet300_raw=117.5 |
| amp0.01 | 4 | 0.01 | 6.0 | 32 | 2130 | 115.8 | -1.33% |  |
| amp0.02 | 4 | 0.02 | 6.0 | 32 | 2130 | 117.5 | +0.06% |  |
| cut8_k35 | 5 | 0.03 | 8.0 | 32 | 4622 | 117.2 | -0.17% |  |
| cut10_k35 | 5 | 0.03 | 10.0 | 32 | 6858 | 118.2 | +0.64% |  |
| cutnone_k34 | 4 | 0.03 | None | 32 | 4914 | 117.9 | +0.40% |  |
| cutnone_k35 | 5 | 0.03 | None | 32 | 7578 | 118.1 | +0.56% |  |
| cut6_k35 | 5 | 0.03 | 6.0 | 32 | 2130 | 117.1 | -0.28% |  |
| cut6_k36 | 6 | 0.03 | 6.0 | 32 | 2130 | 115.1 | -1.93% |  |
| lbte | 4 | 0.03 | 6.0 | 32 | 2130 | 148.3 | +26.30% | kappa_RTA_sheet300_projected=117.4 |
| wigner | 4 | 0.03 | 6.0 | 32 | 2130 | 117.7 | +0.22% | kappa_intra_sheet300_projected=117.6, kappa_inter_sheet300_projected=0.04743 |
| mesh60 | 4 | 0.03 | 6.0 | 20 | 2130 | 110.7 | -5.68% |  |
| mesh150 | 4 | 0.03 | 6.0 | 48 | 2130 | 122.2 | +4.04% |  |
| rep2 | 2 | 0.03 | 6.0 | 16 | 2130 | 113.5 | -3.34% |  |
