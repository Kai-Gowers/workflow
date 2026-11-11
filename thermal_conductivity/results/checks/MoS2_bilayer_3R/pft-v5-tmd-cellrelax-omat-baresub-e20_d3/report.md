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
| mscan_m32 | 4 | 0.03 | 6.0 | 32 | 2130 | 148.3 | +26.31% | kappa_RTA_sheet300_projected=117.4 |
| mscan_m48 | 4 | 0.03 | 6.0 | 48 | 2130 | 153.9 | +31.08% | kappa_RTA_sheet300_projected=122 |
| mscan_m64 | 4 | 0.03 | 6.0 | 64 | 2130 | 158.4 | +34.95% | kappa_RTA_sheet300_projected=125.4 |
| mscan_m80 | 4 | 0.03 | 6.0 | 80 | 2130 | 160.3 | +36.51% | kappa_RTA_sheet300_projected=126.7 |
| mscan_m96 | | | | | | missing | | |
| mscan_rep2_m32 | 2 | 0.03 | 6.0 | 16 | 2130 | 137.2 | +16.83% | kappa_RTA_sheet300_projected=113.3 |
| mscan_rep2_m48 | 2 | 0.03 | 6.0 | 24 | 2130 | 146.2 | +24.50% | kappa_RTA_sheet300_projected=119.1 |
| mscan_rep2_m64 | 2 | 0.03 | 6.0 | 32 | 2130 | 152.4 | +29.78% | kappa_RTA_sheet300_projected=122.9 |
| mscan_rep2_m80 | 2 | 0.03 | 6.0 | 40 | 2130 | 155.1 | +32.14% | kappa_RTA_sheet300_projected=124.1 |
| mscan_rep2_m96 | | | | | | missing | | |
| rscan_m96 | 4 | 0.03 | 6.0 | 96 | 2130 | 125.6 | +7.02% |  |
| rscan_m128 | 4 | 0.03 | 6.0 | 128 | 2130 | 126.1 | +7.39% |  |
| rscan_m160 | 4 | 0.03 | 6.0 | 160 | 2130 | 125.4 | +6.85% |  |
| rscan_rep2_m96 | 2 | 0.03 | 6.0 | 48 | 2130 | 123.8 | +5.41% |  |
| rscan_rep2_m128 | 2 | 0.03 | 6.0 | 64 | 2130 | 124.7 | +6.19% |  |
| rscan_rep2_m160 | 2 | 0.03 | 6.0 | 80 | 2130 | 124.4 | +5.99% |  |

## q-mesh scan at 300 K (projected FC2): primitive vs 2x2 repeat on the same q-point set

| n (primitive) | prim LBTE | prim RTA | rep2 LBTE | rep2 RTA | rep2/prim − 1 (LBTE) |
|---|---|---|---|---|---|
| 32 | 148.30 | 117.43 | 137.17 | 113.29 | -7.50% |
| 48 | 153.89 | 121.98 | 146.17 | 119.06 | -5.02% |
| 64 | 158.44 | 125.35 | 152.37 | 122.89 | -3.83% |
| 80 | 160.27 | 126.70 | 155.14 | 124.06 | -3.20% |
| 96 | - | - | - | - |  |
