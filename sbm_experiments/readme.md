SBM experiment code
Searched hyperparameters reported in: `hyperparameters_sbm.csv`

Data: N=150, K=5 contiguous blocks [15,20,30,40,45], D=10, subspace dim 4,
sigma=0.5 (cluster noise), independent_weight=0.25 (each cluster's subspace
basis is 0.75 shared + 0.25 an independent draw), no burst outliers.
See `sbm_data.py`. 20 held-out test sequences per walk_std (seeds 20-39),
shared across both panels since only walk_std varies the data.

`hyperparameters_sbm.csv` has two panels (see its `panel` column):
- `walk`: left plot panel, walk_std in {0, 0.05, ..., 0.30}. Each method
  tuned per walk_std on train seeds 0-9 (max mean train ARI, ties -> smallest
  values), 7 points per axis; OSC, BD-OSC, WTV-SSC all max_iter=100:
  - OSC:     lambda_1, lambda_2 in logspace(-3,1,7)
  - BD-OSC:  lambda_1, lambda_2 in logspace(-3,1,7); gamma_1=0.01, p=1.1 fixed
  - WTV-SSC: lambda_1, lambda_2 in logspace(-3,1,7); block_size in {2,3,4,5,8,10,12}
  - TKSS:    d in {1,2,3,4,5,6,8}; lam in logspace(-2,1,7); s in {1,2,3,4,6,8,12}
  - DP-NCut: on the Gram matrix Y^T Y, no hyperparameters
- `blocksize`: WTV-SSC only, FIXED lambda_1=0.1/lambda_2_row_ref=1 (not
  tuned), block_size swept (1-8, 10, 12, 15; b=1 is OSC's first-order
  difference), walk_std in {0, 0.10, 0.20, 0.30} (right plot panel).

`cluster_sbm.py` re-runs every row and prints reproduced vs recorded test ARI.


