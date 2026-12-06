For WTV-SSC, the lambda_2_row_ref is related to lambda_2 as follows: 
lambda_2 = f * lambda_2_row_ref, f = ||D_raw||_2 / ||D_raw's row||

The reason for this formulation is because when we normalize D_raw by spectral norm, this actually rescales lambda_2. To keep the grid search consistent along each axis, we search for lambda_2_row_ref, and then rescale lambda_2 accordingly.

Tables 1 (ballet) and 2 (surveillance): `cluster_ballet.py` / `cluster_surv.py`
rerun every row of the hyperparameters csv, then print, per (k, sigma) and
method, the test ARI mean and std (ddof=1) over all test matrices pooled
across folds (ballet: 3 folds x 12 = 36; surveillance: 2 folds x 24 = 48), and
the two-sided Welch t-test p-value (difference of means, not assuming equal
variances) of WTV-SSC
vs each baseline.
