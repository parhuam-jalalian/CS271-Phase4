# Teacher Reliability in Synthetic-Data Filtering for Imbalanced Image Classification

**Parhuam Jalalian — CS 271, Fall 2026**

This project studies whether a teacher classifier with better minority-class
recognition selects more useful synthetic training images. It compares random
selection with confidence ranking by early and late teachers on imbalanced
Fashion-MNIST data. The experiment uses a conditional GAN, a separate real-data
teacher, and six controlled downstream training conditions. MLflow records the
experiments locally; no MLflow account or API key is needed.

## Files

| File | Purpose |
| --- | --- |
| [CS271_Phase4_Google_Colab_ParhuamJalalian.ipynb](CS271_Phase4_Google_Colab_ParhuamJalalian.ipynb) | Complete runnable source: training, evaluation, figures, logging, and export. |
| [CS271_Phase4_Paper_ParhuamJalalian.pdf](CS271_Phase4_Paper_ParhuamJalalian.pdf) | Final research paper with methods, measured results, limitations, and AI usage disclosure. |
| [requirements.txt](requirements.txt) | Matched logging packages installed by notebook Step 1. |
| [environment.json](environment.json) | Hardware and software versions recorded during the reported Colab execution. |

The notebook contains the full implementation. It does not require code from
earlier project phases or a separate helper script.

## Run in Google Colab

1. Download the `.ipynb` file above and open it in
   [Google Colab](https://colab.research.google.com/).
2. Select **Runtime → Change runtime type → T4 GPU → Save**.
3. Run **Step 1 only**, using the play button below its heading.
4. If Step 1 requests a restart, select **Runtime → Restart session** and wait
   for Colab to reconnect. Otherwise, continue directly.
5. Select **Runtime → Run all**. This runs **Steps 1–16**, including all training
   and the required evaluations.
6. Keep Colab connected until **Step 16** downloads
   `CS271_Phase4_Paper_Results.zip`.
7. Save the executed notebook using **File → Download → Download .ipynb**.

Colab supplies PyTorch, CUDA, NumPy, pandas, and Matplotlib. Step 1 installs the
matched MLflow, SQLAlchemy, and packaging versions; retain Colab's PyTorch/CUDA
pairing. `environment.json` records the reported run, rather than promising
identical behavior on every platform or future runtime.

## Data and experiment settings

The notebook automatically downloads the four official
[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) files and verifies
their checksums. No dataset upload or trained checkpoint is required to start.

- **Split seed:** 271; 1,000 training-origin validation images per class.
- **Minority classes:** T-shirt/top (0) and Shirt (6).
- **Imbalance ratios:** 10:1 and 50:1, with 4,000 retained images per majority
  class and 400 or 80 per minority class.
- **Training seeds:** 17, 42, and 271.
- **Conditions:** B0 real-only, B1 inverse-frequency loss weighting, B2 real-image
  oversampling, G0 random synthetic selection, and G1/G30 teacher-ranked selection
  using teacher checkpoints at epochs 1 and 30.
- **Complete grid:** 36 downstream classifiers, six cGAN fits, and six teacher
  trajectories. The original Phase 2 split fingerprint is checked before fitting.

The same frozen final classifiers undergo clean testing, six fixed noise,
contrast, and blur settings, qualitative error analysis, and inference timing
at batch sizes 1 and 256. The notebook exports predictions, checkpoints,
histories, figures, settings, verification reports, and a consistent MLflow
database copy. Large generated-pixel and sampling arrays remain in the runtime;
their generation settings and hashes are recorded.

## Outputs and rerunning

Output is saved under `/content/CS271_Phase4`. The first execution uses `formal/`;
later executions use separate `executions/<run ID>/formal/` directories.
Restarting the Python session retains local files, so earlier attempts are
preserved. To download completed results again, run **Step 16 only**.
To begin a separate reproduction after training has started, restart the session
and select **Run all**. Automatic recovery of interrupted training is not
implemented. Optional Drive backup is available in **Step 2**.

## Interpreting the results

The paper reports a completed Colab execution on a Tesla T4. Validation and clean
test scores are reported separately from corruption tests and inference timing.
Scores use three-seed means and sample standard deviations. Corruption settings
are averaged within seed before calculating the corresponding summary.

This execution reproduces a fixed design after an earlier project run had
already evaluated the original test holdout. The split and training protocol
were preserved; no tuning used the reported test or corruption scores.
It is not a newly unseen test set. Exact numerical equality across hardware,
PyTorch builds, and CPU random-number implementations is not guaranteed.
The paper states the remaining statistical and methodological limitations.
