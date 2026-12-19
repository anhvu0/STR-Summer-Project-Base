# old_runs: archived evidence (git-ignored, local only)

Each subfolder is a dated, read-only snapshot taken before work that could overwrite it.
Never edit inside a snapshot. To use a file, copy it out. `git clean -x` would delete this folder.

## 2026-12-19_pre_fix_snapshot

Taken at commit 6fd185c (branch revision-2026-07-braess), before the plan.md code fixes and the NYC retrain.
`MANIFEST.sha256` lists every file (7,460); verify with `cd <snapshot> && sha256sum -c MANIFEST.sha256`.

| Subfolder | Source | Why |
|---|---|---|
| scratch_braess/{tripinfo,mappo_regret,duaiterate,duaiterate_bottleneck,duaiterate_fine} | `scratch_braess/*/` (git-ignored) | plan.md D2: 2,798 files, 289 with no copy in git |
| review_2026-12_runs | `tmp_review_2026-12/` (git-ignored) | plan.md section 8 runs 0-15 and Codex outputs |
| configurations/model | `configurations/model/` | all checkpoints before retraining (NYC r3 = paper checkpoint) |
| configurations/metrics | `configurations/*.csv*` | training logs; the retrain truncates rl_episode_metrics.csv (plan.md D1) |
| configurations/rou | `configurations/rou/` | route files as last written |
| nyc_reproduce/{results,artifacts} | `Selfless_routing/reproduce/` | NYC trip files and artifacts behind the published table (P12) |
| paper_images | `Selfless_routing/Images/` | includes nyc_training.pdf, the only record of the lost NYC log (D1) |
