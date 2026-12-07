# Experiment provenance

The release JSON, camera/public selection records, frozen split, evaluation bindings and verification receipts identify the published proposed model and its results. Candidate tables preserve rejected runs as well as promoted ones; only one proposed fusion checkpoint is distributed.

`studies/` contains historical source/config/log snapshots. These audit files can retain original machine paths and initializer names that are now in the local research archive. They are not the portable execution entry points. Use the root REPRODUCE.md link and the supported `training`, `camera_training`, and `ir_fusion_denoise` modules to run fresh training or replay the released model.

The initial/extended studies used public-only fitting and selection. The later camera-adaptation amendment explicitly uses camera training/tuning blocks. Its evaluation blocks were excluded from those new updates and selection, but share scenes/specimens and were part of historically examined v11. Original data and annotations are unchanged.

Historical public-training protocols are under studies/baseline_public/. They describe the earlier public initialization and preserve its hashes; current launch recipes are configs/train_public.json and configs/camera_study.json.
