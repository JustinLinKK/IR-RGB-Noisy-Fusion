# Third-party notices and attribution

The repository's existing [Apache-2.0 LICENSE](LICENSE) is preserved. Third-party materials retain their own licenses and attribution; the project license does not relicense them.

- **POSTECH RGB–NIR dataset and HSVNet teacher:** Jinnyeong Kim and Seung-Hwan Baek, *Pixel-aligned RGB-NIR Stereo Imaging and Dataset for Robot Vision*, CVPR 2025, [paper/project](https://divisonofficer.github.io/project_page_Pixel_aligned_RGB_NIR_Stereo/), [code](https://github.com/divisonofficer/Pixel_aligned_RGB_NIR_Stereo), [dataset](https://huggingface.co/datasets/DivisonOfficer/Pixel-aligned_RGB-NIR_stereo_dataset). The recorded teacher source revision is `8215f4d31d588c3c06e75ec6959b75474002bb7e`; the expanded public source metadata records dataset revision `9feec7ce89d54063fcb6402a58888c1845bc2ed4`. The copied teacher snapshot has no license file; no additional redistribution grant is asserted here. Teacher code and weights are included as attributed experiment assets, and derived images preserve source provenance.
- **Original DVN:** the supplied upstream Apache-2.0 license is retained at `assets/vendor/dvn/LICENSE`. The original checkpoint is a comparison baseline, separate from POSTECH HSVNet and from our proposed model. Coordinate/channel adapters are in `ir_fusion_denoise/baselines.py`.
- **Ultralytics YOLO:** installed Ultralytics and YOLO11-derived checkpoints retain their upstream AGPL-3.0 or applicable commercial-license terms. The installed AGPL text is copied to `assets/licenses/ULTRALYTICS_AGPL-3.0.txt`. See [Ultralytics licensing](https://www.ultralytics.com/license). Public training, initialization hashes, model selection and three-class channel adaptation are recorded under `provenance/detector/`.
- **Open Images V6:** official human bounding-box annotations are attributed to [Open Images](https://storage.googleapis.com/openimages/web/download_v6.html). Image licenses vary; each selected photograph's author, title, original URL, landing page and license are retained in `data/public/detector/source/train-attribution.jsonl` and `val-attribution.jsonl` after extraction. Grayscale and synthetic-IR derivatives are marked as modifications. The public fusion manifest maps each derivative back to its source image ID/hash. Do not discard these attributions when redistributing a subset.
- **Captured validation data:** v11 contains the project team's captured images, reviewed annotations, validity masks and explicit synthetic variants. Its active manifest, source hashes, calibration/registration records and quality categories remain intact. The original raw videos and dense curation working arrays are not required for the published ML replay and are not bundled as training data.

## Citation

```bibtex
@inproceedings{kim2025pixelnir,
  author = {Jinnyeong Kim and Seung-Hwan Baek},
  title = {Pixel-aligned RGB-NIR Stereo Imaging and Dataset for Robot Vision},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year = {2025},
  url = {https://arxiv.org/abs/2411.18025}
}
```
