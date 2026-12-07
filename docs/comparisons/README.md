# Four-method comparisons

Columns are the no-added-noise POSTECH teacher reference, original DVN, traditional fusion and the proposed ML model. All views share native coordinates and use identical inputs per corruption case. Teacher panels carry the recorded fruit ground-truth boxes; method panels show the same frozen YOLO detector at confidence 0.25. Nonfruit panels show masked PSNR/SSIM. Teacher targets are model-generated pseudo-references; annotations are model-assisted and not human-certified.

The six source IDs were fixed before candidate validation, using prior-release representatives and the native-resolution rule recorded in the selection configuration. They do not select the new checkpoint. The index binds every native output to its frozen prediction record and checkpoint. Black RGB is synthetic, and the camera split shares sessions/specimens.

[Source/output ledger](comparison_index.json)

## Fruit — No added noise

![fruit_original_lighting_grid](fruit_original_lighting_grid.png)

[PDF](fruit_original_lighting_grid.pdf)

## Fruit — RGB noise

![fruit_rgb_noisy_lighting_grid](fruit_rgb_noisy_lighting_grid.png)

[PDF](fruit_rgb_noisy_lighting_grid.pdf)

## Fruit — IR noise

![fruit_ir_noisy_lighting_grid](fruit_ir_noisy_lighting_grid.png)

[PDF](fruit_ir_noisy_lighting_grid.pdf)

## Fruit — Both sensors noisy

![fruit_both_noisy_lighting_grid](fruit_both_noisy_lighting_grid.png)

[PDF](fruit_both_noisy_lighting_grid.pdf)

## Nonfruit — No added noise

![nonfruit_original_lighting_grid](nonfruit_original_lighting_grid.png)

[PDF](nonfruit_original_lighting_grid.pdf)

## Nonfruit — RGB noise

![nonfruit_rgb_noisy_lighting_grid](nonfruit_rgb_noisy_lighting_grid.png)

[PDF](nonfruit_rgb_noisy_lighting_grid.pdf)

## Nonfruit — IR noise

![nonfruit_ir_noisy_lighting_grid](nonfruit_ir_noisy_lighting_grid.png)

[PDF](nonfruit_ir_noisy_lighting_grid.pdf)

## Nonfruit — Both sensors noisy

![nonfruit_both_noisy_lighting_grid](nonfruit_both_noisy_lighting_grid.png)

[PDF](nonfruit_both_noisy_lighting_grid.pdf)

## Dark-orange classification failure

The dark fruit row contains an orange, confirmed against original camera RGB frame 495. The model input remains constant-zero RGB plus captured IR. An apple prediction is a classification error, highlighted in red when its box overlaps the orange ground truth at IoU >= 0.5. Ground truth and predictions are unchanged. The separate dark-only apple/banana study removes orange from its stated evaluation population; it does not correct this orange or replace the original three-class scores. See [the dark-only study](../DARK_CLASS_ABLATION.md).

## Individual native-coordinate strips

- [fruit_normal_original](fruit_normal_original.png)

- [fruit_normal_rgb_noisy](fruit_normal_rgb_noisy.png)

- [fruit_normal_ir_noisy](fruit_normal_ir_noisy.png)

- [fruit_normal_both_noisy](fruit_normal_both_noisy.png)

- [fruit_poor_light_original](fruit_poor_light_original.png)

- [fruit_poor_light_rgb_noisy](fruit_poor_light_rgb_noisy.png)

- [fruit_poor_light_ir_noisy](fruit_poor_light_ir_noisy.png)

- [fruit_poor_light_both_noisy](fruit_poor_light_both_noisy.png)

- [fruit_no_light_original](fruit_no_light_original.png)

- [fruit_no_light_rgb_noisy](fruit_no_light_rgb_noisy.png)

- [fruit_no_light_ir_noisy](fruit_no_light_ir_noisy.png)

- [fruit_no_light_both_noisy](fruit_no_light_both_noisy.png)

- [nonfruit_normal_original](nonfruit_normal_original.png)

- [nonfruit_normal_rgb_noisy](nonfruit_normal_rgb_noisy.png)

- [nonfruit_normal_ir_noisy](nonfruit_normal_ir_noisy.png)

- [nonfruit_normal_both_noisy](nonfruit_normal_both_noisy.png)

- [nonfruit_poor_light_original](nonfruit_poor_light_original.png)

- [nonfruit_poor_light_rgb_noisy](nonfruit_poor_light_rgb_noisy.png)

- [nonfruit_poor_light_ir_noisy](nonfruit_poor_light_ir_noisy.png)

- [nonfruit_poor_light_both_noisy](nonfruit_poor_light_both_noisy.png)

- [nonfruit_no_light_original](nonfruit_no_light_original.png)

- [nonfruit_no_light_rgb_noisy](nonfruit_no_light_rgb_noisy.png)

- [nonfruit_no_light_ir_noisy](nonfruit_no_light_ir_noisy.png)

- [nonfruit_no_light_both_noisy](nonfruit_no_light_both_noisy.png)
