# Matched comparison examples

Every fusion panel reproduces its frozen output-pixel hash. Representative images are selected at the median difference from the better baseline in each lighting/content group, using fruit recall at confidence 0.25 or nonfruit PSNR on both-noisy inputs. Separate worst-gap examples expose remaining failures. Original and single-sensor-noise panels reuse the normal representative source. Display selection happens after checkpoint freeze and never selects a model.

Green boxes are reviewed targets; blue boxes are fixed-detector predictions at confidence >=0.25. Black RGB is synthetic. The reference is a POSTECH model-generated pseudo-reference. [Source and selection ledger](examples.json).

## Fruit

### normal / both_noisy / median_gap

![normal / both_noisy / median_gap](fruit_normal_both_noisy_median_gap.png)

Source dec05__c01_r000831_i000831. [Vector PDF](fruit_normal_both_noisy_median_gap.pdf).

### normal / original / artifact_example

![normal / original / artifact_example](fruit_normal_original_artifact_example.png)

Source dec05__c01_r000831_i000831. [Vector PDF](fruit_normal_original_artifact_example.pdf).

### normal / rgb_noisy / artifact_example

![normal / rgb_noisy / artifact_example](fruit_normal_rgb_noisy_artifact_example.png)

Source dec05__c01_r000831_i000831. [Vector PDF](fruit_normal_rgb_noisy_artifact_example.pdf).

### normal / ir_noisy / artifact_example

![normal / ir_noisy / artifact_example](fruit_normal_ir_noisy_artifact_example.png)

Source dec05__c01_r000831_i000831. [Vector PDF](fruit_normal_ir_noisy_artifact_example.pdf).

### poor_light / both_noisy / median_gap

![poor_light / both_noisy / median_gap](fruit_poor_light_both_noisy_median_gap.png)

Source dec05__c07_r000502_i000502. [Vector PDF](fruit_poor_light_both_noisy_median_gap.pdf).

### no_light / both_noisy / median_gap

![no_light / both_noisy / median_gap](fruit_no_light_both_noisy_median_gap.png)

Source video_2026-12-05_18-55-19_777616__f0000495__fruit_black_v9__context_v9. [Vector PDF](fruit_no_light_both_noisy_median_gap.pdf).

### normal / both_noisy / worst_gap

![normal / both_noisy / worst_gap](fruit_normal_both_noisy_worst_gap.png)

Source dec05__c03_r000367_i000367. [Vector PDF](fruit_normal_both_noisy_worst_gap.pdf).

## Nonfruit

### normal / both_noisy / median_gap

![normal / both_noisy / median_gap](nonfruit_normal_both_noisy_median_gap.png)

Source video_2026-11-22_16-39-45_321548__f0006967. [Vector PDF](nonfruit_normal_both_noisy_median_gap.pdf).

### normal / original / artifact_example

![normal / original / artifact_example](nonfruit_normal_original_artifact_example.png)

Source video_2026-11-22_16-39-45_321548__f0006967. [Vector PDF](nonfruit_normal_original_artifact_example.pdf).

### normal / rgb_noisy / artifact_example

![normal / rgb_noisy / artifact_example](nonfruit_normal_rgb_noisy_artifact_example.png)

Source video_2026-11-22_16-39-45_321548__f0006967. [Vector PDF](nonfruit_normal_rgb_noisy_artifact_example.pdf).

### normal / ir_noisy / artifact_example

![normal / ir_noisy / artifact_example](nonfruit_normal_ir_noisy_artifact_example.png)

Source video_2026-11-22_16-39-45_321548__f0006967. [Vector PDF](nonfruit_normal_ir_noisy_artifact_example.pdf).

### poor_light / both_noisy / median_gap

![poor_light / both_noisy / median_gap](nonfruit_poor_light_both_noisy_median_gap.png)

Source video_2026-11-22_17-19-52_750499__f0005371__poor_light. [Vector PDF](nonfruit_poor_light_both_noisy_median_gap.pdf).

### no_light / both_noisy / median_gap

![no_light / both_noisy / median_gap](nonfruit_no_light_both_noisy_median_gap.png)

Source video_2026-11-22_17-15-31_317770__f0006859__no_light. [Vector PDF](nonfruit_no_light_both_noisy_median_gap.pdf).

### normal / both_noisy / worst_gap

![normal / both_noisy / worst_gap](nonfruit_normal_both_noisy_worst_gap.png)

Source video_2026-11-22_16-26-30_109414__f0005851. [Vector PDF](nonfruit_normal_both_noisy_worst_gap.pdf).
