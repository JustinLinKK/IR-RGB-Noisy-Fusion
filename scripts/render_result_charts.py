"""Regenerate public/camera result charts from the frozen aggregate measurements."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LIGHTS = ['normal', 'poor_light', 'no_light']
LIGHT_LABELS = ['Normal', 'Poor light', 'No light']
CASES = ['original', 'rgb_noisy', 'ir_noisy', 'both_noisy']
METHODS = ['classical', 'original_dvn', 'proposed']
LABELS = ['Classical', 'Original DVN', 'Proposed']
COLORS = ['#4f6cb5', '#9b6b55', '#00847b']


def main():
    out = ROOT / 'docs/figures'
    for population in ['camera', 'public']:
        scores = []
        for name in ['detection_summary.jsonl', 'quality_summary.jsonl']:
            rows = map(json.loads, (ROOT / 'results/frozen' / (population + '_scores') / name).read_text().splitlines())
            scores.append({(r['group'], r['noise_case'], r['method']): r for r in rows})
        for metric, title, ylabel in [('map50', 'Fruit detection', 'mAP50 (%)'), ('psnr', 'Nonfruit fusion quality', 'PSNR (dB)'), ('ssim', 'Nonfruit structure agreement', 'SSIM')]:
            fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
            xs = np.arange(4)
            for ax, light, label in zip(axes, LIGHTS, LIGHT_LABELS):
                for j, (method, method_label, color) in enumerate(zip(METHODS, LABELS, COLORS)):
                    index = 0 if metric == 'map50' else 1
                    prefix = 'main/' if index == 0 else 'nonfruit/'
                    values = [scores[index][prefix + light, case, method][metric] * (100 if metric == 'map50' else 1) for case in CASES]
                    ax.bar(xs + (j - 1) * .24, values, .23, color=color, label=method_label)
                ax.set_title(label)
                ax.set_xticks(xs, ['Original', 'RGB noise', 'IR noise', 'Both'], fontsize=9)
                ax.grid(axis='y', alpha=.2)
                ax.set_axisbelow(True)
                if metric == 'map50':
                    ax.set_ylim(0, 100)
                if metric == 'ssim':
                    ax.set_ylim(0, 1)
            axes[0].set_ylabel(ylabel)
            fig.suptitle(('Withheld camera blocks' if population == 'camera' else 'Public validation') + ' — ' + title, fontsize=14)
            fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False)
            fig.tight_layout(rect=[0, .1, 1, .93])
            for ext in ['png', 'pdf']:
                fig.savefig(out / (population + '_' + metric + '.' + ext), dpi=180)
            plt.close(fig)
    print('RESULT_CHARTS_RENDERED_FROM_UNCHANGED_METRICS')


if __name__ == '__main__':
    main()
