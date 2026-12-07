"""Build supplementary dark-only tables and plots from recorded Jetson predictions."""
from pathlib import Path
import csv
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'results/dark_ablation'
FIG = ROOT / 'docs/dark_ablation'
CASES = ['original', 'rgb_noisy', 'ir_noisy', 'both_noisy']
ARMS = ['A_all_3', 'B_retained_3', 'C_retained_2']
METHODS = ['classical', 'original_dvn', 'proposed']
NAMES = {'classical': 'Traditional', 'original_dvn': 'Original DVN', 'proposed': 'Proposed ML',
         'ir_only': 'IR-only control', 'postech_clean_reference': 'Clean teacher control'}


def main():
    m = json.loads((SRC / 'metrics.json').read_text())
    def mean(arm, method, metric='map50'):
        return 100 * sum(m[arm][method][c][metric] for c in CASES) / 4
    rows = []
    for arm in ARMS:
        for method in m[arm]:
            for case in CASES:
                q = m[arm][method][case]
                rows.append({'arm': arm, 'method': method, 'noise_case': case,
                             **{k: q[k] for k in ['images', 'gt', 'map50', 'map50_95', 'precision25', 'recall25', 'tp25', 'fp25', 'fn25']}})
    with (SRC / 'tables.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    x = np.arange(3)
    for i, method in enumerate(METHODS):
        vals = [mean(a, method) for a in ARMS]
        bars = ax.bar(x + (i - 1) * .24, vals, .22, label=NAMES[method], color=['#D49731', '#7A8490', '#2172B6'][i])
        ax.bar_label(bars, labels=[f'{v:.2f}' for v in vals], padding=3, fontsize=10)
    ax.set_xticks(x, ['A: all 112 images\n3-class outputs', 'B: 95 apple/banana images\n3-class outputs', 'C: same 95 images\napple/banana outputs'])
    ax.set_ylabel('mAP50 (%) — mean of four noise cases')
    ax.set_ylim(0, 100)
    ax.set_title('Dark fruit on Jetson: composition vs output restriction', pad=16)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.yaxis.grid(alpha=.2)
    ax.legend(ncol=3, loc='upper left')
    fig.subplots_adjust(bottom=.24, top=.86, left=.09, right=.98)
    fig.text(.5, .035, 'A → B changes images and class averaging. B → C isolates restriction on identical inputs.', ha='center', fontsize=10)
    for ext in ['png', 'pdf']:
        fig.savefig(FIG / ('map50_ablation.' + ext), dpi=200)
    plt.close(fig)
    table = ['| Method | A: all 112, three classes | B: 95, original outputs | C: same 95, two classes | B → C (pp) |', '|---|---:|---:|---:|---:|']
    for method in METHODS:
        a, b, c = [mean(arm, method) for arm in ARMS]
        table.append(f'| {NAMES[method]} | {a:.2f} | {b:.2f} | {c:.2f} | {c-b:+.3f} |')
    summary = '\n'.join(table)
    case_table = ['| Condition | Traditional mAP50 | DVN mAP50 | Proposed mAP50 | Proposed mAP50:95 | Proposed precision | Proposed recall |', '|---|---:|---:|---:|---:|---:|---:|']
    for case in CASES:
        q = m['C_retained_2']['proposed'][case]
        values = [m['C_retained_2']['classical'][case]['map50'], m['C_retained_2']['original_dvn'][case]['map50'], q['map50'], q['map50_95'], q['precision25'], q['recall25']]
        case_table.append('| ' + case.replace('_', ' ') + ' | ' + ' | '.join(f'{v*100:.2f}' for v in values) + ' |')
    controls = ['| Control | Full task A | Retained task B | Restricted task C |', '|---|---:|---:|---:|']
    for method in ['ir_only', 'postech_clean_reference']:
        controls.append('| ' + NAMES[method] + ' | ' + ' | '.join(f'{mean(a, method):.2f}' for a in ARMS) + ' |')
    cm = m['A_all_3']['proposed']['original']['localization']['gt_rows_pred_columns']
    confusion = ['| Ground truth | Predicted apple | Predicted orange | Predicted banana | Missed |', '|---|---:|---:|---:|---:|']
    for name in ['apple', 'orange', 'banana']:
        confusion.append('| ' + name + ' | ' + ' | '.join(str(cm[name][k]) for k in ['apple', 'orange', 'banana', 'background']) + ' |')
    timing = json.loads((SRC / 'timing/summary.json').read_text())
    assert timing['complete']
    speed = ['| Detector outputs | Median run FPS | Run range | Median run p50 latency (ms) | Median run p95 latency (ms) |', '|---|---:|---:|---:|---:|']
    for mode, label in [('full', 'Original three classes'), ('restricted', 'Apple/banana restriction')]:
        t = timing['modes'][mode]
        speed.append(f'| {label} | {t["median_fps"]:.2f} | {t["min_fps"]:.2f}–{t["max_fps"]:.2f} | {t["median_trial_latency_p50_ms"]:.2f} | {t["median_trial_latency_p95_ms"]:.2f} |')
    q = m['C_retained_2']['proposed']['pooled']
    doc = (ROOT / 'configs/dark_ablation_report_template.txt').read_text()
    replacements = {'SUMMARY_TABLE': summary, 'CASE_TABLE': '\n'.join(case_table), 'CONTROL_TABLE': '\n'.join(controls), 'CONFUSION_TABLE': '\n'.join(confusion), 'SPEED_TABLE': '\n'.join(speed), 'OPERATING_COUNTS': f'{q["tp25"]} TP, {q["fp25"]} FP and {q["fn25"]} FN across 380 observations; precision {q["precision25"]*100:.2f}%, recall {q["recall25"]*100:.2f}%', 'POOLED_AP': f'{q["map50"]*100:.2f}', 'MEAN_MAP95': f'{mean("C_retained_2", "proposed", "map50_95"):.2f}'}
    replacements.update(PROPOSED_A_MAP50=f'{mean("A_all_3", "proposed"):.2f}', PROPOSED_B_MAP50=f'{mean("B_retained_3", "proposed"):.2f}', PROPOSED_HEAD_DELTA=f'{mean("C_retained_2", "proposed") - mean("B_retained_3", "proposed"):+.3f}')
    for key, value in replacements.items():
        doc = doc.replace('{{' + key + '}}', value)
    assert '{{' not in doc
    (ROOT / 'docs/DARK_CLASS_ABLATION.md').write_text(doc)
    (FIG / 'summary_table.md').write_text(summary + '\n')
    print('DARK_REPORT_BUILT', len(rows), 'rows')


if __name__ == '__main__':
    main()
