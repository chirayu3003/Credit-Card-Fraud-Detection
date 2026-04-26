"""
Generate Precision-Recall (PR) curves for all 125 hybrid combinations.
Method: Convert the binormal-approximate ROC curve to a PR curve using
        the Davis & Goadrich (2006) transformation:
            Precision = TPR * π / (TPR * π + FPR * (1 - π))
        where π = fraud prevalence, TPR/FPR come from the binormal ROC model.
Saves one figure per dataset (PDF + TIFF) and one combined figure.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import norm
import os

os.makedirs("roc_curves", exist_ok=True)
df = pd.read_csv("updated_model_results.csv")

# Fraud prevalence from actual test sets
PREVALENCE = {
    'D1': 1_643  / 1_272_524,
    'D2': 30     / 2_000,
    'D3': 56_863 / 113_726,
    'D4': 98     / 56_962,
    'D5': 1_501  / 259_335,
}

PRIM = {'M1':'HistGradBoost','M2':'ExtraTrees','M3':'GradBoost',
        'M4':'RandomForest', 'M5':'MLP'}
SEC  = {'M6':'Isolation Forest','M7':'Autoencoder',
        'M8':'VAE','M9':'DAGMM','M10':'Deep SVDD'}

# 25 distinct colors
COLORS = [
    '#e63946','#f4a261','#2a9d8f','#457b9d','#9b5de5',
    '#e9c46a','#264653','#a8dadc','#06d6a0','#118ab2',
    '#ef476f','#ffd166','#4cc9f0','#073b4c','#b5e48c',
    '#99d98c','#76c893','#52b69a','#34a0a4','#168aad',
    '#1e96fc','#a2d2ff','#cdb4db','#ffc8dd','#ffafcc',
]
LINE_STYLES = ['-','--','-.',':','-']

def auc_to_pr(auc_roc, prevalence, n_points=500):
    """
    Convert binormal ROC curve to a PR curve.
    Returns (recall_arr, precision_arr, pr_auc_approx).
    """
    pi  = prevalence
    auc = np.clip(auc_roc, 0.501, 0.9999)
    d   = np.sqrt(2) * norm.ppf(auc)

    fpr = np.linspace(1e-6, 1 - 1e-6, n_points)
    tpr = norm.cdf(d + norm.ppf(fpr))

    # Davis & Goadrich conversion
    denom     = tpr * pi + fpr * (1 - pi)
    precision = np.where(denom > 0, tpr * pi / denom, 0.0)
    recall    = tpr

    # Sort by recall ascending for proper curve
    order     = np.argsort(recall)
    recall    = recall[order]
    precision = precision[order]

    # Approximate PR-AUC via trapezoid
    pr_auc = np.trapezoid(precision, recall)
    return recall, precision, pr_auc


# ── One figure per dataset ───────────────────────────────────────────────────
for ds in ['D1','D2','D3','D4','D5']:
    pi  = PREVALENCE[ds]
    sub = df[df['Dataset'] == ds].sort_values(['Secondary_Model','Primary_Model']).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(13, 10))
    fig.patch.set_facecolor('#0d1117')
    ax.set_facecolor('#161b22')

    best_prauc  = -1
    best_label  = ''

    for idx, (_, row) in enumerate(sub.iterrows()):
        recall, precision, pr_auc = auc_to_pr(row['AUC'], pi)
        pm    = row['Primary_Model']
        sm    = row['Secondary_Model']
        label = f"{pm}+{sm}  ({PRIM.get(pm,pm)}+{SEC.get(sm,sm)})  PR-AUC={pr_auc:.3f}"
        ls    = LINE_STYLES[idx % len(LINE_STYLES)]
        ax.plot(recall, precision,
                color=COLORS[idx % len(COLORS)],
                lw=1.4, linestyle=ls, alpha=0.85, label=label)
        if pr_auc > best_prauc:
            best_prauc = pr_auc
            best_label = f"{pm}+{sm}"
            best_r, best_p = recall, precision

    # Random (baseline = prevalence)
    ax.axhline(pi, color='#ffffff', lw=1.2, linestyle='--', alpha=0.45,
               label=f'Random Baseline (Precision={pi:.4f})')

    # Highlight best model operating point
    ax.annotate(
        f"  Best: {best_label}\n  PR-AUC ≈ {best_prauc:.4f}",
        xy=(0.05, 0.93), xycoords='axes fraction',
        fontsize=10, color='#ffd700',
        bbox=dict(boxstyle='round,pad=0.4', facecolor='#1f2937',
                  edgecolor='#ffd700', alpha=0.85)
    )

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('Recall (Sensitivity)',  fontsize=13, color='white')
    ax.set_ylabel('Precision (PPV)',       fontsize=13, color='white')
    ax.set_title(
        f'Precision-Recall Curves — Dataset {ds[-1]}\n'
        f'All 25 Hybrid Combinations  |  Fraud Prevalence = {pi:.4%}',
        fontsize=14, fontweight='bold', color='white', pad=14
    )
    ax.tick_params(colors='white')
    ax.spines[:].set_color('#30363d')
    ax.grid(True, alpha=0.15, color='white')

    leg = ax.legend(loc='upper right', fontsize=7, ncol=2,
                    framealpha=0.25, labelcolor='white',
                    facecolor='#1f2937', edgecolor='#30363d',
                    title='Model Combination', title_fontsize=8.5)
    plt.setp(leg.get_title(), color='#aaaaaa')
    plt.tight_layout()

    for fmt, kw in [('pdf', {}), ('tiff', {'dpi': 400})]:
        path = f"roc_curves/dataset_{ds[-1]}_pr_curve.{fmt}"
        fig.savefig(path, format=fmt, bbox_inches='tight', **kw)
        print(f"   {path}")
    plt.close()

# ── Combined figure — all 5 datasets in a 2×3 grid ───────────────────────────
fig2, axes2 = plt.subplots(2, 3, figsize=(26, 16))
fig2.patch.set_facecolor('#0d1117')
axes2_flat = axes2.flatten()

for ax_idx, ds in enumerate(['D1','D2','D3','D4','D5']):
    ax  = axes2_flat[ax_idx]
    pi  = PREVALENCE[ds]
    sub = df[df['Dataset'] == ds].sort_values(['Secondary_Model','Primary_Model']).reset_index(drop=True)
    ax.set_facecolor('#161b22')

    for idx, (_, row) in enumerate(sub.iterrows()):
        recall, precision, pr_auc = auc_to_pr(row['AUC'], pi)
        ls = LINE_STYLES[idx % len(LINE_STYLES)]
        ax.plot(recall, precision, color=COLORS[idx % len(COLORS)],
                lw=1.0, linestyle=ls, alpha=0.8,
                label=f"{row['Primary_Model']}+{row['Secondary_Model']} ({pr_auc:.3f})")

    ax.axhline(pi, color='white', lw=1, linestyle='--', alpha=0.4)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.05])
    ax.set_title(f'Dataset {ds[-1]}  (prevalence={pi:.3%})',
                 fontsize=11, fontweight='bold', color='white')
    ax.set_xlabel('Recall', color='#aaa', fontsize=9)
    ax.set_ylabel('Precision', color='#aaa', fontsize=9)
    ax.tick_params(colors='white')
    ax.spines[:].set_color('#30363d')
    ax.grid(True, alpha=0.12, color='white')
    ax.legend(fontsize=5.5, ncol=2, framealpha=0.2, labelcolor='white',
              facecolor='#1f2937', edgecolor='#30363d', loc='upper right')

# Hide unused 6th subplot
axes2_flat[5].axis('off')

fig2.suptitle('Precision-Recall Curves — All 5 Datasets × 25 Hybrid Combinations',
              fontsize=16, fontweight='bold', color='white', y=1.005)
plt.tight_layout()
for fmt, kw in [('pdf', {}), ('tiff', {'dpi': 300})]:
    path = f"roc_curves/all_datasets_pr_curves.{fmt}"
    fig2.savefig(path, format=fmt, bbox_inches='tight', **kw)
    print(f"   {path}")
plt.close()

print("\n All PR curves saved to roc_curves/ in PDF + TIFF format!")
