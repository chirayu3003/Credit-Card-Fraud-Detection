import os
os.environ["LOKY_MAX_CPU_COUNT"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import sys
import time
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, friedmanchisquare
from statsmodels.stats.contingency_tables import mcnemar
from sklearn.metrics import brier_score_loss

# Add ai ml project to path for imports
sys.path.append(os.path.abspath('ai ml project'))

from hybrid_model_pipeline import (
    Autoencoder, VAE, DAGMM, DeepSVDD, train_torch_model, get_torch_scores,
    BATCH_SIZE, PRIMARY_SAMPLE_SIZE, device, 
    IsolationForest, HistGradientBoostingClassifier, ExtraTreesClassifier,
    GradientBoostingClassifier, RandomForestClassifier, MLPClassifier
)

import warnings
warnings.filterwarnings('ignore')

def expected_calibration_error(y_true, y_prob, n_bins=10):
    bins = np.linspace(0., 1., n_bins + 1)
    binids = np.digitize(y_prob, bins) - 1
    bin_sums = np.bincount(binids, weights=y_prob, minlength=len(bins))
    bin_true = np.bincount(binids, weights=y_true, minlength=len(bins))
    bin_total = np.bincount(binids, minlength=len(bins))
    
    nonzero = bin_total != 0
    prob_true = bin_true[nonzero] / bin_total[nonzero]
    prob_pred = bin_sums[nonzero] / bin_total[nonzero]
    
    ece = np.sum(np.abs(prob_true - prob_pred) * (bin_total[nonzero] / len(y_true)))
    return ece

print("Loading excel file...")
excel_file = "half.xlsx"
df = pd.read_excel(excel_file)

# We want to fill in columns: 'KS Statistic', 'Brier Score', 'Expected Calibration Error (ECE)', 'McNemar Test', 'Friedman Test'
from scipy.stats import f as f_dist, rankdata
if 'Hybrid Combination' in df.columns and 'Accuracy' in df.columns:
    accuracy_pivot = df.pivot(index='Dataset', columns='Hybrid Combination', values='Accuracy').dropna()
    N = accuracy_pivot.shape[0]
    K = accuracy_pivot.shape[1]
    
    if N > 1 and K > 1:
        ranks_arr = np.zeros_like(accuracy_pivot.values)
        for i in range(N):
            # Rank descending (highest accuracy gets rank 1)
            ranks_arr[i, :] = rankdata(-accuracy_pivot.values[i, :])
            
        avg_ranks = ranks_arr.mean(axis=0)
        sum_sq_ranks = np.sum(avg_ranks**2)
        chi_f_stat = (12 * N / (K * (K + 1))) * (sum_sq_ranks - (K * (K + 1)**2) / 4)
        
        denominator = N * (K - 1) - chi_f_stat
        if denominator <= 0:
            F_f = np.inf
            F_p = 0.0
        else:
            F_f = (N - 1) * chi_f_stat / denominator
            F_p = f_dist.sf(F_f, K - 1, (K - 1) * (N - 1))
            
        df['Friedman Test'] = f"F_f={F_f:.2f}, P={F_p:.4e}"
    else:
        df['Friedman Test'] = "Not Enough Data"
else:
    df['Friedman Test'] = "Required Columns Missing"

dataset_groups = df.groupby('Dataset')

primary_map = {
    'M1': lambda: HistGradientBoostingClassifier(max_iter=100, random_state=42),
    'M2': lambda: ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=None),
    'M3': lambda: GradientBoostingClassifier(n_estimators=100, random_state=42),
    'M4': lambda: RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=None),
    'M5': lambda: MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=100, random_state=42),
}

def extract_model_key(m_str):
    if 'M10' in m_str: return 'M10'
    for k in ['M1', 'M2', 'M3', 'M4', 'M5', 'M6', 'M7', 'M8', 'M9']:
        if k in m_str: return k
    return "M1"  # Default fallback

total_rows = len(df)
processed_count = 0

for ds_name, group in dataset_groups:
    d_idx = int(ds_name.replace('D', ''))
    npz_path = f"ai ml project/preprocessed_data/dataset_{d_idx}.npz"
    if not os.path.exists(npz_path):
        print(f"Skipping {ds_name}, not found.")
        continue
    
    print(f"\n--- Loading {ds_name} ---")
    data = np.load(npz_path)
    X_train = data['X_train']
    X_test  = data['X_test']
    y_train = data['y_train']
    y_test  = data['y_test']
    input_dim = X_train.shape[1]
    
    sec_scores = {}
    preds_dict = {} # (p_key, s_key) -> y_pred
    
    for idx_row, row in group.iterrows():
        p_str = row['Primary Model']
        s_str = row['Secondary Model']
        p_key = extract_model_key(p_str)
        s_key = extract_model_key(s_str)
        
        if s_key not in sec_scores:
            print(f"[{ds_name}] Computing Secondary: {s_key}...")
            if s_key == 'M6':
                m6 = IsolationForest(n_estimators=100, random_state=42, n_jobs=None)
                m6.fit(X_train)
                sec_scores[s_key] = {'train': -m6.score_samples(X_train), 'test': -m6.score_samples(X_test)}
            elif s_key == 'M7':
                m7 = train_torch_model(Autoencoder(input_dim), X_train, 'ae')
                sec_scores[s_key] = {'train': get_torch_scores(m7, X_train, 'ae'), 'test': get_torch_scores(m7, X_test, 'ae')}
            elif s_key == 'M8':
                m8 = train_torch_model(VAE(input_dim), X_train, 'vae')
                sec_scores[s_key] = {'train': get_torch_scores(m8, X_train, 'vae'), 'test': get_torch_scores(m8, X_test, 'vae')}
            elif s_key == 'M9':
                m9, dagmm_p = train_torch_model(DAGMM(input_dim), X_train, 'dagmm')
                sec_scores[s_key] = {'train': get_torch_scores(m9, X_train, 'dagmm', extra=dagmm_p), 'test': get_torch_scores(m9, X_test, 'dagmm', extra=dagmm_p)}
            elif s_key == 'M10':
                m10, c = train_torch_model(DeepSVDD(input_dim), X_train, 'deep_svdd')
                sec_scores[s_key] = {'train': get_torch_scores(m10, X_train, 'deep_svdd', extra=c), 'test': get_torch_scores(m10, X_test, 'deep_svdd', extra=c)}
        
        scores = sec_scores[s_key]
        X_train_full = np.column_stack((X_train, scores['train'])).astype(np.float32)
        X_test_h     = np.column_stack((X_test,  scores['test'])).astype(np.float32)
        
        if len(X_train_full) > PRIMARY_SAMPLE_SIZE:
            rng = np.random.default_rng(42)
            idx_pos = np.where(y_train == 1)[0]
            idx_neg = np.where(y_train == 0)[0]
            n_pos = min(len(idx_pos), int(PRIMARY_SAMPLE_SIZE * len(idx_pos) / len(y_train)))
            n_neg = PRIMARY_SAMPLE_SIZE - n_pos
            n_neg = min(n_neg, len(idx_neg))
            chosen = np.concatenate([
                rng.choice(idx_pos, n_pos, replace=False),
                rng.choice(idx_neg, n_neg, replace=False)
            ])
            rng.shuffle(chosen)
            X_train_h = X_train_full[chosen]
            y_train_h = y_train[chosen]
        else:
            X_train_h = X_train_full
            y_train_h = y_train
            
        print(f"[{ds_name}] Computing Primary: {p_key} + {s_key}...")
        model = primary_map[p_key]()
        model.fit(X_train_h, y_train_h)
        y_pred = model.predict(X_test_h)
        y_prob = model.predict_proba(X_test_h)[:, 1] if hasattr(model, 'predict_proba') else y_pred.astype(float)
        
        preds_dict[(p_key, s_key)] = y_pred
        
        # Calculate Metrics
        try:
            ks, _ = ks_2samp(y_prob[y_test == 1], y_prob[y_test == 0])
            brier = brier_score_loss(y_test, y_prob)
            ece = expected_calibration_error(y_test, y_prob)
            
            df.at[idx_row, 'KS Statistic'] = round(ks, 4)
            df.at[idx_row, 'Brier Score'] = round(brier, 4)
            df.at[idx_row, 'Expected Calibration Error (ECE)'] = round(ece, 4)
        except Exception as e:
            df.at[idx_row, 'KS Statistic'] = 'Error'
            df.at[idx_row, 'Brier Score'] = 'Error'
            df.at[idx_row, 'Expected Calibration Error (ECE)'] = 'Error'
            print(f"Error computing KS/Brier/ECE: {e}")
        
        processed_count += 1
        print(f"Progress: {processed_count}/{total_rows}")

    # McNemar Test computation
    # M1 + M6 combination as baseline for McNemar per dataset
    baseline_pred_key = ('M1', 'M6') 
    if baseline_pred_key in preds_dict:
        b_pred = preds_dict[baseline_pred_key]
        for idx_row, row in group.iterrows():
            p_key = extract_model_key(row['Primary Model'])
            s_key = extract_model_key(row['Secondary Model'])
            curr_pred = preds_dict.get((p_key, s_key))
            
            if (p_key, s_key) == baseline_pred_key:
                df.at[idx_row, 'McNemar Test'] = "Baseline"
                continue
                
            if curr_pred is not None:
                table = np.zeros((2, 2))
                table[0, 0] = np.sum((curr_pred == y_test) & (b_pred == y_test))
                table[0, 1] = np.sum((curr_pred == y_test) & (b_pred != y_test))
                table[1, 0] = np.sum((curr_pred != y_test) & (b_pred == y_test))
                table[1, 1] = np.sum((curr_pred != y_test) & (b_pred != y_test))
                try:
                    res = mcnemar(table, exact=False, correction=True)
                    mcn = f"P={res.pvalue:.4e}"
                except Exception as e:
                    mcn = "Failed"
                df.at[idx_row, 'McNemar Test'] = mcn
            else:
                df.at[idx_row, 'McNemar Test'] = "Missing Preds"
    else:
        for idx_row, row in group.iterrows():
             df.at[idx_row, 'McNemar Test'] = "No Baseline M1+M6"
             
print("\nSaving updated results to half_updated.xlsx...")
df.to_excel("half_updated.xlsx", index=False)
print("Done! You can copy over half_updated.xlsx to half.xlsx or use it directly.")
