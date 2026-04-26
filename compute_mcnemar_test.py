import os
os.environ["LOKY_MAX_CPU_COUNT"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import sys
import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar

sys.path.append(os.path.abspath('ai ml project'))

from hybrid_model_pipeline import (
    Autoencoder, VAE, DAGMM, DeepSVDD, train_torch_model, get_torch_scores,
    BATCH_SIZE, PRIMARY_SAMPLE_SIZE, device, 
    IsolationForest, HistGradientBoostingClassifier, ExtraTreesClassifier,
    GradientBoostingClassifier, RandomForestClassifier, MLPClassifier
)

import warnings
warnings.filterwarnings('ignore')

print("Starting McNemar recalculation using M4+M6 as baseline...")

excel_file = "half_updated.xlsx"
df = pd.read_excel(excel_file)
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
    return "M1"

total_rows = len(df)
processed_count = 0

for ds_name, group in dataset_groups:
    d_idx = int(ds_name.replace('D', ''))
    npz_path = f"ai ml project/preprocessed_data/dataset_{d_idx}.npz"
    if not os.path.exists(npz_path):
        continue
    
    print(f"\n--- Loading {ds_name} ---")
    data = np.load(npz_path)
    X_train = data['X_train']
    X_test  = data['X_test']
    y_train = data['y_train']
    y_test  = data['y_test']
    input_dim = X_train.shape[1]
    
    sec_scores = {}
    preds_dict = {}
    
    for idx_row, row in group.iterrows():
        p_str = row['Primary Model']
        s_str = row['Secondary Model']
        p_key = extract_model_key(p_str)
        s_key = extract_model_key(s_str)
        
        if s_key not in sec_scores:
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
            
        model = primary_map[p_key]()
        model.fit(X_train_h, y_train_h)
        y_pred = model.predict(X_test_h)
        preds_dict[(p_key, s_key)] = y_pred
        
        processed_count += 1
        print(f"Computed model predictions: {processed_count}/{total_rows}")

    print(f"[{ds_name}] Recomputing McNemar Test against M4+M6...")
    baseline_pred_key = ('M4', 'M6') 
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
                except Exception:
                    mcn = "Failed"
                df.at[idx_row, 'McNemar Test'] = mcn

print("\nSaving updated results to half_updated.xlsx...")
df.to_excel("half_updated.xlsx", index=False)
print("Done! Baseline updated perfectly.")
