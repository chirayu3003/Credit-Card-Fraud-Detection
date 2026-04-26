import pandas as pd
import numpy as np
from scipy.stats import f as f_dist, rankdata
import sys

def generate_report(excel_in, excel_out, report_out):
    print(f"Reading {excel_in}...")
    df = pd.read_excel(excel_in)
    
    if 'Hybrid Combination' not in df.columns or 'Accuracy' not in df.columns:
        print("Required columns not found.")
        return
        
    # Create Dataset vs Model Accuracy Table
    accuracy_pivot = df.pivot(index='Dataset', columns='Hybrid Combination', values='Accuracy')
    accuracy_pivot = accuracy_pivot.dropna()
    
    N = accuracy_pivot.shape[0]
    K = accuracy_pivot.shape[1]
    
    print(f"Datasets (N) = {N}, Models (K) = {K}")
    
    # Create Rank Table (Higher Accuracy = Rank 1)
    # rankdata assigns rank 1 to smallest value. So we use -accuracy.
    ranks_arr = np.zeros_like(accuracy_pivot.values)
    for i in range(N):
        ranks_arr[i, :] = rankdata(-accuracy_pivot.values[i, :])
        
    ranks_pivot = pd.DataFrame(ranks_arr, index=accuracy_pivot.index, columns=accuracy_pivot.columns)
    
    # Average Rank per model
    avg_ranks = ranks_pivot.mean(axis=0)
    
    # Add Average Rank as a new row to the Ranks Table
    ranks_pivot.loc['Average Rank'] = avg_ranks
    
    # Global Rank (Ranking the Average Ranks)
    global_ranks = rankdata(avg_ranks)
    ranks_pivot.loc['Global Final Rank'] = global_ranks
    
    avg_ranks_df = pd.DataFrame({'Hybrid Combination': avg_ranks.index, 'Average Rank': avg_ranks.values, 'Global Final Rank': global_ranks})
    avg_ranks_df = avg_ranks_df.sort_values(by='Global Final Rank')
    
    # Compute Friedman Statistic
    # chi_F^2 = 12N / (K * (K + 1)) * [ sum(R_j^2) - K * (K + 1)^2 / 4 ]
    sum_sq_ranks = np.sum(avg_ranks.values**2)
    chi_f_stat = (12 * N / (K * (K + 1))) * (sum_sq_ranks - (K * (K + 1)**2) / 4)
    
    denominator = N * (K - 1) - chi_f_stat
    if denominator <= 0:
        F_f = np.inf
        F_p = 0.0
    else:
        F_f = (N - 1) * chi_f_stat / denominator
        df1 = K - 1
        df2 = (K - 1) * (N - 1)
        F_p = f_dist.sf(F_f, df1, df2)
        
    print(f"Chi_F^2: {chi_f_stat:.4f}")
    print(f"F_f: {F_f:.4f}")
    print(f"P-value: {F_p:.4e}")
    
    # Create Report Excel
    with pd.ExcelWriter(report_out) as writer:
        accuracy_pivot.to_excel(writer, sheet_name="Accuracy Table")
        ranks_pivot.to_excel(writer, sheet_name="Ranks Table")
        avg_ranks_df.to_excel(writer, sheet_name="Average Ranks", index=False)
        
        # Summary statistics sheet
        summary_data = {
            "Metric": ["N (Datasets)", "K (Models)", "Degrees of Freedom 1 (K-1)", "Degrees of Freedom 2 (K-1)(N-1)", "Chi-Square (Friedman)", "F_f (Iman-Davenport)", "P-value"],
            "Value": [N, K, K-1, (K-1)*(N-1), chi_f_stat, F_f, F_p]
        }
        pd.DataFrame(summary_data).to_excel(writer, sheet_name="Friedman Stats", index=False)
        
    print(f"Saved detailed report to {report_out}")
    
    # Update original dataframe
    final_res = f"F_f={F_f:.2f}, P={F_p:.4e}"
    df['Friedman Test'] = final_res
    df.to_excel(excel_out, index=False)
    print(f"Updated {excel_out} with single global Friedman result.")

if __name__ == "__main__":
    generate_report("half_updated.xlsx", "half_updated.xlsx", "friedman_report.xlsx")
    generate_report("half.xlsx", "half.xlsx", "friedman_report_half.xlsx")
