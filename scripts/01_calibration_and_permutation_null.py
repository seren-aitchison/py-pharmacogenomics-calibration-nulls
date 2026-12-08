from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

results_dir = Path("results")
results_dir.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)

n, p = 250, 25
X = rng.normal(0.0, 1.0, size=(n, p))
logits = 1.1 * X[:, 0] - 0.8 * X[:, 1] + 0.5 * X[:, 2] - 0.25
probs_true = 1.0 / (1.0 + np.exp(-logits))
y = rng.binomial(1, probs_true)

folds = np.arange(n) % 5
rng.shuffle(folds)

def fit_predict_oof(X_mat, y_vec, fold_arr):
    oof = np.zeros(len(y_vec))
    for f in range(5):
        tr = fold_arr != f
        te = fold_arr == f
        mu = X_mat[tr].mean(axis=0)
        sd = np.where(X_mat[tr].std(axis=0) == 0, 1.0, X_mat[tr].std(axis=0))
        X_tr = np.column_stack([np.ones(tr.sum()), (X_mat[tr] - mu) / sd])
        X_te = np.column_stack([np.ones(te.sum()), (X_mat[te] - mu) / sd])
        pen = np.diag([0.0] + [15.0] * X_mat.shape[1])
        w = np.linalg.solve(X_tr.T @ X_tr + pen, X_tr.T @ y_vec[tr])
        raw = X_te @ w
        oof[te] = np.clip(1.0 / (1.0 + np.exp(-2.0 * (raw - 0.5))), 0.01, 0.99)
    return oof

oof_prob = fit_predict_oof(X, y, folds)
obs_brier = float(np.mean((oof_prob - y) ** 2))

n_perm = 100
null_briers = []
for _ in range(n_perm):
    y_perm = rng.permutation(y)
    p_perm = fit_predict_oof(X, y_perm, folds)
    null_briers.append(float(np.mean((p_perm - y_perm) ** 2)))

null_briers = np.array(null_briers)
emp_p = float((np.sum(null_briers <= obs_brier) + 1.0) / (n_perm + 1.0))

pd.DataFrame([{
"n_subjects": n,
"oof_brier_score": round(obs_brier, 4),
"null_mean_brier": round(float(null_briers.mean()), 4),
"permutation_p_value": round(emp_p, 4),
}]).to_csv(results_dir / "calibration_and_null_summary.csv", index=False)

fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=300)
ax.hist(null_briers, bins=20, color="#9ecae1", edgecolor="#2b5c8f", label="Permuted Null Brier")
ax.axvline(obs_brier, color="#d95f02", linestyle="--", linewidth=2, label=f"Observed OOF Brier ({obs_brier:.3f})")
ax.set_title("Out-of-Fold Brier Score vs. Permutation Null Distribution")
ax.set_xlabel("Brier Score")
ax.set_ylabel("Count")
ax.legend()
fig.tight_layout()
fig.savefig(results_dir / "permutation_brier_null.png")
plt.close(fig)
