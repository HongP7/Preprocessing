import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor


def test_normality_series(s: pd.Series, alpha: float = 0.05) -> dict:
    clean = s.dropna().astype(float)
    n = len(clean)
    if n <= 5000:
        stat, p_val = stats.shapiro(clean)
        method = "Shapiro-Wilk"
    else:
        stat, p_val = stats.normaltest(clean)
        method = "D'Agostino-Pearson"
    is_normal = bool(p_val > alpha)
    rec_scaler = "Z-score (StandardScaler)" if is_normal else "RobustScaler / QuantileTransformer"
    return {
        "n": n,
        "test_method": method,
        "statistic": float(stat),
        "p_value": float(p_val),
        "is_normal": is_normal,
        "recommended_scaler": rec_scaler,
    }


def littles_mcar_test(df_num: pd.DataFrame) -> dict:
    data = df_num.dropna(axis=1, how="all").copy()
    n, p = data.shape
    if data.isna().sum().sum() == 0 or p == 0:
        return {"chi2": 0.0, "df": 0, "p_value": 1.0, "n_patterns": 1}

    mu = data.mean(axis=0).values
    cov = data.cov().values + np.eye(p) * 1e-6

    patterns = data.isna().astype(int)
    pattern_groups = patterns.groupby(list(patterns.columns)).groups

    d2 = 0.0
    df_total = 0
    for pat_key, idx in pattern_groups.items():
        if not isinstance(pat_key, tuple):
            pat_key = (pat_key,)
        obs_mask = np.array([m == 0 for m in pat_key])
        p_j = int(obs_mask.sum())
        if p_j == 0 or p_j == p:
            if p_j == p:
                df_total += p
            continue
        sub = data.loc[idx, data.columns[obs_mask]].dropna()
        n_j = len(sub)
        if n_j == 0:
            continue
        y_bar_j = sub.mean(axis=0).values
        mu_obs = mu[obs_mask]
        cov_obs = cov[np.ix_(obs_mask, obs_mask)]
        diff = y_bar_j - mu_obs
        d2 += n_j * float(diff.T @ np.linalg.pinv(cov_obs) @ diff)
        df_total += p_j

    df_mcar = max(df_total - p, 1)
    p_value = float(1.0 - stats.chi2.cdf(d2, df=df_mcar))
    return {
        "chi2": float(d2),
        "df": int(df_mcar),
        "p_value": p_value,
        "n_patterns": len(pattern_groups),
    }


def compute_vif_table(X_df: pd.DataFrame) -> pd.DataFrame:
    X_clean = X_df.select_dtypes(include=[np.number]).dropna().copy()
    non_const = [c for c in X_clean.columns if X_clean[c].nunique() > 1]
    X_clean = X_clean[non_const]
    X_vals = np.column_stack([np.ones(len(X_clean)), X_clean.values])
    vifs = []
    for i, col in enumerate(X_clean.columns, start=1):
        try:
            v = float(variance_inflation_factor(X_vals, i))
        except Exception:
            v = np.nan
        vifs.append({"feature": col, "VIF": v})
    return pd.DataFrame(vifs).sort_values("VIF", ascending=False).reset_index(drop=True)
