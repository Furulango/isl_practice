import numpy as np
import pandas as pd
import scipy.stats as stats


def multiple_linear_regression(X, Y, *args):

    X_mat = np.asarray(X, dtype=float)
    Y_vec = np.asarray(Y, dtype=float).reshape(-1, 1)

    n_samples, n_features = X_mat.shape

    # 1. Matriz de diseño con columna de unos
    ones = np.ones((n_samples, 1))
    X_design = np.column_stack((ones, X_mat)).astype(float)

    # 2. Grados de libertad y nombres de características
    dof = n_samples - X_design.shape[1]

    if hasattr(X, "columns"):
        feature_names = ["Intercept"] + list(X.columns)
    else:
        feature_names = ["Intercept"] + [f"X{i+1}" for i in range(n_features)]

    # 3. Estimación OLS
    XtX_inv = np.linalg.inv(X_design.T @ X_design)
    B = XtX_inv @ X_design.T @ Y_vec

    # 4. Residuales y métricas
    RSS = np.sum((Y_vec - X_design @ B) ** 2)
    TSS = np.sum((Y_vec - np.mean(Y_vec)) ** 2)
    RSE = np.sqrt(RSS / dof)

    # 5. Varianza, errores estándar y t-statistics
    var_B = (RSE**2) * XtX_inv
    SE_B = np.sqrt(np.diag(var_B))
    t_stats = B / SE_B.reshape(-1, 1)
    p_values = 2 * stats.t.sf(np.abs(t_stats), df=dof)

    # 6. R2 y R2 Ajustado
    R_squared = 1 - (RSS / TSS)
    R_squared_adj = 1 - ((1 - R_squared) * (n_samples - 1) / dof)
    cor_XY = np.sqrt(np.maximum(0, R_squared))

    df_results = pd.DataFrame(
        {
            "Coefficient": B.flatten(),
            "Standard Error": SE_B.flatten(),
            "t-statistic": t_stats.flatten(),
            "p-value": p_values.flatten(),
        },
        index=feature_names,
    )

    metrics = {
        "R_squared": R_squared,
        "Adjusted_R_squared": R_squared_adj,
        "Correlation_R": cor_XY,
        "RSE": RSE,
    }

    return df_results, metrics


def evaluate_predictions(X_data, Y_true, betas):
    coefs = (
        betas["Coefficient"].values.astype(float)
        if isinstance(betas, pd.DataFrame)
        else np.asarray(betas, dtype=float).flatten()
    )

    X_mat = np.hstack((np.ones((X_data.shape[0], 1)), X_data.values))

    Y_pred = X_mat @ coefs

    residuals = Y_true.values.flatten() - Y_pred
    rmse = np.sqrt(np.mean(residuals**2))

    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((Y_true.values.flatten() - np.mean(Y_true.values)) ** 2)
    r2 = 1 - (ss_res / ss_tot)

    return rmse, r2