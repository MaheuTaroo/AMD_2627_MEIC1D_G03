from typing import Any
import duckdb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin


class OneRClassifier(BaseEstimator, ClassifierMixin):

    def __init__(self, features: list[str] | None = None) -> None:

        self.target_dtype_ = None
        self.features = features

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "OneRClassifier":
        X_dataFrame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
    
        y_series = pd.Series(y).reset_index(drop=True)
        self.target_dtype_ = y_series.dtype
    
        # Mapeamento string <-> valor original do alvo (suporta 0/1 ou 'low'/'medium'/'high')
        y_str = y_series.astype(str)
        str_to_class = {str(val): val for val in y_series.unique()}
        self.classes_ = np.asarray(
            a = [str_to_class[c] for c in sorted(str_to_class.keys())],
            dtype=self.target_dtype_,
        )
        
        # Classe maioritária global (desempate determinístico por ordem alfabética)
        counts = y_str.value_counts()
        max_count = counts.max()
        majority_str = sorted(counts[counts == max_count].index.tolist())[0]
        self.global_majority_class_ = str_to_class[majority_str]
    
        # Ordenar features alfabeticamente para desempate determinístico entre features
        candidate_features = sorted(
            list(self.features) if self.features is not None else list(X_dataFrame.columns)
        )
    
        self.contingency_matrices_: dict[str, pd.DataFrame] = {}
        error_rows: list[dict[str, Any]] = []
    
        con = duckdb.connect()
        try:
            for feat in candidate_features:
                pair_df = pd.DataFrame(
                    {
                        "feat_val": X_dataFrame[feat].reset_index(drop=True).fillna("__MISSING__").astype(str),
                        "target_val": y_str,
                    }
                )
                con.register("tmp_pair", pair_df)
                matrix = (
                    con.sql(
                        """
                        PIVOT tmp_pair
                        ON target_val
                        USING COUNT(*)
                        GROUP BY feat_val
                        ORDER BY feat_val
                        """
                    )
                    .df()
                    .set_index("feat_val")
                )
                con.unregister("tmp_pair")
    
                # Ordenar colunas (classes) alfabeticamente -> idxmax desempata deterministicamente
                matrix = matrix.reindex(columns=sorted(matrix.columns), fill_value=0).fillna(0).astype(int)
    
                row_totals = matrix.sum(axis=1)
                row_correct = matrix.max(axis=1)
                total_obs = int(row_totals.sum())
                total_err = int((row_totals - row_correct).sum())
    
                self.contingency_matrices_[feat] = matrix
                error_rows.append(
                    {
                        "feature": feat,
                        "n_blocks": len(matrix),
                        "n_observations": total_obs,
                        "n_errors": total_err,
                        "error_rate": total_err / total_obs if total_obs > 0 else 0.0,
                    }
                )
        finally:
            con.close()
    
        # Selecionar a feature com menor erro total (e menor nome em caso de empate)
        self.feature_errors_ = (
            pd.DataFrame(error_rows)
            .sort_values(by=["n_errors", "feature"], ascending=[True, True])
            .reset_index(drop=True)
        )
    
        self.best_feature_ = str(self.feature_errors_.iloc[0]["feature"])
        self.best_error_ = float(self.feature_errors_.iloc[0]["error_rate"])
    
        best_matrix = self.contingency_matrices_[self.best_feature_]
        best_pred_strs = best_matrix.idxmax(axis=1)
        self.rules_ = {
            str(feat_val): str_to_class[str(pred_str)]
            for feat_val, pred_str in best_pred_strs.items()
        }
        self.is_fitted_ = True
        return self


    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_dataFrame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        col_vals = X_dataFrame[self.best_feature_].fillna("__MISSING__").astype(str)
        # Valores nunca vistos no treino recebem a classe maioritária global
        preds = [self.rules_.get(val, self.global_majority_class_) for val in col_vals]
        return np.asarray(preds, dtype=self.target_dtype_)
