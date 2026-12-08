import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

SCRIPT_DIR = Path(__file__).resolve().parent
cols_requiridas = ["period", "institution", "diagnosis", "age_group", "sex"]

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aplicação standalone de previsão (TeP_01)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=SCRIPT_DIR / "../01_input/_mLDm_00_sns_data_C.csv",
        help="CSV de entrada",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=SCRIPT_DIR / "../03_output/sns_deployed_models.joblib",
        help="Ficheiro .joblib com os modelos persistidos.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=SCRIPT_DIR / "../03_output/_mLDm_00_sns_data_C_prediction.csv",
        help="CSV de saída.",
    )
    return parser.parse_args()

def extrairDicionarioConhecidos(pipeline: Pipeline) -> dict[str, set[str]]:
    """Extrai {coluna: set(categorias_vistas_no_treino)} de qualquer Pipeline."""
    conhecidos: dict[str, set[str]] = {}

    for _, step in pipeline.steps:
        if not isinstance(step, ColumnTransformer):
            continue

        for _, transformer, cols in step.transformers_:
            if transformer in ("drop", "passthrough"):
                continue

            enc = transformer
            if isinstance(transformer, Pipeline):
                enc = next((s for _, s in transformer.steps if hasattr(s, "categories_")), None)

            if enc is not None and hasattr(enc, "categories_"):
                col_list = [cols] if isinstance(cols, str) else list(cols)
                for col, cats in zip(col_list, enc.categories_):
                    conhecidos[col] = set(map(str, cats))

    return conhecidos

def reportarValoresDesconhecidos(X_df: pd.DataFrame, dictConhecidos: dict[str, set[str]]):

    print("\n--- Verificação de valores nunca vistos (desconhecidos) ---")
    for col, conhecidos in dictConhecidos.items():
        if col not in X_df.columns:
            continue
        observados = set(X_df[col].astype(str).unique())
        desconhecidos = sorted(observados - conhecidos)
        if desconhecidos:
            n_rows = X_df[col].astype(str).isin(desconhecidos).sum()
            print(f"[DESCONHECIDOS] {col}: {len(desconhecidos)} valor(es) novo(s) em {n_rows} linha(s) -> {desconhecidos}")
        else:
            print(f"[OK]     {col}: 0 valores desconhecidos")


def main():
    args = parse_args()

    input_path = args.input.resolve()
    model_path = args.model.resolve()
    output_path = args.output.resolve()

    bundle_modelos : dict = joblib.load(model_path)

    csv_in = Path(input_path).resolve()
    csv_out = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    csv_raw = csv_in.read_text(encoding="utf-8").splitlines()
    if csv_raw[0].strip() != "period,institution,diagnosis,age_group,sex":
        raise ValueError("csv Não contém as colunas corretas: period, institution, diagnosis, age_group, sex")

    raw_df = pd.read_csv(input_path, sep=",")
    pipelines = [{}]
    for modelo in bundle_modelos:
        pipelines.append({modelo : bundle_modelos[modelo]})
        conhecidos = extrairDicionarioConhecidos(bundle_modelos[modelo])
        print(f"{modelo}: {conhecidos}\n")

        reportarValoresDesconhecidos(raw_df, conhecidos)

    X_deploy = raw_df.copy()

    X_deploy["diagnosis"] = X_deploy["diagnosis"].astype(str)

    month = pd.to_datetime(X_deploy["period"], format="%Y-%m").dt.month
    angle = 2 * np.pi * (month - 1) / 12
    X_deploy["month_cos"] = np.cos(angle)
    X_deploy["month_sin"] = np.sin(angle)

    feature_cols = ["institution", "diagnosis", "sex", "age_group", "month_cos", "month_sin"]

    out_df = raw_df[["period", "institution", "diagnosis", "age_group", "sex"]].copy()
    print(f"{out_df}")

    out_df["inpatient_level"] = bundle_modelos["inpatient_level"].predict(X_deploy[feature_cols])
    out_df["num_inpatient_day"] = np.clip(bundle_modelos["num_inpatient_day"].predict(X_deploy[feature_cols]), 0, None)
    out_df["has_death"] = bundle_modelos["has_death"].predict(X_deploy[feature_cols]).astype(int)

    assert out_df.shape[0] == raw_df.shape[0]
    assert not out_df[["inpatient_level", "num_inpatient_day", "has_death"]].isna().any().any()
    assert list(out_df.columns) == ["period", "institution", "diagnosis", "age_group", "sex", "inpatient_level", "num_inpatient_day", "has_death"]

    out_df.to_csv(csv_out, index=False)

    print("\n--- Resumo das previsões (Dataset C) ---")
    print("\nhas_death (contagem e %):")
    print(out_df["has_death"].value_counts().to_frame("n").assign(
        pct=(out_df["has_death"].value_counts(normalize=True) * 100).round(2)
    ))

    print("\ninpatient_level (contagem e %):")
    print(out_df["inpatient_level"].value_counts().to_frame("n").assign(
        pct=(out_df["inpatient_level"].value_counts(normalize=True) * 100).round(2)
    ))

    print("\nnum_inpatient_day (estatísticas):")
    print(out_df["num_inpatient_day"].describe().round(4))

if __name__ == "__main__":
    main()