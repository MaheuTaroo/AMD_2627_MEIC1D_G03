import argparse
from pathlib import Path

import joblib
import pandas as pd
import pip
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Pasta onde está o próprio script (02_code/)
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

            # Se o ramo for um sub-Pipeline (ex.: OrdinalEncoder + MinMaxScaler),
            # procura o passo interno que tem .categories_
            enc = transformer
            if isinstance(transformer, Pipeline):
                enc = next((s for _, s in transformer.steps if hasattr(s, "categories_")), None)

            if enc is not None and hasattr(enc, "categories_"):
                col_list = [cols] if isinstance(cols, str) else list(cols)
                for col, cats in zip(col_list, enc.categories_):
                    conhecidos[col] = set(map(str, cats))

    return conhecidos

def reportarValoresDesconhecidos(X_df: pd.DataFrame, dictConhecidos: dict[str, set[str]]) -> None:
    """Deteta e imprime valores nunca vistos comparando X_df com os encoders."""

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


def main() -> None:
    args = parse_args()

    input_path = args.input.resolve()
    model_path = args.model.resolve()
    output_path = args.output.resolve()

    print(f"Input:  {input_path}")
    print(f"Model:  {model_path}")
    print(f"Output: {output_path}")

    bundle_modelos : dict = joblib.load(model_path)

    csv_in = Path(input_path).resolve()
    csv_out = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    csv_raw = csv_in.read_text(encoding="utf-8").splitlines()
    if csv_raw[0] != "period,institution,diagnosis,age_group,sex":
        raise ValueError("csv Não contém as colunas corretas: period, institution, diagnosis, age_group, sex")

    raw_df = pd.read_csv(input_path, sep=",")
    X_dataFrame = raw_df.copy()

    pipelines = [{}]
    print(f"{bundle_modelos.keys()}")
    for modelo in bundle_modelos:
        #print(f"{modelo}: {bundle_modelos[modelo]}\n")
        pipelines.append({modelo : bundle_modelos[modelo]})
        conhecidos = extrairDicionarioConhecidos(bundle_modelos[modelo])
        print(f"{modelo}: {conhecidos}\n")

        reportarValoresDesconhecidos(raw_df, conhecidos)

if __name__ == "__main__":
    main()