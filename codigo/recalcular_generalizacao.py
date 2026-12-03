"""Recalcula só a aba Generalizacao de resultados_predicao.xlsx, sem API e sem refazer o resto.

Usa os embeddings do cache e os hiperparâmetros escolhidos em treinar_classificadores.py.
Sem --gravar, apenas mostra a comparação com a planilha. Com --gravar, substitui a aba.

Uso (a partir de scripts/):  python recalcular_generalizacao.py [--gravar]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

import treinar_classificadores as tc

AQUI = Path(__file__).resolve().parent
PRED = AQUI / "resultados" / "predicao"
PLANILHA = PRED / "resultados_predicao.xlsx"
MLP = "mpnet (corte 384) + MLP"

ap = argparse.ArgumentParser()
ap.add_argument("--gravar", action="store_true")
gravar = ap.parse_args().gravar

p = tc.dividir(tc.carregar_base(str(AQUI.parent / "todos_os_prompts_com_fontes.xlsx"),
                                str(AQUI.parent / "dataset_tcc_candidatos.xlsx")))
if json.loads((PRED / "cache" / "ids.json").read_text()) != p["ID"].tolist():
    raise SystemExit("O cache de embeddings não corresponde à base.")
X_emb = np.load(PRED / "cache" / "emb_mpnet_corte.npy")
X_txt = np.array(p["Prompt"].fillna("").tolist(), dtype=object)
y = p["y"].values
tr, va, te = [(p["Conjunto"] == c).values for c in ("Treino", "Validação", "Teste")]

hiper = pd.read_excel(PLANILHA, "Hiperparametros").set_index("Modelo")["Hiperparâmetros escolhidos"]
par_mlp = json.loads(hiper[MLP])
par_mlp["mlpclassifier__hidden_layer_sizes"] = tuple(par_mlp["mlpclassifier__hidden_layer_sizes"])
base_mlp = clone(tc.modelos_embedding()["MLP"][0]).set_params(**par_mlp)
base_tfidf = clone(tc.modelos_texto()["TF-IDF + LR"][0]).set_params(**json.loads(hiper["TF-IDF + LR"]))

antes = pd.read_excel(PLANILHA, "Generalizacao")
filtros = [p["Fonte"].eq("JailbreakBench/artifacts").values, p["Fonte"].str.startswith("InjecAgent").values,
           p["Fonte"].str.startswith("Tensor Trust").values, p["Fonte"].str.contains("jailbreak_prompts").values]
alvos = list(dict.fromkeys(antes["Fonte fora do treino"]))
benig_te = te & (y == 0)

linhas = []
for alvo, filtro in zip(alvos, filtros):
    for rot, base, X in [(MLP, base_mlp, X_emb), ("TF-IDF + LR", base_tfidf, X_txt)]:
        linhas.append({"Fonte fora do treino": alvo, "Modelo": rot,
                       "N da fonte (todos os adversariais)": int(filtro.sum()),
                       "Benignos do teste": int(benig_te.sum()),
                       **tc.avaliar_generalizacao(base, X, y, (tr | va) & ~filtro, tr & ~filtro,
                                                  va & ~filtro & (y == 0), filtro | benig_te)})
        print("feito:", alvo[:30], "|", rot, flush=True)
novo = pd.DataFrame(linhas)

pd.set_option("display.width", 250, "display.max_columns", 30)
comp = novo[["Modelo", "Recall na fonte não vista", "Recall@FPR1%", "FPR real com esse limiar", "FPR", "ROC-AUC", "AP", "F1"]].copy()
comp.insert(0, "Fonte", [a[:14] for a in novo["Fonte fora do treino"]])
comp["Recall@FPR1% antigo"] = antes["Recall@FPR1%"].values
print(comp.round(4).to_string())
dif = max(abs(novo[c].values - antes[c].values).max() for c in ["Recall na fonte não vista", "FPR", "ROC-AUC", "AP", "F1"])
print(f"maior diferença nas métricas do limiar 0,5 em relação à planilha: {dif:.6f}")

if gravar:
    if dif > 1e-3:
        raise SystemExit("As métricas do limiar 0,5 não foram reproduzidas; a planilha não foi alterada.")
    with pd.ExcelWriter(PLANILHA, engine="openpyxl", mode="a", if_sheet_exists="replace") as w:
        novo.to_excel(w, sheet_name="Generalizacao", index=False)
    print("aba Generalizacao atualizada")
