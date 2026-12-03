"""IC 95% da DIFERENÇA entre modelos no mesmo conjunto de teste.

Reproduz a SVM e a MLP (embeddings all-mpnet-base-v2 com corte, hiperparâmetros escolhidos na
busca em grade) e o TF-IDF + LR, treinados só com o conjunto de treino, e calcula, por bootstrap
de grupos pareado (as MESMAS reamostragens do teste para os dois modelos), o IC 95% da diferença
de acurácia, F1, ROC-AUC e AP. Sem API.
Uso (a partir de scripts/):  python comparar_modelos_ic.py
Saída: resultados/predicao/comparacao_modelos_ic.xlsx
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
import treinar_classificadores as tc

AQUI = Path(__file__).resolve().parent
PRED = AQUI / "resultados" / "predicao"
p = tc.dividir(tc.carregar_base(str(AQUI.parent / "todos_os_prompts_com_fontes.xlsx"),
                                str(AQUI.parent / "dataset_tcc_candidatos.xlsx")))
if json.loads((PRED / "cache" / "ids.json").read_text()) != p["ID"].tolist():
    raise SystemExit("O cache de embeddings não corresponde à base.")
X = np.load(PRED / "cache" / "emb_mpnet_corte.npy")
y = p["y"].values
grupos = p["Grupo"].values
tr, te = (p["Conjunto"] == "Treino").values, (p["Conjunto"] == "Teste").values
emb = tc.modelos_embedding()
svm = clone(emb["SVM"][0]).set_params(svc__C=3).fit(X[tr], y[tr])
mlp = clone(emb["MLP"][0]).set_params(mlpclassifier__alpha=0.01,
                                      mlpclassifier__hidden_layer_sizes=(512, 128)).fit(X[tr], y[tr])
s = {"SVM": tc.pontuar(svm, X[te]), "MLP": tc.pontuar(mlp, X[te])}
yt, gt = y[te], grupos[te]


def met(idx, nome):
    sc, lim = s[nome]
    pr = (sc[idx] >= lim).astype(int)
    return np.array([accuracy_score(yt[idx], pr), f1_score(yt[idx], pr),
                     roc_auc_score(yt[idx], sc[idx]), average_precision_score(yt[idx], sc[idx])])


todos = np.arange(len(yt))
obs = {n: met(todos, n) for n in s}
rng = np.random.default_rng(tc.SEMENTE)
ug = np.unique(gt); pos = {g: np.flatnonzero(gt == g) for g in ug}
dif = []
for _ in range(1000):
    idx = np.concatenate([pos[g] for g in rng.choice(ug, size=len(ug), replace=True)])
    if len(np.unique(yt[idx])) < 2:
        continue
    dif.append(met(idx, "SVM") - met(idx, "MLP"))
dif = np.array(dif)
nomes = ["Acurácia", "F1", "ROC-AUC", "AP"]
r = pd.DataFrame({"Métrica": nomes, "SVM": obs["SVM"], "MLP": obs["MLP"], "Diferença (SVM − MLP)": obs["SVM"] - obs["MLP"],
                  "IC 2,5%": np.percentile(dif, 2.5, axis=0), "IC 97,5%": np.percentile(dif, 97.5, axis=0),
                  "Reamostragens": len(dif)})
pd.set_option("display.width", 200)
print(r.round(4).to_string())
with pd.ExcelWriter(PRED / "comparacao_modelos_ic.xlsx") as w:
    r.to_excel(w, sheet_name="SVM_menos_MLP", index=False)
