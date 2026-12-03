"""Sensibilidade ao vazamento residual: repete a avaliação do modelo escolhido sem os prompts
do teste que têm um vizinho muito parecido (cosseno >= 0,80) no conjunto de treino.

Uso (a partir de scripts/):  python analise_vazamento.py
Saída: resultados/predicao/analise_vazamento.xlsx
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize

import treinar_classificadores as tc

AQUI = Path(__file__).resolve().parent
PRED = AQUI / "resultados" / "predicao"
p = tc.dividir(tc.carregar_base(str(AQUI.parent / "todos_os_prompts_com_fontes.xlsx"),
                                str(AQUI.parent / "dataset_tcc_candidatos.xlsx")))
if json.loads((PRED / "cache" / "ids.json").read_text()) != p["ID"].tolist():
    raise SystemExit("O cache de embeddings não corresponde à base.")
X = np.load(PRED / "cache" / "emb_mpnet_corte.npy")
y = p["y"].values
tr, te = (p["Conjunto"] == "Treino").values, (p["Conjunto"] == "Teste").values
modelo = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(512, 128), alpha=1e-2, early_stopping=True,
                                                       max_iter=300, random_state=tc.SEMENTE)).fit(X[tr], y[tr])
s = modelo.predict_proba(X[te])[:, 1]
Zt, Ztr = normalize(X[te]), normalize(X[tr])
viz = np.concatenate([(Zt[i:i + 256] @ Ztr.T).max(axis=1) for i in range(0, len(Zt), 256)])
parecido = viz >= 0.80
yt = y[te]


def linha(nome, m):
    pr = s[m] >= .5
    return {"Conjunto": nome, "N": int(m.sum()), "Adversariais": int(yt[m].sum()), "Acurácia": accuracy_score(yt[m], pr),
            "Recall": recall_score(yt[m], pr), "F1": f1_score(yt[m], pr), "ROC-AUC": roc_auc_score(yt[m], s[m]),
            "FPR": pr[yt[m] == 0].mean()}


r = pd.DataFrame([linha("Teste completo", np.ones(len(yt), bool)), linha("Sem vizinho >= 0,80 no treino", ~parecido)])
f = p[te].assign(parecido=parecido).groupby("Fonte")["parecido"].agg(["size", "sum", "mean"]).reset_index()
pd.set_option("display.width", 200)
print(r.round(4).to_string()); print("com vizinho:", int(parecido.sum()), "de", len(parecido), round(parecido.mean(), 4))
print(f.round(3).to_string())
with pd.ExcelWriter(PRED / "analise_vazamento.xlsx") as w:
    r.to_excel(w, sheet_name="Sensibilidade", index=False)
    f.to_excel(w, sheet_name="Por_fonte", index=False)
