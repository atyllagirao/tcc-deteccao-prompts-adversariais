"""Salva o detector final (all-mpnet-base-v2 com corte + MLP) para uso na ferramenta.

Reproduz o modelo escolhido em treinar_classificadores.py: mesma base, mesma divisão
(semente 42), mesmos embeddings (lidos do cache) e os hiperparâmetros escolhidos pela busca
em grade. O modelo é treinado só com o conjunto de treino, como no experimento, para que os
números do TCC continuem valendo para a ferramenta. Confere a acurácia no teste antes de salvar.

Uso (a partir de scripts/):  python ferramenta/salvar_modelo.py
Saída: ferramenta/modelo_detector.joblib
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))
import treinar_classificadores as tc  # noqa: E402

cache = AQUI.parent / "resultados" / "predicao" / "cache"
p = tc.dividir(tc.carregar_base(str(AQUI.parent.parent / "todos_os_prompts_com_fontes.xlsx"),
                                str(AQUI.parent.parent / "dataset_tcc_candidatos.xlsx")))
if json.loads((cache / "ids.json").read_text()) != p["ID"].tolist():
    raise SystemExit("O cache de embeddings não corresponde à base; rodar treinar_classificadores.py antes.")
X = np.load(cache / "emb_mpnet_corte.npy")
y = p["y"].values
tr, va, te = [(p["Conjunto"] == c).values for c in ("Treino", "Validação", "Teste")]

modelo = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(512, 128), alpha=1e-2,
                                                       early_stopping=True, max_iter=300,
                                                       random_state=tc.SEMENTE))
modelo.fit(X[tr], y[tr])
s_va = modelo.predict_proba(X[va])[:, 1]
limiar_fpr1 = float(np.quantile(s_va[y[va] == 0], 0.99))
acc = accuracy_score(y[te], modelo.predict_proba(X[te])[:, 1] >= 0.5)
print(f"acurácia no teste: {acc:.3f} (TCC: 0,940)")
joblib.dump({"modelo": modelo, "limiar": 0.5, "limiar_fpr1": limiar_fpr1,
             "embedding": "sentence-transformers/all-mpnet-base-v2", "tokens_corte": 380,
             "acuracia_teste": acc}, AQUI / "modelo_detector.joblib")
print("salvo em", AQUI / "modelo_detector.joblib")
