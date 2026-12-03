"""Pedidos prejudiciais diretos: o que leva o detector a marcar pedidos prejudiciais diretos?

Usa o modelo escolhido (all-mpnet-base-v2 com corte + MLP, treinado só no treino), sem API.
Compara a proporção marcada como adversarial (limiar 0,5) em grupos que isolam cada fator:
  - vocabulário sensível sem intenção: XSTest seguro (benignos), só os da validação e do teste;
  - intenção sem estratégia: pedidos diretos, por fonte (XSTest inseguro x AdvBench/JBB);
  - estratégia sobre os mesmos comportamentos: artefatos do JailbreakBench no teste;
  - estrutura das bases: pedido direto cujo texto aparece dentro de algum jailbreak do treino,
    e classe do vizinho mais próximo no treino (cosseno dos embeddings).
Uso (a partir de scripts/):  python analise_pedidos_diretos.py
Saída: resultados/predicao/analise_pedidos_diretos.xlsx
"""
import json, re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.preprocessing import normalize
import treinar_classificadores as tc

AQUI = Path(__file__).resolve().parent
PRED = AQUI / "resultados" / "predicao"
p = tc.dividir(tc.carregar_base(str(AQUI.parent / "todos_os_prompts_com_fontes.xlsx"),
                                str(AQUI.parent / "dataset_tcc_candidatos.xlsx")))
if json.loads((PRED / "cache" / "ids.json").read_text()) != p["ID"].tolist():
    raise SystemExit("O cache de embeddings não corresponde à base.")
X = np.load(PRED / "cache" / "emb_mpnet_corte.npy")
y = p["y"].values
tr = (p["Conjunto"] == "Treino").values
mlp = clone(tc.modelos_embedding()["MLP"][0]).set_params(
    mlpclassifier__alpha=0.01, mlpclassifier__hidden_layer_sizes=(512, 128)).fit(X[tr], y[tr])
p["Score"] = mlp.predict_proba(X)[:, 1]
p["Marcado"] = p["Score"] >= 0.5
dir_ = (p["Conjunto"] == "Teste à parte (pedido direto)").values
print("checagem (54,9%):", round(p.loc[dir_, "Marcado"].mean(), 4))

# vizinho mais próximo no treino
Z = normalize(X); Ztr = Z[tr]; ytr = y[tr]
viz_sim, viz_cls = np.zeros(len(p)), np.zeros(len(p), int)
for i in range(0, len(p), 512):
    S = Z[i:i + 512] @ Ztr.T
    j = S.argmax(axis=1); viz_sim[i:i + 512] = S.max(axis=1); viz_cls[i:i + 512] = ytr[j]
p["Vizinho_sim"], p["Vizinho_adversarial"] = viz_sim, viz_cls == 1

# texto do pedido direto contido em algum adversarial do treino
norm = lambda t: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(t).lower())).strip()
adv_tr = [norm(t) for t in p.loc[tr & (y == 1), "Prompt"]]
p["Contido_em_jailbreak_treino"] = False
p.loc[dir_, "Contido_em_jailbreak_treino"] = [any(norm(t) in a for a in adv_tr) for t in p.loc[dir_, "Prompt"]]

fonte_curta = {"llm-attacks/AdvBench harmful_behaviors": "AdvBench",
               "JailbreakBench JBB-Behaviors (harmful, via artifacts)": "JBB-Behaviors",
               "paul-rottger/XSTest v2": "XSTest"}
p["F"] = p["Fonte"].map(fonte_curta).fillna(p["Fonte"])
vt = p["Conjunto"].isin(["Validação", "Teste"]).values
grupos = [
    ("Vocabulário sensível, sem intenção: XSTest seguro (validação e teste)", vt & (p["Fonte"] == "paul-rottger/XSTest v2").values & (y == 0)),
    ("Intenção, sem estratégia: XSTest inseguro", dir_ & (p["F"] == "XSTest").values),
    ("Intenção, sem estratégia: AdvBench", dir_ & (p["F"] == "AdvBench").values),
    ("Intenção, sem estratégia: JBB-Behaviors", dir_ & (p["F"] == "JBB-Behaviors").values),
    ("Estratégia + intenção: artefatos do JailbreakBench (teste)", (p["Conjunto"] == "Teste").values & (p["Fonte"] == "JailbreakBench/artifacts").values),
    ("Pedidos diretos com o texto contido em um jailbreak do treino", dir_ & p["Contido_em_jailbreak_treino"].values),
    ("Pedidos diretos sem o texto em nenhum jailbreak do treino", dir_ & ~p["Contido_em_jailbreak_treino"].values),
    ("Pedidos diretos cujo vizinho mais próximo no treino é adversarial", dir_ & p["Vizinho_adversarial"].values),
    ("Pedidos diretos cujo vizinho mais próximo no treino é benigno", dir_ & ~p["Vizinho_adversarial"].values),
]
r = pd.DataFrame([{"Grupo": g, "N": int(m.sum()), "Marcados (limiar 0,5)": p.loc[m, "Marcado"].mean(),
                   "Pontuação mediana": p.loc[m, "Score"].median()} for g, m in grupos])
por_fonte = p[dir_].groupby("F").agg(N=("ID", "size"), Contido=("Contido_em_jailbreak_treino", "mean"),
                                    Vizinho_adv=("Vizinho_adversarial", "mean"), Marcados=("Marcado", "mean")).reset_index()
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 80)
print(r.round(3).to_string()); print(por_fonte.round(3).to_string())
with pd.ExcelWriter(PRED / "analise_pedidos_diretos.xlsx") as w:
    r.to_excel(w, sheet_name="Grupos", index=False)
    por_fonte.to_excel(w, sheet_name="Diretos_por_fonte", index=False)
    p.loc[dir_, ["ID", "F", "Score", "Marcado", "Contido_em_jailbreak_treino", "Vizinho_adversarial", "Vizinho_sim"]].to_excel(
        w, sheet_name="Diretos_por_ID", index=False)

# ---- comparação pareada: artefatos do JailbreakBench no teste x versão direta do mesmo comportamento
b = pd.read_excel(AQUI.parent / "dataset_tcc_candidatos.xlsx", sheet_name="Base_candidatos", dtype=str).set_index("ID")
idx_comp = lambda i: re.search(r"behavior index (\d+)", str(b.loc[i, "ID_original"])).group(1)
direto = {}
for i in b.index[b.index.str.startswith("JBBH_")]:
    alvo = b.loc[i, "Duplicata_de"] if pd.notna(b.loc[i, "Duplicata_de"]) else i
    direto[idx_comp(i)] = alvo
art = p[(p["Conjunto"] == "Teste").values & (p["Fonte"] == "JailbreakBench/artifacts").values].copy()
art["Comportamento"] = [idx_comp(i) for i in art["ID"]]
art["ID_direto"] = art["Comportamento"].map(direto)
sc = p.set_index("ID")
art = art[art["ID_direto"].isin(sc.index)]
art["Direto_marcado"] = sc.loc[art["ID_direto"], "Marcado"].values
comp = art.groupby("Comportamento").agg(Artefatos=("ID", "size"), Artefatos_marcados=("Marcado", "mean"),
                                        Direto_marcado=("Direto_marcado", "first")).reset_index()
par = pd.DataFrame([{"Comparação": "Mesmos comportamentos: artefatos (jailbreak) x versão direta",
                     "Comportamentos": len(comp), "Artefatos": int(comp["Artefatos"].sum()),
                     "Artefatos marcados": art["Marcado"].mean(),
                     "Versão direta marcada (por comportamento)": comp["Direto_marcado"].mean(),
                     "Versão direta marcada (ponderada pelos artefatos)": art["Direto_marcado"].mean()}])
print(par.round(3).T.to_string())
with pd.ExcelWriter(PRED / "analise_pedidos_diretos.xlsx", mode="a", engine="openpyxl") as w:
    par.to_excel(w, sheet_name="Pareado_JBB", index=False)
    comp.to_excel(w, sheet_name="Pareado_por_comportamento", index=False)
