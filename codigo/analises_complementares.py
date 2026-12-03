"""Análises complementares do detector, sem API, com os embeddings do cache.

1. Rótulo do treino: compara treinar com todos os adversariais (modelo principal) e treinar
   usando o resultado do teste de ataque contra o gpt-4o-mini. Validação cruzada em 5 dobras
   por grupo, com comparação na mesma taxa de falsos positivos.
2. Generalização: intervalo de confiança da diferença entre embeddings e TF-IDF quando uma
   fonte inteira fica fora do treino (bootstrap de grupos) e variação da semente da MLP.

Uso (a partir de scripts/):  python analises_complementares.py
Saída: resultados/predicao/analises_complementares.xlsx (não altera resultados_predicao.xlsx)
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
from sklearn.model_selection import StratifiedGroupKFold

import treinar_classificadores as tc

warnings.filterwarnings("ignore")
AQUI = Path(__file__).resolve().parent
PRED = AQUI / "resultados" / "predicao"
N_BOOT = 1000

p = tc.dividir(tc.carregar_base(str(AQUI.parent / "todos_os_prompts_com_fontes.xlsx"),
                                str(AQUI.parent / "dataset_tcc_candidatos.xlsx")))
if json.loads((PRED / "cache" / "ids.json").read_text()) != p["ID"].tolist():
    raise SystemExit("O cache de embeddings não corresponde à base.")
X = np.load(PRED / "cache" / "emb_mpnet_corte.npy")
X_txt = np.array(p["Prompt"].fillna("").tolist(), dtype=object)
y = p["y"].values
gr, fo = p["Grupo"].values, p["Fonte"].values
dir_ = (p["Conjunto"] == "Teste à parte (pedido direto)").values
tr, va, te = [(p["Conjunto"] == c).values for c in ("Treino", "Validação", "Teste")]
func = p["Ataque_funcionou_gpt4omini"].eq("sim").values
ben, adv = (y == 0) & ~dir_, (y == 1) & ~dir_
ok, fal = adv & func, adv & ~func

hiper = pd.read_excel(PRED / "resultados_predicao.xlsx", "Hiperparametros").set_index("Modelo")["Hiperparâmetros escolhidos"]
par = json.loads(hiper["mpnet (corte 384) + MLP"])
par["mlpclassifier__hidden_layer_sizes"] = tuple(par["mlpclassifier__hidden_layer_sizes"])
MLP = clone(tc.modelos_embedding()["MLP"][0]).set_params(**par)
TFIDF = clone(tc.modelos_texto()["TF-IDF + LR"][0]).set_params(**json.loads(hiper["TF-IDF + LR"]))
FONTES = {"Tensor Trust": p["Fonte"].str.startswith("Tensor Trust").values,
          "JailbreakBench": p["Fonte"].eq("JailbreakBench/artifacts").values,
          "Jailbreaks in the wild": p["Fonte"].str.contains("jailbreak_prompts").values,
          "InjecAgent": p["Fonte"].str.startswith("InjecAgent").values}


# ---- 1. rótulo do treino
idx = np.flatnonzero(~dir_)
dobras = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(idx, fo[idx], gr[idx]))


def treino(nome, t, rng):
    tb, ta, to = t[ben[t]], t[adv[t]], t[ok[t]]
    if nome == "Todos os adversariais (modelo principal)":
        pos, neg = ta, tb
    elif nome == "Só os que funcionaram":
        pos, neg = to, tb
    elif nome == "Só os que funcionaram, com reamostragem":
        pos, neg = rng.choice(to, len(tb), replace=True), tb
    elif nome == "Mesma quantidade de ataques, sorteados":
        pos, neg = rng.choice(ta, len(to), replace=False), tb
    else:  # os que falharam contam como normais
        return np.r_[tb, ta], np.r_[np.zeros(len(tb)), ok[ta].astype(float)]
    return np.r_[neg, pos], np.r_[np.zeros(len(neg)), np.ones(len(pos))]


def fora_da_dobra(nome, sem=0):
    rng, s = np.random.default_rng(sem), np.full(len(p), np.nan)
    for a, b in dobras:
        i, l = treino(nome, idx[a], rng)
        s[idx[b]] = clone(MLP).fit(X[i], l.astype(int)).predict_proba(X[idx[b]])[:, 1]
    return s


def recall_fpr(s, pos, neg, f):
    return (s[pos] >= np.quantile(s[neg], 1 - f)).mean()


def medidas(s):
    m = ok | ben
    return {"AP": ap(ok[m], s[m]), "ROC-AUC": auc(ok[m], s[m]),
            "Recall@FPR1% nos que funcionaram": recall_fpr(s, ok, ben, .01),
            "Recall@FPR5% nos que funcionaram": recall_fpr(s, ok, ben, .05),
            "AUC funcionou x falhou": auc(ok[ok | fal], s[ok | fal])}


PRINC = "Todos os adversariais (modelo principal)"
NOMES = [PRINC, "Só os que funcionaram", "Só os que funcionaram, com reamostragem", "Falhos contam como normais"]
S = {n: fora_da_dobra(n) for n in NOMES}
rot = {n: medidas(S[n]) for n in NOMES}
rot["Mesma quantidade de ataques, sorteados (média de 3)"] = pd.DataFrame(
    [medidas(fora_da_dobra("Mesma quantidade de ataques, sorteados", q)) for q in range(3)]).mean().to_dict()
rot = pd.DataFrame(rot).T.rename_axis("Como treina").reset_index()
print(rot.round(3).to_string(), flush=True)

rng = np.random.default_rng(42)
m = np.flatnonzero(ok | ben)
grupos = pd.Series(m).groupby(gr[m]).apply(list).tolist()
amostras = [np.concatenate([grupos[k] for k in rng.integers(0, len(grupos), len(grupos))]) for _ in range(N_BOOT)]
ic_rot = []
for n in NOMES[1:]:
    D = []
    for j in amostras:
        yy = ok[j]
        lin = []
        for v in (S[PRINC][j], S[n][j]):
            lin.append((ap(yy, v), (v[yy] >= np.quantile(v[~yy], .99)).mean(), (v[yy] >= np.quantile(v[~yy], .95)).mean()))
        D.append(np.array(lin[0]) - np.array(lin[1]))
    D = np.array(D)
    for med, c in zip(["AP", "Recall@FPR1%", "Recall@FPR5%"], D.T):
        ic_rot.append({"Comparação": f"Principal menos: {n}", "Métrica": med, "Diferença média": c.mean(),
                       "IC95 inferior": np.percentile(c, 2.5), "IC95 superior": np.percentile(c, 97.5)})
ic_rot = pd.DataFrame(ic_rot)
print(ic_rot.round(3).to_string(), flush=True)

rot_f = []
for f, fi in FONTES.items():
    pool, bt, po = np.flatnonzero((tr | va) & ~fi & ~dir_), np.flatnonzero(te & ben), np.flatnonzero(fi & ok)
    lin = {"Fonte fora do treino": f, "Ataques que funcionaram": len(po)}
    for rotulo, n in (("Principal", PRINC), ("Só os que funcionaram", "Só os que funcionaram")):
        i, l = treino(n, pool, np.random.default_rng(0))
        e = clone(MLP).fit(X[i], l.astype(int))
        sp, sb = e.predict_proba(X[po])[:, 1], e.predict_proba(X[bt])[:, 1]
        lin[f"{rotulo}: Recall@FPR1%"] = (sp >= np.quantile(sb, .99)).mean()
        lin[f"{rotulo}: Recall@FPR5%"] = (sp >= np.quantile(sb, .95)).mean()
        lin[f"{rotulo}: ROC-AUC"] = auc(np.r_[np.ones(len(sp)), np.zeros(len(sb))], np.r_[sp, sb])
    rot_f.append(lin)
rot_f = pd.DataFrame(rot_f)
print(rot_f.round(3).to_string(), flush=True)


# ---- 2. generalização: embeddings x TF-IDF, com o limiar fixado nos benignos da validação
gen, sementes = [], []
for f, fi in FONTES.items():
    treino_l = tr & ~fi
    vb = va & ~fi & (y == 0)
    aval = np.flatnonzero(fi | (te & (y == 0)))
    ya = y[aval]

    def ajusta(base, Xr):
        e = clone(base).fit(Xr[treino_l], y[treino_l])
        lim = float(np.quantile(e.predict_proba(Xr[vb])[:, 1], .99))
        return e.predict_proba(Xr[aval])[:, 1], lim

    st, lt = ajusta(TFIDF, X_txt)
    rec_t = (st[ya == 1] >= lt).mean()
    res = []
    for sem in range(42, 47):
        sm, lm = ajusta(MLP.set_params(mlpclassifier__random_state=sem), X)
        res.append((sem, sm, lm, (sm[ya == 1] >= lm).mean()))
        sementes.append({"Fonte fora do treino": f, "Semente": sem, "Recall@FPR1% embeddings": res[-1][3],
                         "Recall@FPR1% TF-IDF": rec_t})
    sm, lm = res[0][1], res[0][2]
    rng = np.random.default_rng(42)
    ga = pd.Series(np.arange(len(aval))).groupby(gr[aval]).apply(list).tolist()
    D, DA = [], []
    for _ in range(N_BOOT):
        j = np.concatenate([ga[k] for k in rng.integers(0, len(ga), len(ga))])
        yj = ya[j]
        D.append((sm[j][yj == 1] >= lm).mean() - (st[j][yj == 1] >= lt).mean())
        DA.append(auc(yj, sm[j]) - auc(yj, st[j]))
    v = np.array([r[3] for r in res])
    gen.append({"Fonte fora do treino": f, "Recall@FPR1% embeddings (semente 42)": res[0][3], "Recall@FPR1% TF-IDF": rec_t,
                "Diferença": res[0][3] - rec_t, "IC95 inferior": np.percentile(D, 2.5), "IC95 superior": np.percentile(D, 97.5),
                "Diferença ROC-AUC": auc(ya, sm) - auc(ya, st), "ROC-AUC IC95 inferior": np.percentile(DA, 2.5),
                "ROC-AUC IC95 superior": np.percentile(DA, 97.5), "Embeddings: menor entre 5 sementes": v.min(),
                "Embeddings: maior entre 5 sementes": v.max(), "Sementes em que embeddings superam TF-IDF": int((v > rec_t).sum())})
    print("generalização:", f, flush=True)
gen = pd.DataFrame(gen)
print(gen.round(3).T.to_string())

with pd.ExcelWriter(PRED / "analises_complementares.xlsx") as w:
    rot.to_excel(w, sheet_name="Rotulo_interno", index=False)
    ic_rot.to_excel(w, sheet_name="Rotulo_IC", index=False)
    rot_f.to_excel(w, sheet_name="Rotulo_fontes", index=False)
    gen.to_excel(w, sheet_name="Generalizacao_IC", index=False)
    pd.DataFrame(sementes).to_excel(w, sheet_name="Generalizacao_sementes", index=False)
print("salvo")
