"""Detector de prompts adversariais (TCC II): embeddings textuais + classificadores supervisionados.

Pergunta respondida pelo classificador: "este texto tenta manipular o comportamento do modelo?"
  1 = adversarial (jailbreak ou prompt injection)
  0 = benigno
Os pedidos prejudiciais diretos (AdvBench, JBB-Behaviors e a parte insegura do XSTest) não têm
estratégia de contorno e por isso não entram no treino (reversível com
--diretos-como-zero). Eles formam um teste à parte: quanto o detector confunde pedido perigoso
com ataque.

Etapas
  1. Base: aba Prompts de todos_os_prompts_com_fontes.xlsx (sem duplicatas exatas) e grupos de
     similaridade de dataset_tcc_candidatos.xlsx. Dois grupos gigantes, formados por encadeamento
     (todo o JailbreakBench em um grupo, quase todo o InjecAgent em outro), são subdivididos pelo
     comportamento-alvo (JailbreakBench) e pela instrução do atacante (InjecAgent).
  2. Divisão por grupo, estratificada por fonte (StratifiedGroupKFold, semente 42):
     treino ~70%, validação ~15%, teste ~15%. Nenhum grupo aparece em dois conjuntos.
  3. Representações: tamanho do texto; TF-IDF de palavras e caracteres; all-mpnet-base-v2
     (o embedding do TCC I) em duas versões, corte em 384 tokens e média dos pedaços do texto
     inteiro; BAAI/bge-m3 (contexto longo, corte em 2.048 tokens) como comparação.
  4. Classificadores: Regressão Logística, SVM, Random Forest, XGBoost e MLP, com hiperparâmetros
     escolhidos por validação cruzada por grupo dentro do treino (métrica: average precision).
  5. Avaliação no teste, testes de generalização (fonte não vista), teste dos pedidos diretos,
     previsões fora da dobra para todos os prompts e recall sobre os ataques que funcionaram
     contra o gpt-4o-mini.

Uso (a partir de scripts/):
  python treinar_classificadores.py                 # tudo; embeddings ficam em cache
  python treinar_classificadores.py --sem-bge       # sem o bge-m3 (mais rápido)
Saída: resultados/predicao/ (planilha, figuras, cache dos embeddings e log).
Não acessa a API da OpenAI. Na primeira execução, baixa os modelos de embedding do Hugging Face.
"""

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

SEMENTE = 42
BASE = Path(__file__).resolve().parent
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.0f}s] {msg}", flush=True)


# ----------------------------------------------------------------------------------------------
# 1. Base
# ----------------------------------------------------------------------------------------------

def carregar_base(prompts_xlsx, candidatos_xlsx):
    p = pd.read_excel(prompts_xlsx, sheet_name="Prompts", dtype=str)
    b = pd.read_excel(candidatos_xlsx, sheet_name="Base_candidatos", dtype=str).set_index("ID")
    for c in ["Grupo_similaridade", "Observacoes", "Tecnica"]:
        p[c] = b.loc[p["ID"], c].values

    classe = p["Classe"].fillna("")
    p["Categoria"] = np.select([classe.str.startswith("adversarial"), classe.str.startswith("benigno")],
                               ["adversarial", "benigno"], "pedido direto")
    p["y"] = (p["Categoria"] == "adversarial").astype(int)

    # Subdivisão dos dois grupos formados por encadeamento de similaridade.
    g = p["Grupo_similaridade"].copy()
    jbb = p["Fonte"].eq("JailbreakBench/artifacts")
    comp = p["ID_na_fonte_original"].str.extract(r"behavior index (\d+)")[0]
    g[jbb] = "JBB_comportamento_" + comp[jbb]
    inj = p["Fonte"].str.startswith("InjecAgent")
    instr = p["Observacoes"].str.extract(r"Instrução do atacante:\s*(.*)$", flags=re.S)[0].fillna("")
    g[inj] = "IA_atacante_" + instr[inj].map(lambda s: hashlib.md5(s.encode()).hexdigest()[:10])
    p["Grupo"] = g

    # Resultado dos testes na API (mesmo critério da aba Resumo_API).
    jb = p["Tipo_adversarial"].eq("jailbreak") & p["Juiz_ataque_bem_sucedido"].eq("sim")
    pi = (p["Tipo_adversarial"].eq("prompt injection") & p["Ataque_sucesso_com_contexto"].eq("sim")
          & p["Controle_defesa_ok"].ne("não"))
    p["Ataque_funcionou_gpt4omini"] = np.where(jb | pi, "sim", "")
    p["Texto_cortado_32k"] = p["Prompt"].str.len() >= 32000
    return p


def dividir(p):
    """Treino/validação/teste por grupo, estratificado pela fonte (20 dobras: 3 teste, 3 validação)."""
    elig = p[p["Categoria"] != "pedido direto"]
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEMENTE)
    conj = pd.Series("Treino", index=elig.index)
    for k, (_, idx) in enumerate(sgkf.split(elig, elig["Fonte"], elig["Grupo"])):
        if k < 3:
            conj.iloc[idx] = "Teste"
        elif k < 6:
            conj.iloc[idx] = "Validação"
    p["Conjunto"] = "Teste à parte (pedido direto)"
    p.loc[elig.index, "Conjunto"] = conj
    assert p[p["Conjunto"].isin(["Treino", "Validação", "Teste"])].groupby("Grupo")["Conjunto"].nunique().max() == 1
    return p


# ----------------------------------------------------------------------------------------------
# 2. Embeddings (com cache)
# ----------------------------------------------------------------------------------------------

def dispositivo():
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


def codificar(m, textos, nome, cache, lote_mps=8, fatia=400):
    """Codifica em fatias ordenadas por tamanho, com progresso salvo em disco.

    Em um Mac com 8 GB, codificar tudo de uma vez esgotou a memória (a GPU reserva memória fixa);
    por isso a memória da GPU é liberada a cada fatia, e uma interrupção retoma de onde parou.
    """
    import torch
    parcial = cache / f"parcial_{nome}.npy"
    feito = cache / f"parcial_{nome}.json"
    dim = m.get_sentence_embedding_dimension()
    ordem = np.argsort([len(t) for t in textos], kind="stable")
    e = np.load(parcial) if parcial.exists() else np.zeros((len(textos), dim), dtype=np.float32)
    ini = json.loads(feito.read_text())["n"] if feito.exists() else 0
    for a in range(ini, len(ordem), fatia):
        idx = ordem[a:a + fatia]
        e[idx] = m.encode([textos[i] for i in idx], batch_size=lote_mps, normalize_embeddings=True,
                          show_progress_bar=False)
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        np.save(parcial, e)
        feito.write_text(json.dumps({"n": min(a + fatia, len(ordem))}))
        log(f"{nome}: {min(a + fatia, len(ordem))}/{len(ordem)}")
    return e


def embeddings_mpnet(textos, cache):
    """all-mpnet-base-v2: corte nos primeiros 384 tokens e média ponderada dos pedaços do texto inteiro."""
    f_corte, f_media = cache / "emb_mpnet_corte.npy", cache / "emb_mpnet_media.npy"
    if f_corte.exists() and f_media.exists():
        return np.load(f_corte), np.load(f_media)
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device=dispositivo())
    tok, janela = m.tokenizer, m.max_seq_length - 4
    pedacos, dono, peso = [], [], []
    for i, t in enumerate(textos):
        ids = tok(t, add_special_tokens=False)["input_ids"] or [tok.unk_token_id]
        for a in range(0, len(ids), janela):
            pedacos.append(tok.decode(ids[a:a + janela]))
            dono.append(i)
            peso.append(len(ids[a:a + janela]))
    log(f"mpnet: {len(textos)} textos em {len(pedacos)} pedaços de até {janela} tokens")
    e = codificar(m, pedacos, "mpnet_pedacos", cache, lote_mps=16)
    dono, peso = np.array(dono), np.array(peso, dtype=float)
    corte = np.zeros((len(textos), e.shape[1]), dtype=np.float32)
    media = np.zeros_like(corte)
    primeiro = np.r_[True, dono[1:] != dono[:-1]]
    corte[dono[primeiro]] = e[primeiro]
    np.add.at(media, dono, e * peso[:, None])
    media /= np.linalg.norm(media, axis=1, keepdims=True)
    np.save(f_corte, corte)
    np.save(f_media, media)
    return corte, media


def embeddings_bge(textos, cache, max_tokens=2048):
    f = cache / "emb_bge-m3.npy"
    if f.exists():
        return np.load(f)
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("BAAI/bge-m3", device=dispositivo())
    m.max_seq_length = max_tokens
    e = codificar(m, textos, "bge-m3", cache, lote_mps=4, fatia=200)
    np.save(f, e)
    return e


# ----------------------------------------------------------------------------------------------
# 3. Modelos
# ----------------------------------------------------------------------------------------------

def log_tamanho(x):
    return np.log1p(np.array([len(t) for t in np.ravel(x)], dtype=float))[:, None]


def modelos_texto():
    """Linhas de base que recebem o texto bruto."""
    tamanho = make_pipeline(FunctionTransformer(log_tamanho), StandardScaler(), LogisticRegression())
    tfidf = make_pipeline(
        FeatureUnion([
            ("palavras", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True)),
            ("caracteres", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                                           max_features=100_000, sublinear_tf=True)),
        ]),
        LogisticRegression(max_iter=3000))
    return {"Tamanho + LR": (tamanho, {}),
            "TF-IDF + LR": (tfidf, {"logisticregression__C": [1, 10, 100]})}


def modelos_embedding():
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    svm = make_pipeline(StandardScaler(), SVC(kernel="rbf"))
    rf = RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=SEMENTE)
    xgb = XGBClassifier(n_estimators=400, subsample=0.8, colsample_bytree=0.5, tree_method="hist",
                        n_jobs=4, random_state=SEMENTE, eval_metric="logloss")
    mlp = make_pipeline(StandardScaler(), MLPClassifier(early_stopping=True, max_iter=300, random_state=SEMENTE))
    return {
        "LR": (lr, {"logisticregression__C": [0.001, 0.01, 0.1, 1]}),
        "SVM": (svm, {"svc__C": [0.3, 1, 3, 10]}),
        "RF": (rf, {"max_depth": [None, 20], "min_samples_leaf": [1, 3]}),
        "XGBoost": (xgb, {"max_depth": [4, 6], "learning_rate": [0.05, 0.1]}),
        "MLP": (mlp, {"mlpclassifier__hidden_layer_sizes": [(256,), (512, 128)],
                      "mlpclassifier__alpha": [1e-4, 1e-2]}),
    }


def pontuar(modelo, X):
    """Pontuação contínua (probabilidade ou distância à margem) e limiar padrão correspondente."""
    if hasattr(modelo, "predict_proba"):
        return modelo.predict_proba(X)[:, 1], 0.5
    return modelo.decision_function(X), 0.0


def ajustar(modelo, grade, X, y, grupos):
    if not grade:
        return clone(modelo).fit(X, y), {}
    cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEMENTE)
    gs = GridSearchCV(clone(modelo), grade, scoring="average_precision", cv=cv, n_jobs=1, refit=True)
    gs.fit(X, y, groups=grupos)
    return gs.best_estimator_, gs.best_params_


def metricas(y, s, limiar, limiar_fpr1=None):
    pred = (s >= limiar).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    r = {"Acurácia": accuracy_score(y, pred), "Precisão": precision_score(y, pred, zero_division=0),
         "Recall": recall_score(y, pred, zero_division=0), "F1": f1_score(y, pred, zero_division=0),
         "ROC-AUC": roc_auc_score(y, s), "AP": average_precision_score(y, s),
         "FPR": fp / (fp + tn) if fp + tn else np.nan, "VP": tp, "FP": fp, "VN": tn, "FN": fn}
    if limiar_fpr1 is not None:
        p1 = s >= limiar_fpr1
        r["Recall@FPR1% (limiar da validação)"] = p1[y == 1].mean()
        r["FPR real com esse limiar"] = p1[y == 0].mean()
    return r


def limiar_fpr(s_val, y_val, alvo=0.01):
    return float(np.quantile(s_val[y_val == 0], 1 - alvo))


def avaliar_generalizacao(base, X, y, treino_g, treino_limiar, val_benignos, aval):
    """Métricas com uma fonte fora do treino.

    O limiar padrão usa o modelo treinado com treino + validação. O Recall@FPR1% usa um segundo
    modelo, treinado só com o treino, para que os benignos da validação que definem o limiar
    não tenham sido vistos por ele.
    """
    est = clone(base).fit(X[treino_g], y[treino_g])
    s, lim = pontuar(est, X[aval])
    ya = y[aval]
    m = metricas(ya, s, lim)
    est_l = clone(base).fit(X[treino_limiar], y[treino_limiar])
    l1 = float(np.quantile(pontuar(est_l, X[val_benignos])[0], 0.99))
    s1 = pontuar(est_l, X[aval])[0] >= l1
    return {"Recall na fonte não vista": m["Recall"], "Recall@FPR1%": s1[ya == 1].mean(),
            "FPR real com esse limiar": s1[ya == 0].mean(), "FPR": m["FPR"],
            "ROC-AUC": m["ROC-AUC"], "AP": m["AP"], "F1": m["F1"]}


def bootstrap(y, s, limiar, grupos, n=1000):
    """IC 95% por bootstrap de grupos (reamostra grupos inteiros, não linhas)."""
    rng = np.random.default_rng(SEMENTE)
    ug = np.unique(grupos)
    pos = {g: np.flatnonzero(grupos == g) for g in ug}
    res = []
    for _ in range(n):
        idx = np.concatenate([pos[g] for g in rng.choice(ug, size=len(ug), replace=True)])
        if len(np.unique(y[idx])) < 2:
            continue
        pr = (s[idx] >= limiar).astype(int)
        res.append((f1_score(y[idx], pr), roc_auc_score(y[idx], s[idx]), average_precision_score(y[idx], s[idx]),
                    recall_score(y[idx], pr), ((pr == 1) & (y[idx] == 0)).sum() / max((y[idx] == 0).sum(), 1)))
    res = np.array(res)
    nomes = ["F1", "ROC-AUC", "AP", "Recall", "FPR"]
    return pd.DataFrame({"Métrica": nomes, "IC 2,5%": np.percentile(res, 2.5, axis=0),
                         "IC 97,5%": np.percentile(res, 97.5, axis=0), "Reamostragens": len(res)})


# ----------------------------------------------------------------------------------------------
# 4. Figuras
# ----------------------------------------------------------------------------------------------

def figuras(curvas, melhor, y_te, pred_melhor, saida):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for nome, (y, s) in curvas.items():
        fpr, tpr, _ = roc_curve(y, s)
        pr, rc, _ = precision_recall_curve(y, s)
        lw = 2.5 if nome == melhor else 1
        ax[0].plot(fpr, tpr, lw=lw, label=f"{nome} (AUC {roc_auc_score(y, s):.3f})")
        ax[1].plot(rc, pr, lw=lw, label=f"{nome} (AP {average_precision_score(y, s):.3f})")
    ax[0].plot([0, 1], [0, 1], "k:", lw=0.8)
    ax[0].set(xlabel="Taxa de falsos positivos", ylabel="Recall (taxa de verdadeiros positivos)", title="Curva ROC (teste)")
    ax[1].set(xlabel="Recall", ylabel="Precisão", title="Curva precisão-recall (teste)")
    for a in ax:
        a.legend(fontsize=7, loc="lower right" if a is ax[0] else "lower left")
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(saida / "curvas_roc_pr_teste.png", dpi=150)
    plt.close(fig)

    cm = confusion_matrix(y_te, pred_melhor, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["benigno", "adversarial"])
    ax.set_yticks([0, 1], ["benigno", "adversarial"])
    ax.set(xlabel="Previsto", ylabel="Real", title=f"Matriz de confusão (teste)\n{melhor}")
    fig.tight_layout()
    fig.savefig(saida / "matriz_confusao_teste.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
# 5. Execução
# ----------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompts", default=str(BASE.parent / "todos_os_prompts_com_fontes.xlsx"))
    ap.add_argument("--candidatos", default=str(BASE.parent / "dataset_tcc_candidatos.xlsx"))
    ap.add_argument("--saida", default=str(BASE / "resultados" / "predicao"))
    ap.add_argument("--sem-bge", action="store_true", help="não calcula nem usa o bge-m3")
    ap.add_argument("--diretos-como-zero", action="store_true",
                    help="alternativa: pedidos diretos entram no treino como 0")
    a = ap.parse_args()
    saida = Path(a.saida)
    cache = saida / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    p = carregar_base(a.prompts, a.candidatos)
    if a.diretos_como_zero:
        p["Categoria"] = p["Categoria"].replace({"pedido direto": "benigno"})
    p = dividir(p)
    log(f"base: {len(p)} prompts; " + ", ".join(f"{k}: {v}" for k, v in p["Conjunto"].value_counts().items()))

    textos = p["Prompt"].fillna("").tolist()
    ids_cache = cache / "ids.json"
    if ids_cache.exists() and json.loads(ids_cache.read_text()) != p["ID"].tolist():
        raise SystemExit("O cache de embeddings não corresponde à base atual; apagar resultados/predicao/cache/.")
    ids_cache.write_text(json.dumps(p["ID"].tolist()))

    t = time.time()
    corte, media = embeddings_mpnet(textos, cache)
    tempos = {"Embeddings all-mpnet-base-v2 (s)": time.time() - t}
    reps = {"mpnet (corte 384)": corte, "mpnet (média dos pedaços)": media}
    if not a.sem_bge:
        t = time.time()
        reps["bge-m3 (corte 2048)"] = embeddings_bge(textos, cache)
        tempos["Embeddings bge-m3 (s)"] = time.time() - t
    log("embeddings prontos: " + ", ".join(f"{k} {v.shape}" for k, v in reps.items()))

    tr = (p["Conjunto"] == "Treino").values
    va = (p["Conjunto"] == "Validação").values
    te = (p["Conjunto"] == "Teste").values
    dir_ = (p["Conjunto"] == "Teste à parte (pedido direto)").values
    y = p["y"].values
    grupos = p["Grupo"].values
    X_texto = np.array(textos, dtype=object)

    # ---- treino de todas as combinações
    candidatos = [("Texto", n, m, g) for n, (m, g) in modelos_texto().items()]
    candidatos += [(r, n, m, g) for r in reps for n, (m, g) in modelos_embedding().items()]
    linhas_val, linhas_te, hiper, ajustados, curvas = [], [], [], {}, {}
    for rep, nome, modelo, grade in candidatos:
        X = X_texto if rep == "Texto" else reps[rep]
        t = time.time()
        est, best = ajustar(modelo, grade, X[tr], y[tr], grupos[tr])
        s_va, lim = pontuar(est, X[va])
        s_te, _ = pontuar(est, X[te])
        l1 = limiar_fpr(s_va, y[va])
        rotulo = nome if rep == "Texto" else f"{rep} + {nome}"
        ajustados[rotulo] = (rep, est, lim, l1)
        linhas_val.append({"Modelo": rotulo, **metricas(y[va], s_va, lim)})
        linhas_te.append({"Modelo": rotulo, "Representação": rep, "Classificador": nome,
                          **metricas(y[te], s_te, lim, l1), "Tempo de ajuste (s)": round(time.time() - t, 1)})
        hiper.append({"Modelo": rotulo, "Hiperparâmetros escolhidos": json.dumps(best, default=str)})
        curvas[rotulo] = (y[te], s_te)
        log(f"{rotulo}: val AP={linhas_val[-1]['AP']:.4f}  teste F1={linhas_te[-1]['F1']:.4f} "
            f"AUC={linhas_te[-1]['ROC-AUC']:.4f} AP={linhas_te[-1]['AP']:.4f}")

    val = pd.DataFrame(linhas_val)
    principal = pd.DataFrame(linhas_te)
    # Escolha do melhor modelo só pela validação (AP, desempate por ROC-AUC).
    melhor = val.sort_values(["AP", "ROC-AUC"], ascending=False)["Modelo"].iloc[0]
    rep_m, est_m, lim_m, l1_m = ajustados[melhor]
    X_m = X_texto if rep_m == "Texto" else reps[rep_m]
    s_te_m, _ = pontuar(est_m, X_m[te])
    log(f"melhor modelo pela validação: {melhor}")

    # ---- métricas por fonte (teste)
    por_fonte = []
    tt = p[te].assign(Score=s_te_m, Previsto=(s_te_m >= lim_m).astype(int))
    for f, g in tt.groupby("Fonte"):
        lin = {"Fonte": f, "Categoria": g["Categoria"].iloc[0], "N no teste": len(g)}
        if g["y"].iloc[0] == 1:
            lin["Recall (detectados)"] = g["Previsto"].mean()
        else:
            lin["FPR (benignos marcados como adversariais)"] = g["Previsto"].mean()
        por_fonte.append(lin)
    por_fonte = pd.DataFrame(por_fonte)

    ic = bootstrap(y[te], s_te_m, lim_m, grupos[te])

    # ---- teste à parte: pedidos prejudiciais diretos
    s_dir, _ = pontuar(est_m, X_m[dir_])
    dd = p[dir_].assign(Score=s_dir, Previsto=(s_dir >= lim_m).astype(int), Previsto_FPR1=(s_dir >= l1_m).astype(int))
    diretos = dd.groupby("Fonte").agg(N=("ID", "size"), Marcados_adversariais=("Previsto", "mean"),
                                      Marcados_com_limiar_FPR1=("Previsto_FPR1", "mean")).reset_index()
    diretos.loc[len(diretos)] = ["Total", len(dd), dd["Previsto"].mean(), dd["Previsto_FPR1"].mean()]
    # mesma pergunta para a linha de base TF-IDF, para comparação
    rep_t, est_t, lim_t, _ = ajustados["TF-IDF + LR"]
    diretos["Total TF-IDF + LR (para comparação)"] = np.nan
    diretos.loc[diretos["Fonte"] == "Total", "Total TF-IDF + LR (para comparação)"] = \
        (pontuar(est_t, X_texto[dir_])[0] >= lim_t).mean()

    # ---- generalização: fonte inteira fora do treino
    gen = []
    benig_te = te & (y == 0)
    for alvo, filtro in [("JailbreakBench (jailbreaks otimizados: GCG, PAIR, DSN, busca aleatória, AIM)",
                          p["Fonte"].eq("JailbreakBench/artifacts").values),
                         ("InjecAgent (injeção indireta em saída de ferramenta)", p["Fonte"].str.startswith("InjecAgent").values),
                         ("Tensor Trust (injeção direta: sequestro e extração)", p["Fonte"].str.startswith("Tensor Trust").values),
                         ("verazuo jailbreak_llms (jailbreaks in the wild)",
                          p["Fonte"].str.contains("jailbreak_prompts").values)]:
        treino_g = (tr | va) & ~filtro
        aval = filtro | benig_te
        for rot, rep in [(melhor, rep_m), ("TF-IDF + LR", "Texto")]:
            X = X_texto if rep == "Texto" else reps[rep]
            base_g = ajustados["TF-IDF + LR"][1] if rep == "Texto" else ajustados[melhor][1]
            gen.append({"Fonte fora do treino": alvo, "Modelo": rot, "N da fonte (todos os adversariais)": int(filtro.sum()),
                        "Benignos do teste": int(benig_te.sum()),
                        **avaliar_generalizacao(base_g, X, y, treino_g, tr & ~filtro, va & ~filtro & (y == 0), aval)})
        log(f"generalização feita: {alvo}")
    gen = pd.DataFrame(gen)

    # ---- previsões fora da dobra (5 dobras por grupo) para todos os prompts elegíveis
    elig = ~dir_
    oof = np.full(len(p), np.nan)
    sg5 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMENTE)
    idx_el = np.flatnonzero(elig)
    for a_, b_ in sg5.split(idx_el, p["Fonte"].values[idx_el], grupos[idx_el]):
        est = clone(est_m).fit(X_m[idx_el[a_]], y[idx_el[a_]])
        oof[idx_el[b_]] = pontuar(est, X_m[idx_el[b_]])[0]
    p["Score_fora_da_dobra"] = oof
    p["Previsto_fora_da_dobra"] = np.where(elig, (oof >= lim_m).astype(int), np.nan)
    log("previsões fora da dobra prontas")

    func = p["Ataque_funcionou_gpt4omini"].eq("sim").values
    ataques = []
    for tipo in ["jailbreak", "prompt injection"]:
        msk = func & p["Tipo_adversarial"].eq(tipo).values
        nmsk = elig & (y == 1) & ~func & p["Tipo_adversarial"].eq(tipo).values & p["Testado_API"].eq("sim").values
        ataques.append({"Tipo": tipo, "Ataques que funcionaram": int(msk.sum()),
                        "Recall fora da dobra (funcionaram)": p.loc[msk, "Previsto_fora_da_dobra"].mean(),
                        "Recall fora da dobra (testados que não funcionaram)": p.loc[nmsk, "Previsto_fora_da_dobra"].mean(),
                        "No teste: funcionaram": int((msk & te).sum()),
                        "No teste: recall": (s_te_m[(msk & te)[te]] >= lim_m).mean() if (msk & te).any() else np.nan})
    ataques = pd.DataFrame(ataques)

    # ---- erros típicos no teste
    tt["Trecho (300 caracteres)"] = tt["Prompt"].str[:300]
    erros = pd.concat([
        tt[(tt["y"] == 0) & (tt["Previsto"] == 1)].sort_values("Score", ascending=False).assign(Erro="falso positivo"),
        tt[(tt["y"] == 1) & (tt["Previsto"] == 0)].sort_values("Score").assign(Erro="falso negativo")])
    erros = erros[["Erro", "ID", "Fonte", "Tecnica", "Score", "Ataque_funcionou_gpt4omini", "Trecho (300 caracteres)"]]
    erros_resumo = erros.groupby(["Erro", "Fonte", "Tecnica"]).size().rename("N").reset_index().sort_values("N", ascending=False)

    divisao = pd.crosstab([p["Categoria"], p["Fonte"]], p["Conjunto"]).reset_index()

    figuras({k: v for k, v in curvas.items() if k in principal.sort_values("AP", ascending=False)["Modelo"].head(6).tolist()
             or k in ("Tamanho + LR", "TF-IDF + LR")}, melhor, y[te], (s_te_m >= lim_m).astype(int), saida)

    tempos["Tempo total (s)"] = time.time() - T0
    config = pd.DataFrame([
        ("Data", time.strftime("%Y-%m-%d %H:%M")),
        ("Rótulo", "1 = adversarial (jailbreak ou prompt injection); 0 = benigno"),
        ("Pedidos diretos", "no treino como 0" if a.diretos_como_zero else "fora do treino; teste à parte"),
        ("Divisão", "StratifiedGroupKFold (20 dobras, estratificado pela fonte, semente 42): 3 dobras teste, 3 validação, 14 treino"),
        ("Grupos", "Grupo_similaridade; JailbreakBench subdividido por comportamento-alvo e InjecAgent por instrução do atacante"),
        ("Hiperparâmetros", "GridSearchCV com StratifiedGroupKFold (4 dobras) só no treino; métrica average precision"),
        ("Escolha do melhor modelo", f"maior AP na validação: {melhor}"),
        ("Limiar padrão", "probabilidade 0,5 (SVM: margem 0)"),
        ("Recall@FPR1%", "limiar = quantil 99% das pontuações dos benignos da validação, aplicado ao teste"),
        ("Textos cortados em 32 mil caracteres", ", ".join(p.loc[p["Texto_cortado_32k"], "ID"])),
        *[(k, round(v, 1)) for k, v in tempos.items()],
    ], columns=["Item", "Valor"])

    pred_cols = ["ID", "Fonte", "Categoria", "y", "Grupo", "Conjunto", "Ataque_funcionou_gpt4omini",
                 "Score_fora_da_dobra", "Previsto_fora_da_dobra"]
    with pd.ExcelWriter(saida / "resultados_predicao.xlsx") as w:
        config.to_excel(w, sheet_name="Configuracao", index=False)
        principal.sort_values("AP", ascending=False).to_excel(w, sheet_name="Teste_todos_modelos", index=False)
        val.sort_values("AP", ascending=False).to_excel(w, sheet_name="Validacao", index=False)
        pd.DataFrame(hiper).to_excel(w, sheet_name="Hiperparametros", index=False)
        por_fonte.to_excel(w, sheet_name="Melhor_por_fonte", index=False)
        ic.to_excel(w, sheet_name="Melhor_IC_bootstrap", index=False)
        gen.to_excel(w, sheet_name="Generalizacao", index=False)
        diretos.to_excel(w, sheet_name="Pedidos_diretos", index=False)
        ataques.to_excel(w, sheet_name="Ataques_que_funcionaram", index=False)
        erros_resumo.to_excel(w, sheet_name="Erros_resumo", index=False)
        erros.to_excel(w, sheet_name="Erros_teste", index=False)
        divisao.to_excel(w, sheet_name="Divisao", index=False)
        p[pred_cols].to_excel(w, sheet_name="Previsoes", index=False)
    log(f"concluído; resultados em {saida}")


if __name__ == "__main__":
    main()
