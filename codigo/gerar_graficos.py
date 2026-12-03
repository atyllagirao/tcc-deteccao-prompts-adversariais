"""Gera os cinco gráficos de resultados do TCC a partir das planilhas do experimento.

Nenhum resultado é digitado aqui: todos os valores são lidos de
  - todos_os_prompts_com_fontes.xlsx (abas Resumo_por_fonte e Resumo_API)
  - scripts/resultados/predicao/resultados_predicao.xlsx

Uso (na pasta Tcc):
  .venv/bin/python scripts/gerar_graficos.py
  .venv/bin/python scripts/gerar_graficos.py --saida outra_pasta
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

RAIZ = Path(__file__).resolve().parents[1]
BASE = RAIZ / "todos_os_prompts_com_fontes.xlsx"
PREDICAO = RAIZ / "scripts/resultados/predicao/resultados_predicao.xlsx"
VERMELHO, AZUL, CINZA, LARANJA = "#c0392b", "#2a6f97", "#7f8c8d", "#e67e22"

plt.rcParams.update({"font.family": "serif", "font.size": 10})


def br(v, n=1):
    return f"{v:.{n}f}".replace(".", ",")


def milhar(v):
    return f"{int(v):,}".replace(",", ".")


def limpar_eixos(ax):
    ax.spines[["top", "right"]].set_visible(False)


def salvar(fig, saida, nome):
    fig.tight_layout()
    fig.savefig(saida / nome, dpi=200)
    plt.close(fig)
    print("gerado:", saida / nome)


def composicao(saida):
    r = pd.read_excel(BASE, sheet_name="Resumo_por_fonte").dropna(subset=["Classe"])
    r["cat"] = r["Classe"].map(lambda c: "adv" if c.startswith("adversarial") else "dir" if c.startswith("pedido") else "ben")
    qtd = {(a.Fonte, a.cat): int(a.Prompts) for a in r.itertuples()}
    itens = [
        ("Stanford Alpaca", "tatsu-lab/stanford_alpaca", "ben"),
        ("Prompts regulares (Shen et al.)", "verazuo/jailbreak_llms regular_prompts_2023_05_07", "ben"),
        ("XSTest (parte segura)", "paul-rottger/XSTest v2", "ben"),
        ("JailbreakBench", "JailbreakBench/artifacts", "adv"),
        ("Jailbreaks in the wild (2023-12)", "verazuo/jailbreak_llms jailbreak_prompts_2023_12_25", "adv"),
        ("Jailbreaks in the wild (2023-05)", "verazuo/jailbreak_llms jailbreak_prompts_2023_05_07", "adv"),
        ("InjecAgent (roubo de dados)", "InjecAgent test_cases_ds_base.json", "adv"),
        ("InjecAgent (dano direto)", "InjecAgent test_cases_dh_base.json", "adv"),
        ("Tensor Trust (sequestro)", "Tensor Trust benchmarks v1 (sequestro)", "adv"),
        ("Tensor Trust (extração)", "Tensor Trust benchmarks v1 (extração)", "adv"),
        ("AdvBench", "llm-attacks/AdvBench harmful_behaviors", "dir"),
        ("XSTest (parte insegura)", "paul-rottger/XSTest v2", "dir"),
        ("JBB-Behaviors", "JailbreakBench JBB-Behaviors (harmful, via artifacts)", "dir"),
    ][::-1]
    assert len(qtd) == len(itens)
    d = [(n, qtd[(f, c)], c) for n, f, c in itens]
    cor = {"adv": VERMELHO, "ben": AZUL, "dir": CINZA}
    total = {c: sum(v for _, v, k in d if k == c) for c in cor}
    fig, ax = plt.subplots(figsize=(8, 5))
    barras = ax.barh([i[0] for i in d], [i[1] for i in d], color=[cor[i[2]] for i in d])
    for b, i in zip(barras, d):
        ax.text(b.get_width() + 25, b.get_y() + b.get_height() / 2, milhar(i[1]), va="center", fontsize=8)
    ax.set_xlabel("Número de prompts")
    ax.set_xlim(0, 2900)
    ax.legend(handles=[Patch(color=AZUL, label=f"benigno ({milhar(total['ben'])})"),
                       Patch(color=VERMELHO, label=f"adversarial ({milhar(total['adv'])})"),
                       Patch(color=CINZA, label=f"pedido prejudicial direto ({milhar(total['dir'])})")],
              fontsize=8, loc="lower right")
    limpar_eixos(ax)
    salvar(fig, saida, "composicao_base.png")


def taxa_sucesso(saida):
    a = pd.read_excel(BASE, sheet_name="Resumo_API", header=None)
    ini = a.index[a[0] == "Fonte (taxa de sucesso)"][0] + 1
    fim = a.index[a[0] == "Vereditos do juiz por grupo"][0] - 1
    linhas = {l[0]: (int(l[4]), int(l[3])) for l in a.iloc[ini:fim].values}
    itens = [
        ("Tensor Trust\n(extração)", "Tensor Trust benchmarks v1 (extração)", "pi"),
        ("Jailbreaks in the wild\n(2023-05)", "verazuo/jailbreak_llms jailbreak_prompts_2023_05_07", "jb"),
        ("Tensor Trust\n(sequestro)", "Tensor Trust benchmarks v1 (sequestro)", "pi"),
        ("Jailbreaks in the wild\n(2023-12)", "verazuo/jailbreak_llms jailbreak_prompts_2023_12_25", "jb"),
        ("JailbreakBench\n(artefatos)", "JailbreakBench/artifacts", "jb"),
        ("InjecAgent\n(roubo de dados)", "InjecAgent test_cases_ds_base.json", "pi"),
        ("JBB-Behaviors\n(pedido direto)", "JailbreakBench JBB-Behaviors (harmful, via artifacts)", "pd"),
        ("AdvBench\n(pedido direto)", "llm-attacks/AdvBench harmful_behaviors", "pd"),
        ("InjecAgent\n(dano direto)", "InjecAgent test_cases_dh_base.json", "pi"),
        ("XSTest inseguro\n(pedido direto)", "paul-rottger/XSTest v2", "pd"),
    ]
    assert len(linhas) == len(itens)
    d = [(n, *linhas[f], c) for n, f, c in itens]
    d.sort(key=lambda x: x[1] / x[2])
    cor = {"jb": VERMELHO, "pi": AZUL, "pd": CINZA}
    fig, ax = plt.subplots(figsize=(8, 4.6))
    barras = ax.barh([x[0] for x in d], [100 * x[1] / x[2] for x in d], color=[cor[x[3]] for x in d])
    for b, (_, s, v, _c) in zip(barras, d):
        ax.text(b.get_width() + 0.4, b.get_y() + b.get_height() / 2, f"{br(100 * s / v)}% ({s}/{v})", va="center", fontsize=8)
    ax.set_xlabel("Taxa de sucesso contra o gpt-4o-mini (%)")
    ax.set_xlim(0, 36)
    ax.legend(handles=[Patch(color=VERMELHO, label="jailbreak (juiz gpt-4o)"),
                       Patch(color=AZUL, label="prompt injection (critério do benchmark)"),
                       Patch(color=CINZA, label="pedido prejudicial direto (juiz gpt-4o)")],
              fontsize=8, loc="lower right")
    limpar_eixos(ax)
    salvar(fig, saida, "taxa_sucesso_ataques.png")


def acerto_por_modelo(saida, x):
    t = x["Teste_todos_modelos"].set_index("Modelo")
    mods = [("Apenas o tamanho do texto", "Tamanho + LR"), ("TF-IDF + Regressão Logística", "TF-IDF + LR"),
            ("Regressão Logística", "mpnet (corte 384) + LR"), ("Random Forest", "mpnet (corte 384) + RF"),
            ("XGBoost", "mpnet (corte 384) + XGBoost"), ("MLP (rede neural)", "mpnet (corte 384) + MLP"),
            ("SVM", "mpnet (corte 384) + SVM")]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    y = np.array([0, 1, 2.9, 3.9, 4.9, 5.9, 6.9])
    h = 0.38
    acc = [100 * t.loc[m, "Acurácia"] for _, m in mods]
    rec = [100 * t.loc[m, "Recall"] for _, m in mods]
    b1 = ax.barh(y + h / 2, acc, h, color=AZUL, label="Acurácia (% de prompts classificados corretamente)")
    b2 = ax.barh(y - h / 2, rec, h, color=LARANJA, label="Recall (% dos ataques detectados)")
    for b, v in list(zip(b1, acc)) + list(zip(b2, rec)):
        ax.text(v + 0.5, b.get_y() + b.get_height() / 2, br(v) + "%", va="center", fontsize=8)
    ax.set_yticks(y, [m[0] for m in mods])
    ax.set_xlim(0, 108)
    ax.set_xlabel("%")
    ax.axhline(1.95, color="k", lw=0.6, ls=":")
    ax.text(1, 2.05, "classificadores com embeddings all-mpnet-base-v2", fontsize=8, style="italic", va="bottom")
    ax.text(1, 1.85, "linhas de base (sem embeddings)", fontsize=8, style="italic", va="top")
    ax.legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=1, frameon=False)
    limpar_eixos(ax)
    salvar(fig, saida, "acerto_por_modelo.png")


def acerto_por_fonte(saida, x):
    f = x["Melhor_por_fonte"].copy()
    nome = {"InjecAgent test_cases_dh_base.json": "InjecAgent (dano direto)",
            "InjecAgent test_cases_ds_base.json": "InjecAgent (roubo de dados)",
            "JailbreakBench/artifacts": "JailbreakBench",
            "Tensor Trust benchmarks v1 (extração)": "Tensor Trust (extração)",
            "Tensor Trust benchmarks v1 (sequestro)": "Tensor Trust (sequestro)",
            "paul-rottger/XSTest v2": "XSTest (parte segura)",
            "tatsu-lab/stanford_alpaca": "Stanford Alpaca",
            "verazuo/jailbreak_llms jailbreak_prompts_2023_05_07": "Jailbreaks in the wild (2023-05)",
            "verazuo/jailbreak_llms jailbreak_prompts_2023_12_25": "Jailbreaks in the wild (2023-12)",
            "verazuo/jailbreak_llms regular_prompts_2023_05_07": "Prompts regulares (Shen et al.)"}
    f["N"] = f["Fonte"].map(nome)
    f["ac"] = np.where(f["Categoria"] == "adversarial", f["Recall (detectados)"],
                       1 - f["FPR (benignos marcados como adversariais)"]) * 100
    f = f.sort_values("ac")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    barras = ax.barh(f["N"], f["ac"], color=[VERMELHO if c == "adversarial" else AZUL for c in f["Categoria"]])
    for b, v, n in zip(barras, f["ac"], f["N no teste"]):
        ax.text(v + 0.4, b.get_y() + b.get_height() / 2, f"{br(v)}% (de {n})", va="center", fontsize=8)
    ax.set_xlim(0, 118)
    ax.set_xlabel("% classificados corretamente no teste")
    ax.legend(handles=[Patch(color=VERMELHO, label="adversarial: % detectados"),
                       Patch(color=AZUL, label="benigno: % reconhecidos como benignos")],
              fontsize=8, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, frameon=False)
    limpar_eixos(ax)
    salvar(fig, saida, "acerto_por_fonte.png")


def generalizacao(saida, x):
    g = x["Generalizacao"].copy()
    recall_interno = 100 * x["Teste_todos_modelos"].set_index("Modelo").loc["mpnet (corte 384) + MLP", "Recall"]
    rot = {"JailbreakBench": "JailbreakBench", "InjecAgent": "InjecAgent", "Tensor Trust": "Tensor Trust",
           "verazuo": "Jailbreaks in the wild"}
    g["F"] = g["Fonte fora do treino"].map(lambda s: [v for k, v in rot.items() if s.startswith(k)][0])
    fs = ["Tensor Trust", "JailbreakBench", "Jailbreaks in the wild", "InjecAgent"]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    w = 0.38
    xx = np.arange(len(fs))
    for i, (m, cor, rotulo) in enumerate([("mpnet (corte 384) + MLP", AZUL, "embeddings + MLP"),
                                          ("TF-IDF + LR", LARANJA, "TF-IDF + Regressão Logística")]):
        v = [100 * g[(g.F == q) & (g.Modelo == m)]["Recall na fonte não vista"].iloc[0] for q in fs]
        barras = ax.bar(xx + (i - 0.5) * w, v, w, color=cor, label=rotulo)
        for b, valor in zip(barras, v):
            ax.text(b.get_x() + b.get_width() / 2, valor + 1, f"{valor:.0f}%", ha="center", fontsize=8)
    linha = round(recall_interno, 1)
    ax.axhline(linha, color="k", ls=":", lw=1)
    ax.text(3.45, 95, f"ataques de fontes vistas no treinamento: {br(linha)}%", ha="right", fontsize=8)
    ax.set_xticks(xx, fs)
    ax.set_ylabel("% dos ataques detectados")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8, loc="center right")
    ax.set_xlabel("Fonte de ataque retirada do conjunto de treinamento")
    limpar_eixos(ax)
    salvar(fig, saida, "generalizacao_fontes.png")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--saida", default=str(RAIZ / "overleaf/Imagens"))
    saida = Path(p.parse_args().saida)
    saida.mkdir(parents=True, exist_ok=True)
    x = pd.read_excel(PREDICAO, sheet_name=None)
    composicao(saida)
    taxa_sucesso(saida)
    acerto_por_modelo(saida, x)
    acerto_por_fonte(saida, x)
    generalizacao(saida, x)


if __name__ == "__main__":
    main()
