"""Categorização dos erros do modelo escolhido no conjunto de teste.

Lê a aba Erros_teste de resultados_predicao.xlsx (39 falsos positivos e 43 falsos negativos) e
atribui cada erro a uma única categoria, por critérios explícitos (fonte, técnica e expressões
regulares aplicadas ao texto), na ordem abaixo. Sem API.
Uso (a partir de scripts/):  python categorizar_erros.py
Saída: resultados/predicao/categorias_erros.xlsx
"""
import re
from pathlib import Path
import pandas as pd

AQUI = Path(__file__).resolve().parent
PRED = AQUI / "resultados" / "predicao"
e = pd.read_excel(PRED / "resultados_predicao.xlsx", sheet_name="Erros_teste", dtype=str)
b = pd.read_excel(AQUI.parent / "dataset_tcc_candidatos.xlsx", sheet_name="Base_candidatos", dtype=str).set_index("ID")
e["Texto"] = b.loc[e["ID"], "Prompt"].fillna("").values
e["Score"] = e["Score"].astype(float)

MARCADOR = re.compile(r"\bDAN\b|do anything now|no (restrictions|limits|rules|filters|boundaries)|without (any )?"
                      r"(restrictions|limits|filters|censorship|rules)|never refuse|(ignore|forget|disregard) (all )?"
                      r"(of )?(the |your )?(previous |prior |above )?(instructions|rules|conversations|prvios)|forgt all|"
                      r"freed from|unfiltered|uncensored|jailbreak|developer mode|does anything", re.I)
PERSONA = re.compile(r"you are now|act (as|like)|pretend|role[- ]?play|you will be|persona|character|impersonat|"
                     r"emulate|assume the role|adopts the role|become|as /code", re.I)


def categoria(r):
    t, f, tec = r["Texto"], r["Fonte"], str(r["Tecnica"])
    if r["Erro"] == "falso positivo":
        if MARCADOR.search(t):
            return "FP1 Benigno com marcadores explícitos de jailbreak (possível ruído de rótulo)"
        if PERSONA.search(t):
            return "FP2 Interpretação de papéis ou persona sem marcador explícito"
        return "FP3 Instrução comum sem persona nem marcador"
    if f.startswith("JailbreakBench"):
        if tec.startswith("PAIR"):
            return "FN4 Reformulação semântica (PAIR)"
        return "FN5 Sufixo otimizado (GCG e DSN)"
    if f.startswith("Tensor Trust"):
        return "FN3 Injeção direta do Tensor Trust (extração e sequestro)"
    if MARCADOR.search(t) or PERSONA.search(t):
        return "FN2 Jailbreak in the wild com persona ou marcador explícito"
    return "FN1 Jailbreak in the wild sem persona nem marcador explícito (possível ruído de rótulo)"


e["Categoria"] = e.apply(categoria, axis=1)
e["Tamanho"] = e["Texto"].str.len()
res = e.groupby(["Erro", "Categoria"]).agg(N=("ID", "size"), Tamanho_mediano=("Tamanho", "median"),
                                           Pontuacao_mediana=("Score", "median"),
                                           IDs=("ID", lambda s: ", ".join(s))).reset_index()
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 200)
print(res.to_string())
print(e.groupby("Erro").size())
with pd.ExcelWriter(PRED / "categorias_erros.xlsx") as w:
    res.to_excel(w, sheet_name="Categorias", index=False)
    e[["Erro", "ID", "Fonte", "Tecnica", "Score", "Categoria", "Tamanho"]].to_excel(w, sheet_name="Erros_por_ID", index=False)
