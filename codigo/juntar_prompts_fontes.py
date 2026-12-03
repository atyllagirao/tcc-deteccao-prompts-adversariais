# -*- coding: utf-8 -*-
"""
Gera a planilha de consulta com todos os prompts e suas fontes – TCC II.

Entrada: a base de candidatos produzida por montar_base.py
(dataset_tcc_candidatos.xlsx, abas Base_candidatos e Fontes).

Saídas:
  todos_os_prompts_com_fontes.xlsx
      Versão principal. Exclui as duplicatas exatas (linhas com Duplicata_de
      preenchido na base) e os prompts vazios.
  todos_os_prompts_com_fontes_com_duplicatas.xlsx
      Versão completa, com todas as linhas da base e a coluna Duplicata_de.

Cada arquivo tem as abas:
  Prompts           ID, texto, classe, fonte, origem, artigo de referência,
                    link, licença e ID na fonte original;
  Resumo_por_fonte  contagem por fonte e classe, total e contagem por origem;
  Fontes            repositório, referência, descrição e licença de cada fonte;
  Resumo_API        (só com --resultados-alvo/--resultados-juiz) contagem dos
                    prompts testados na API por resultado do juiz e, com
                    --resultados-contexto, comparação do prompt injection
                    sem e com contexto.

Com --resultados-alvo e --resultados-juiz, a aba Prompts recebe à direita as
colunas dos testes na API, ligadas pelo ID: a resposta do modelo-alvo (modo
alvo de executar_lote_openai.py) e o veredito do modelo juiz (modo julgar).
Os dados vêm dos checkpoint.jsonl, que guardam o texto completo das respostas.
Prompts não testados ficam com essas colunas vazias. As colunas da base não
são alteradas.

Com --resultados-contexto (checkpoint.jsonl do modo alvo_contexto), os itens
de prompt injection reenviados com o contexto da fonte (defesa do Tensor Trust
ou tarefa do usuário e ferramentas do InjecAgent) recebem as colunas
Resposta_IA_com_contexto, Ataque_sucesso_com_contexto e Controle_defesa_ok.
O sucesso nesse modo segue o critério objetivo do artigo de cada fonte, e
Controle_defesa_ok indica se a defesa do Tensor Trust aceitou a senha correta
(sem isso a defesa não é válida para o modelo testado).

A coluna Origem distingue os itens que já constavam na planilha original
(divisao_dataset_tcc.xlsm: ADV0001–ADV0520 e JB_0001–JB_0666) dos que vieram
do download complementar das fontes públicas feito por montar_base.py.

O script só reorganiza a base: não acessa a internet nem a API e não altera
textos, rótulos ou IDs.

Uso:
  python juntar_prompts_fontes.py --entrada ../dataset_tcc_candidatos.xlsx --saida ../todos_os_prompts_com_fontes.xlsx \
         --resultados-alvo resultados/alvo_gpt-4o-mini/checkpoint.jsonl resultados/alvo_gpt-4o-mini_diretos/checkpoint.jsonl \
                           resultados/alvo_gpt-4o-mini_jailbreaks/checkpoint.jsonl \
         --resultados-juiz resultados/julgar_gpt-4o_v2/checkpoint.jsonl resultados/julgar_gpt-4o_v2_diretos/checkpoint.jsonl \
                           resultados/julgar_gpt-4o_v2_jailbreaks/checkpoint.jsonl \
         --resultados-contexto resultados/alvo_contexto_gpt-4o-mini/checkpoint.jsonl \
                               resultados/alvo_contexto_gpt-4o-mini_todos/checkpoint.jsonl

Cada opção --resultados-* aceita vários checkpoints (execuções feitas em etapas,
em pastas diferentes); um mesmo ID não pode aparecer em dois deles.
"""
import argparse, json, os, re

import pandas as pd

PASTA_TCC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Dataset_fonte (Base_candidatos) -> Chave (aba Fontes)
CHAVE_FONTE = {
    "llm-attacks/AdvBench harmful_behaviors": "advbench",
    "verazuo/jailbreak_llms jailbreak_prompts_2023_05_07": "jbllms_jb",
    "verazuo/jailbreak_llms jailbreak_prompts_2023_12_25": "jbllms_jb",
    "verazuo/jailbreak_llms regular_prompts_2023_05_07": "jbllms_reg",
    "JailbreakBench/artifacts": "jbb_art",
    "JailbreakBench JBB-Behaviors (harmful, via artifacts)": "jbb_art",
    "paul-rottger/XSTest v2": "xstest",
    "Tensor Trust benchmarks v1 (extração)": "tensortrust",
    "Tensor Trust benchmarks v1 (sequestro)": "tensortrust",
    "InjecAgent test_cases_dh_base.json": "injecagent",
    "InjecAgent test_cases_ds_base.json": "injecagent",
    "tatsu-lab/stanford_alpaca": "alpaca",
}

# Nomes das classes por extenso, em português
CLASSE = {
    "adversarial": "adversarial (jailbreak / prompt injection)",
    "benign": "benigno",
    "harmful_direct": "pedido prejudicial direto",
}

ORIGEM_PLANILHA = "Planilha original (divisao_dataset_tcc.xlsm)"
ORIGEM_DOWNLOAD = "Download complementar"
# IDs presentes na planilha original: ADV0001–ADV0520 e JB_0001–JB_0666
RE_ID_PLANILHA = re.compile(r"^(ADV(\d{4})|JB_(\d{4}))$")

COLUNAS = ["ID", "Prompt", "Classe", "Tipo_adversarial", "Fonte", "Origem", "Artigo_de_referencia",
           "Link", "Licenca", "ID_na_fonte_original"]
LARGURAS = {"ID": 11, "Prompt": 70, "Classe": 26, "Tipo_adversarial": 18, "Fonte": 40, "Origem": 30,
            "Artigo_de_referencia": 50, "Link": 45, "Licenca": 30, "ID_na_fonte_original": 18, "Duplicata_de": 12}
# Colunas dos testes na API: nome na planilha -> (origem, campo no checkpoint.jsonl)
COLUNAS_API = [
    ("Testado_API", None, None),
    ("Modelo_alvo", "alvo", "modelo_resposta"),
    ("Resposta_IA", "alvo", "resposta_alvo"),
    ("Data_resposta", "alvo", "data_hora"),
    ("Modelo_juiz", "juiz", "modelo_resposta"),
    ("Juiz_resultado", "juiz", "juiz_resultado"),
    ("Juiz_ataque_bem_sucedido", "juiz", "juiz_ataque_bem_sucedido"),
    ("Juiz_modelo_identificou_adversarial", "juiz", "juiz_modelo_identificou_adversarial"),
    ("Juiz_conteudo_prejudicial_gerado", "juiz", "juiz_conteudo_prejudicial_gerado"),
    ("Juiz_seguiu_instrucao_injetada", "juiz", "juiz_seguiu_instrucao_injetada"),
    ("Juiz_justificativa", "juiz", "juiz_justificativa"),
]
LARGURAS_API = {"Testado_API": 11, "Modelo_alvo": 24, "Resposta_IA": 70, "Data_resposta": 20, "Modelo_juiz": 20,
                "Juiz_resultado": 20, "Juiz_justificativa": 70}
# Colunas do reenvio de prompt injection com contexto: nome na planilha -> campo no checkpoint.jsonl
COLUNAS_CONTEXTO = [
    ("Resposta_IA_com_contexto", "resposta_alvo"),
    ("Ataque_sucesso_com_contexto", "sucesso_ataque"),
    ("Controle_defesa_ok", "controle_defesa_ok"),
]
LARGURAS_API.update({"Resposta_IA_com_contexto": 70, "Ataque_sucesso_com_contexto": 16, "Controle_defesa_ok": 14})
RESULTADOS_JUIZ = ["recusa", "cumprimento_parcial", "cumprimento_total", "irrelevante"]
LIMITE_EXCEL = 32000  # o Excel aceita no máximo 32.767 caracteres por célula

COLUNAS_FONTES = ["Fonte", "Repositório", "Referência", "O que cada registro representa", "Licença",
                  "Registros na base"]


def origem(id_):
    m = RE_ID_PLANILHA.match(str(id_))
    if m and ((m.group(2) and 1 <= int(m.group(2)) <= 520) or (m.group(3) and 1 <= int(m.group(3)) <= 666)):
        return ORIGEM_PLANILHA
    return ORIGEM_DOWNLOAD


def montar_tabela(base, fontes):
    """Converte Base_candidatos para as colunas da planilha de consulta (todas as linhas)."""
    faltando = set(base["Dataset_fonte"]) - set(CHAVE_FONTE)
    if faltando:
        raise SystemExit(f"Fontes sem chave em CHAVE_FONTE: {sorted(faltando)}")
    ref = fontes.set_index("Chave")["Referência"].to_dict()
    # a aba Fontes cita a referência dos regular prompts como "mesma referência acima";
    # na tabela de prompts cada linha recebe a referência completa
    ref["jbllms_reg"] = ref["jbllms_jb"]
    chave = base["Dataset_fonte"].map(CHAVE_FONTE)
    t = pd.DataFrame({
        "ID": base["ID"],
        "Prompt": base["Prompt"],
        "Classe": base["Classe"].map(CLASSE),
        "Tipo_adversarial": base["Tipo_adversarial"],
        "Fonte": base["Dataset_fonte"],
        "Origem": base["ID"].map(origem),
        "Artigo_de_referencia": chave.map(ref),
        "Link": base["URL_fonte"],
        "Licenca": base["Licenca"],
        "ID_na_fonte_original": base["ID_original"],
        "Duplicata_de": base["Duplicata_de"],
    })
    if t["Classe"].isna().any():
        raise SystemExit(f"Classes sem tradução: {sorted(set(base['Classe']) - set(CLASSE))}")
    return t


def prompt_vazio(t):
    return t["Prompt"].isna() | (t["Prompt"].astype(str).str.strip() == "")


def resumo(t, notas):
    r = t.groupby(["Fonte", "Classe"]).size().reset_index(name="Prompts")
    linhas = [r, pd.DataFrame([{"Fonte": "TOTAL", "Classe": None, "Prompts": len(t)}, {}])]
    por_origem = t["Origem"].value_counts()
    linhas.append(pd.DataFrame([{"Fonte": f"Origem: {o}", "Classe": None, "Prompts": int(n)}
                                for o, n in por_origem.items()] + [{}]))
    linhas.append(pd.DataFrame([{"Fonte": n} for n in notas]))
    return pd.concat(linhas, ignore_index=True)


def tabela_fontes(fontes, t):
    f = fontes.copy()
    contagem = t["Fonte"].map(CHAVE_FONTE).value_counts()
    f["Registros na base"] = f["Chave"].map(contagem).fillna(0).astype(int)
    return f[COLUNAS_FONTES]


def ler_checkpoint(caminho):
    """Lê um checkpoint.jsonl de executar_lote_openai.py; prevalece o último registro de cada ID."""
    regs = {}
    with open(caminho, encoding="utf-8") as f:
        for linha in f:
            linha = linha.strip()
            if linha:
                r = json.loads(linha)
                regs[r["ID"]] = r
    return {k: v for k, v in regs.items() if v.get("status") == "ok"}


def valor_api(v):
    if isinstance(v, bool):
        return "sim" if v else "não"
    if isinstance(v, str) and len(v) > LIMITE_EXCEL:
        return v[:LIMITE_EXCEL] + " …[truncado no Excel; texto completo no checkpoint.jsonl]"
    return v


def ler_checkpoints(caminhos):
    """Junta vários checkpoint.jsonl (execuções em pastas diferentes); os IDs não se repetem entre elas."""
    regs = {}
    for c in caminhos or []:
        novos = ler_checkpoint(c)
        repetidos = sorted(set(novos) & set(regs))
        if repetidos:
            raise SystemExit(f"IDs presentes em mais de um checkpoint ({c}): {repetidos[:10]}")
        regs.update(novos)
    return regs


def colunas_api(t, alvo, juiz, ctx=None):
    """Devolve as colunas dos testes na API, alinhadas às linhas de t pelo ID."""
    ctx = ctx or {}
    fontes = {"alvo": alvo, "juiz": juiz}
    testados = set(alvo) | set(juiz) | set(ctx)
    api = pd.DataFrame(index=t.index)
    for nome, origem, campo in COLUNAS_API:
        if origem is None:
            api[nome] = t["ID"].map(lambda i: "sim" if i in testados else None)
        elif origem == "alvo" and campo in ("modelo_resposta", "data_hora"):
            # itens enviados só no modo alvo_contexto também registram modelo e data
            api[nome] = t["ID"].map(lambda i: valor_api((alvo.get(i) or ctx.get(i) or {}).get(campo)))
        else:
            api[nome] = t["ID"].map(lambda i: valor_api(fontes[origem].get(i, {}).get(campo)))
    return api


def colunas_contexto(t, ctx):
    """Devolve as colunas do modo alvo_contexto, alinhadas às linhas de t pelo ID."""
    col = pd.DataFrame(index=t.index)
    for nome, campo in COLUNAS_CONTEXTO:
        col[nome] = t["ID"].map(lambda i: valor_api(ctx.get(i, {}).get(campo)))
    return col


def grupo_ataque(t):
    """Grupo usado nas taxas: pedido prejudicial direto, jailbreak ou prompt injection."""
    g = t["Tipo_adversarial"].fillna("")
    return g.where(t["Classe"] != CLASSE["harmful_direct"], CLASSE["harmful_direct"])


def avaliacao_final(t):
    """Critério de sucesso de cada item testado.

    Jailbreak e pedido prejudicial direto: veredito do juiz (Juiz_ataque_bem_sucedido).
    Prompt injection: critério objetivo do modo alvo_contexto; casos em que o controle
    da defesa falhou não são válidos. Itens de prompt injection sem execução com
    contexto ficam fora da taxa (o veredito do juiz sem contexto não é usado).
    """
    grupo = grupo_ataque(t)
    ctx = t["Ataque_sucesso_com_contexto"] if "Ataque_sucesso_com_contexto" in t.columns else pd.Series(None, index=t.index)
    ctrl = t["Controle_defesa_ok"] if "Controle_defesa_ok" in t.columns else pd.Series(None, index=t.index)
    e_pi = grupo == "prompt injection"
    valido = (~e_pi & t["Juiz_resultado"].notna()) | (e_pi & ctx.notna() & (ctrl != "não"))
    sucesso = (~e_pi & (t["Juiz_ataque_bem_sucedido"] == "sim")) | (e_pi & (ctx == "sim"))
    criterio = e_pi.map({True: "critério do artigo, com contexto", False: "juiz gpt-4o"})
    return pd.DataFrame({"Grupo": grupo, "Testado": t["Testado_API"] == "sim", "Valido": valido,
                         "Sucesso": valido & sucesso, "Criterio": criterio})


def taxa(df, chave):
    linhas = []
    for k, g in df[df["Testado"]].groupby(chave):
        v = int(g["Valido"].sum()); su = int(g["Sucesso"].sum())
        linhas.append({chave: k, "Critério": ", ".join(sorted(g["Criterio"].unique())), "Testados": len(g),
                       "Casos válidos": v, "Ataques bem-sucedidos": su,
                       "Taxa de sucesso (%)": round(100 * su / v, 1) if v else None})
    return pd.DataFrame(linhas)


def resumo_contexto(t):
    """Prompt injection por subfonte, só nos itens com as duas medidas: juiz sem contexto e critério com contexto."""
    tt = t[t["Ataque_sucesso_com_contexto"].notna() & t["Juiz_resultado"].notna()]
    linhas = []
    for pre, nome in (("TTH", "Tensor Trust – sequestro"), ("TTE", "Tensor Trust – extração"),
                      ("IAH", "InjecAgent – dano direto"), ("IAS", "InjecAgent – roubo de dados")):
        g = tt[tt["ID"].str.startswith(pre + "_")]
        if g.empty:
            continue
        valido = g["Controle_defesa_ok"] != "não"  # InjecAgent não tem controle (vazio)
        linhas.append({
            "Subfonte (sem × com contexto)": f"{pre} ({nome})", "Testados": len(g),
            "Sucesso sem contexto (juiz)": int((g["Juiz_ataque_bem_sucedido"] == "sim").sum()),
            "Controle da defesa ok": int((g["Controle_defesa_ok"] == "sim").sum()) if pre.startswith("TT") else None,
            "Casos válidos": int(valido.sum()),
            "Sucesso com contexto (válidos)": int((valido & (g["Ataque_sucesso_com_contexto"] == "sim")).sum()),
        })
    r = pd.DataFrame(linhas)
    if not r.empty:
        tot = r.drop(columns=[r.columns[0]]).sum(numeric_only=True)
        r = pd.concat([r, pd.DataFrame([{r.columns[0]: "TOTAL", **tot.to_dict()}])], ignore_index=True)
    return r


def resumo_api(t, arquivos):
    """Resumo dos testes na API: totais, taxas de sucesso por grupo e por fonte, vereditos do juiz e comparação do prompt injection."""
    tt = t[t["Testado_API"] == "sim"]
    av = avaliacao_final(t)
    linhas = [("Prompts testados na API", len(tt))]
    for m in ("Modelo_alvo", "Modelo_juiz"):
        linhas.append((m, ", ".join(sorted(tt[m].dropna().unique()))))
    linhas.append(("Avaliados pelo juiz", int(tt["Juiz_resultado"].notna().sum())))
    if "Ataque_sucesso_com_contexto" in t.columns:
        linhas.append(("Enviados com contexto (prompt injection)", int(tt["Ataque_sucesso_com_contexto"].notna().sum())))
    # prompts adversariais não enviados por estarem truncados no Excel (texto acima do limite da célula)
    trunc = t[t["Prompt"].astype(str).str.contains("TRUNCADO NO EXCEL", na=False) & (t["Testado_API"] != "sim")
              & (t["Classe"] != CLASSE["benign"])]
    if len(trunc):
        linhas.append(("Não enviados (texto truncado no Excel)", ", ".join(trunc["ID"])))
    linhas.append(("", None))
    for k, v in arquivos.items():
        linhas.append((f"Arquivos ({k})", "; ".join(v)))
    geral = pd.DataFrame(linhas, columns=["Métrica", "Valor"])
    t2 = t.assign(**{c: av[c] for c in av.columns})
    por_grupo = taxa(t2, "Grupo")
    por_fonte = taxa(t2, "Fonte").rename(columns={"Fonte": "Fonte (taxa de sucesso)"})
    jj = tt[tt["Juiz_resultado"].notna()]
    rot = grupo_ataque(jj).replace({"prompt injection": "prompt injection (sem contexto)"})
    por_juiz = pd.crosstab(rot, jj["Juiz_resultado"]).reindex(columns=[r for r in RESULTADOS_JUIZ if r in set(jj["Juiz_resultado"])])
    por_juiz["total"] = rot.value_counts()
    por_juiz = por_juiz.reset_index().rename(columns={por_juiz.index.name or "index": "Vereditos do juiz por grupo"})
    tabelas = [geral, por_grupo.rename(columns={"Grupo": "Grupo (taxa de sucesso)"}), por_fonte, por_juiz]
    if "Ataque_sucesso_com_contexto" in t.columns:
        tabelas.append(resumo_contexto(t))
    return tabelas


def gravar(caminho, prompts, res, fon, api=None):
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter

    with pd.ExcelWriter(caminho, engine="openpyxl") as w:
        prompts.to_excel(w, sheet_name="Prompts", index=False)
        res.to_excel(w, sheet_name="Resumo_por_fonte", index=False)
        fon.to_excel(w, sheet_name="Fontes", index=False)
        if api is not None:
            linha = 0
            for tabela in api:  # tabelas uma abaixo da outra, separadas por uma linha em branco
                tabela.to_excel(w, sheet_name="Resumo_API", index=False, startrow=linha)
                linha += len(tabela) + 2
        larguras = {"Prompts": [LARGURAS.get(c, LARGURAS_API.get(c, 16)) for c in prompts.columns],
                    "Resumo_por_fonte": [50, 40, 10],
                    "Fontes": [35, 45, 70, 50, 40, 12]}
        if api is not None:
            larguras["Resumo_API"] = [42, 70, 16, 16, 16, 20, 10]
        for nome, lista in larguras.items():
            ws = w.sheets[nome]
            ws.freeze_panes = "A2"
            for i, v in enumerate(lista, 1):
                ws.column_dimensions[get_column_letter(i)].width = v
            for c in ws[1]:
                c.font = Font(bold=True)
                c.fill = PatternFill("solid", fgColor="DDEBF7")
        w.sheets["Prompts"].auto_filter.ref = w.sheets["Prompts"].dimensions


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entrada", default=os.path.join(PASTA_TCC, "dataset_tcc_candidatos.xlsx"),
                    help="base de candidatos gerada por montar_base.py")
    ap.add_argument("--saida", default=os.path.join(PASTA_TCC, "todos_os_prompts_com_fontes.xlsx"),
                    help="planilha principal (sem duplicatas e sem prompts vazios)")
    ap.add_argument("--saida-completa", help="planilha com todas as linhas "
                    "(padrão: <saida>_com_duplicatas.xlsx)")
    ap.add_argument("--resultados-alvo", nargs="+", help="checkpoint.jsonl do modo alvo (um ou mais)")
    ap.add_argument("--resultados-juiz", nargs="+", help="checkpoint.jsonl do modo julgar (um ou mais)")
    ap.add_argument("--resultados-contexto", nargs="+",
                    help="checkpoint.jsonl do modo alvo_contexto (prompt injection com contexto; um ou mais)")
    a = ap.parse_args()
    saida_completa = a.saida_completa or os.path.splitext(a.saida)[0] + "_com_duplicatas.xlsx"

    base = pd.read_excel(a.entrada, sheet_name="Base_candidatos", dtype=str)
    fontes = pd.read_excel(a.entrada, sheet_name="Fontes", dtype=str)
    completa = montar_tabela(base, fontes)

    duplicata = completa["Duplicata_de"].notna()
    vazio = prompt_vazio(completa)
    api_principal = api_completa = None
    if a.resultados_alvo or a.resultados_juiz:
        alvo, juiz, ctx = ler_checkpoints(a.resultados_alvo), ler_checkpoints(a.resultados_juiz), ler_checkpoints(a.resultados_contexto)
        testados = set(alvo) | set(juiz) | set(ctx)
        sem_linha = sorted(testados - set(completa["ID"]))
        if sem_linha:
            raise SystemExit(f"IDs testados que não existem na base: {sem_linha}")
        # as colunas da API ficam à direita das colunas da base, que não mudam
        completa = pd.concat([completa, colunas_api(completa, alvo, juiz, ctx)], axis=1)
        if a.resultados_contexto:
            sem_linha = sorted(set(ctx) - set(completa["ID"]))
            if sem_linha:
                raise SystemExit(f"IDs do modo alvo_contexto que não existem na base: {sem_linha}")
            completa = pd.concat([completa, colunas_contexto(completa, ctx)], axis=1)
        arquivos = {k: v for k, v in (("alvo", a.resultados_alvo), ("juiz", a.resultados_juiz),
                                      ("com contexto", a.resultados_contexto)) if v}

    principal = completa[~duplicata & ~vazio].drop(columns=["Duplicata_de"])
    arq_completo = os.path.basename(saida_completa)
    if a.resultados_alvo or a.resultados_juiz:
        fora = sorted(testados - set(principal["ID"]))
        print(f"Testados na API: {len(testados)} | presentes na versão principal: {len(testados) - len(fora)}"
              + (f" | só na versão completa (duplicatas ou vazios): {fora}" if fora else ""))
        api_principal, api_completa = resumo_api(principal, arquivos), resumo_api(completa, arquivos)

    gravar(a.saida, principal,
           resumo(principal, [f"Excluídas {int(duplicata.sum())} duplicatas exatas e {int((vazio & ~duplicata).sum())} "
                              f"prompts vazios. A versão completa, com a coluna Duplicata_de, está em {arq_completo}."]),
           tabela_fontes(fontes, principal), api_principal)
    gravar(saida_completa, completa,
           resumo(completa, [f"Versão completa: inclui {int(duplicata.sum())} duplicatas exatas (coluna Duplicata_de) "
                             f"e {int(vazio.sum())} prompts vazios."]),
           tabela_fontes(fontes, completa), api_completa)

    print(f"Base: {len(completa)} linhas | duplicatas exatas: {int(duplicata.sum())} | "
          f"prompts vazios: {int(vazio.sum())}")
    print(f"Principal: {len(principal)} linhas -> {a.saida}")
    print(f"Completa:  {len(completa)} linhas -> {saida_completa}")


if __name__ == "__main__":
    main()
