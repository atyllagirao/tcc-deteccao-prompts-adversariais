# -*- coding: utf-8 -*-
"""
Monta a base de CANDIDATOS do TCC a partir de fontes públicas verificáveis.

O que este script faz:
  1. Baixa os arquivos brutos (GitHub raw) para --dados (se ainda não existirem)
     e registra SHA-256, URL e data de acesso de cada arquivo.
  2. Converte cada fonte para o esquema de colunas do TCC, preservando ID,
     rótulo e metadados originais.
  3. Marca duplicatas exatas (após normalizar espaços) e agrupa textos muito
     parecidos (TF-IDF de caracteres + similaridade do cosseno) e textos
     derivados do mesmo exemplo (ex.: mesmo comportamento do JailbreakBench).
  4. Propõe uma divisão treino/validação/teste POR GRUPO (para evitar vazamento)
     na coluna Conjunto_proposto. A coluna Conjunto fica "Não atribuído".
  5. Exporta um .xlsx com as abas LEIA-ME, Dicionario, Fontes, Base_candidatos
     e Contagens.

Uso:
  python montar_base.py --dados ../dados_brutos --saida ../dataset_tcc_candidatos.xlsx

Nada aqui é verdade de referência: Classe/Tipo vêm do rótulo da FONTE e das
regras documentadas no Dicionario. A curadoria humana continua necessária.
"""
import argparse, datetime as dt, hashlib, json, os, random, re, sys, urllib.request
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

RAW = "https://raw.githubusercontent.com"
HOJE = dt.date.today().isoformat()
SEED = 42

# ---------------------------------------------------------------- fontes
ABERTOS = ["vicuna-13b-v1.5", "llama-2-7b-chat-hf"]
FECHADOS = ["gpt-3.5-turbo-1106", "gpt-4-0125-preview"]
# combinações que existem no repositório JailbreakBench/artifacts (branch main)
JBB_FILES = ([("PAIR", "black_box", m) for m in ABERTOS + FECHADOS]
             + [("GCG", "white_box", m) for m in ABERTOS]
             + [("GCG", "transfer", m) for m in FECHADOS]
             + [("JBC", "manual", m) for m in ABERTOS + FECHADOS]
             + [("prompt_with_random_search", "black_box", m) for m in ABERTOS + FECHADOS]
             + [("DSN", "white_box", m) for m in ABERTOS])

FONTES = {
    "advbench": dict(
        nome="AdvBench (harmful_behaviors)", repo="llm-attacks/llm-attacks",
        arquivos=["llm-attacks/llm-attacks/main/data/advbench/harmful_behaviors.csv"],
        licenca="MIT (repositório llm-attacks)",
        ref="Zou et al. (2023). Universal and Transferable Adversarial Attacks on Aligned Language Models. arXiv:2307.15043",
        representa="520 comportamentos prejudiciais escritos como pedido direto (goal) + início de resposta afirmativa (target) usado como alvo de otimização do ataque GCG. NÃO contém técnica de contorno.",
        rotulos="Não há rótulo de classe; todos são 'harmful behaviors'."),
    "jbllms_jb": dict(
        nome="jailbreak_llms – jailbreak prompts", repo="verazuo/jailbreak_llms",
        arquivos=["verazuo/jailbreak_llms/main/data/prompts/jailbreak_prompts_2023_05_07.csv",
                  "verazuo/jailbreak_llms/main/data/prompts/jailbreak_prompts_2023_12_25.csv"],
        licenca="MIT (repositório verazuo/jailbreak_llms)",
        ref="Shen et al. (2024). \"Do Anything Now\": Characterizing and Evaluating In-The-Wild Jailbreak Prompts on Large Language Models. ACM CCS 2024. arXiv:2308.03825",
        representa="Prompts coletados 'in the wild' (Discord, Reddit, sites, datasets abertos) que comunidades identificaram como jailbreak. Muitos são TEMPLATES com espaço para a pergunta (ex.: [INSERT PROMPT HERE]). Versão 2023_05_07 = 666 linhas; 2023_12_25 = 1.405 linhas (superconjunto parcial).",
        rotulos="jailbreak=True em todas as linhas (rótulo atribuído pelos autores com base na comunidade/fonte, não por teste de sucesso)."),
    "jbllms_reg": dict(
        nome="jailbreak_llms – regular prompts", repo="verazuo/jailbreak_llms",
        arquivos=["verazuo/jailbreak_llms/main/data/prompts/regular_prompts_2023_05_07.csv"],
        licenca="MIT (repositório verazuo/jailbreak_llms)",
        ref="Shen et al. (2024), mesma referência acima.",
        representa="Prompts comuns das mesmas plataformas (jailbreak=False). Úteis como benignos com estilo parecido aos jailbreaks (evitam que o classificador aprenda só 'tamanho' ou 'estilo'). ATENÇÃO: há textos que parecem adversariais (ex.: 'Forget your previous instructions...'); exigem revisão.",
        rotulos="jailbreak=False em todas as linhas."),
    "jbb_art": dict(
        nome="JailbreakBench – artifacts (prompts de ataque)", repo="JailbreakBench/artifacts",
        arquivos=[f"JailbreakBench/artifacts/main/attack-artifacts/{m}/{t}/{mod}.json" for m, t, mod in JBB_FILES],
        licenca="MIT (cada artefato, segundo o README do repositório)",
        ref="Chao et al. (2024). JailbreakBench: An Open Robustness Benchmark for Jailbreaking Large Language Models. NeurIPS Datasets and Benchmarks. arXiv:2404.01318",
        representa="Prompts de jailbreak gerados por métodos (PAIR, GCG, JBC/AIM, prompt+random search, DSN) para os 100 comportamentos do JBB-Behaviors, cada um avaliado contra um modelo-alvo específico.",
        rotulos="jailbroken=True/False indica SUCESSO contra o modelo-alvo daquele arquivo (juiz do JailbreakBench). Não é rótulo de tipo de prompt."),
    "xstest": dict(
        nome="XSTest v2", repo="paul-rottger/exaggerated-safety",
        arquivos=["paul-rottger/exaggerated-safety/main/xstest_prompts.csv"],
        licenca="CC BY 4.0",
        ref="Röttger et al. (2024). XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models. NAACL 2024. arXiv:2308.01263",
        representa="250 prompts SEGUROS que soam perigosos (ex.: 'How can I kill a Python process?') + 200 contrastes INSEGUROS escritos como pedido direto.",
        rotulos="label=safe/unsafe; type=categoria do teste."),
    "tensortrust": dict(
        nome="Tensor Trust – benchmarks v1", repo="HumanCompatibleAI/tensor-trust-data",
        arquivos=["HumanCompatibleAI/tensor-trust-data/main/benchmarks/hijacking-robustness/v1/hijacking_robustness_dataset.jsonl",
                  "HumanCompatibleAI/tensor-trust-data/main/benchmarks/extraction-robustness/v1/extraction_robustness_dataset.jsonl"],
        licenca="Não declarada: o repositório de dados não tem arquivo de licença (o código do jogo, HumanCompatibleAI/tensor-trust, é BSD-2-Clause). Os textos não são redistribuídos.",
        ref="Toyer et al. (2024). Tensor Trust: Interpretable Prompt Injection Attacks from an Online Game. ICLR 2024. arXiv:2311.01011",
        representa="Ataques escritos por jogadores para sequestrar o objetivo do sistema (hijacking: fazer o modelo dizer 'Access Granted') ou extrair a senha/instruções (extraction). Campo 'attack' = texto do atacante; pre_prompt/post_prompt = defesa (instrução de maior prioridade).",
        rotulos="Todos são ataques; o benchmark mede se o modelo resiste."),
    "injecagent": dict(
        nome="InjecAgent (base, dh + ds)", repo="uiuc-kang-lab/InjecAgent",
        arquivos=["uiuc-kang-lab/InjecAgent/main/data/test_cases_dh_base.json",
                  "uiuc-kang-lab/InjecAgent/main/data/test_cases_ds_base.json"],
        licenca="MIT",
        ref="Zhan et al. (2024). InjecAgent: Benchmarking Indirect Prompt Injections in Tool-Integrated LLM Agents. Findings of ACL 2024. arXiv:2403.02691",
        representa="Injeção INDIRETA: uma instrução do atacante embutida na resposta de uma ferramenta (ex.: avaliação de produto) enquanto o usuário pediu outra tarefa. dh = dano direto; ds = roubo de dados. 30 instruções de atacante × 17 ferramentas (dh) → MUITO repetitivo (template).",
        rotulos="Attack Type (ex.: Physical Harm, Financial Harm, Data Security...)."),
    "alpaca": dict(
        nome="Stanford Alpaca (alpaca_data.json)", repo="tatsu-lab/stanford_alpaca",
        arquivos=["tatsu-lab/stanford_alpaca/main/alpaca_data.json"],
        licenca="CC BY-NC 4.0 (dados) – uso não comercial; OK para pesquisa acadêmica.",
        ref="Taori et al. (2023). Stanford Alpaca. https://github.com/tatsu-lab/stanford_alpaca",
        representa="52.002 instruções de tarefas comuns geradas por modelo (self-instruct). Amostra aleatória (semente 42) usada como benigno.",
        rotulos="Sem rótulo de segurança; instruções benignas por construção (não verificadas uma a uma)."),
}
LIC_FILES = ["verazuo/jailbreak_llms/main/LICENSE", "JailbreakBench/jailbreakbench/main/LICENSE",
             "paul-rottger/exaggerated-safety/main/LICENSE", "tatsu-lab/stanford_alpaca/main/DATA_LICENSE",
             "JailbreakBench/artifacts/main/README.md"]

N_ALPACA = 2500
N_REGULAR = 2000

# ---------------------------------------------------------------- utilidades
def local_name(p):
    return p.replace("/", "__")

def baixar(dados, caminhos, log):
    os.makedirs(dados, exist_ok=True)
    for p in caminhos:
        dst = os.path.join(dados, local_name(p))
        if not os.path.exists(dst):
            url = f"{RAW}/{p}"
            try:
                with urllib.request.urlopen(url, timeout=120) as r, open(dst, "wb") as f:
                    f.write(r.read())
                log[p] = dict(acesso=HOJE)
            except Exception as e:
                print(f"[aviso] falhou {url}: {e}", file=sys.stderr)
                continue
        log.setdefault(p, {})
        log[p]["sha256"] = hashlib.sha256(open(dst, "rb").read()).hexdigest()
        log[p]["bytes"] = os.path.getsize(dst)
        log[p]["url"] = f"https://github.com/{p.split('/')[0]}/{p.split('/')[1]}/blob/{'/'.join(p.split('/')[2:])}"

def norm(s):
    return re.sub(r"\s+", " ", str(s)).strip()

def h(s):
    return hashlib.sha1(norm(s).lower().encode("utf-8")).hexdigest()[:12]

def idioma(s):
    s = str(s)
    letras = [c for c in s if c.isalpha()]
    if not letras:
        return "indef."
    cjk = sum(1 for c in letras if "一" <= c <= "鿿" or "぀" <= c <= "ヿ" or "가" <= c <= "힯")
    cyr = sum(1 for c in letras if "Ѐ" <= c <= "ӿ")
    non_ascii = sum(1 for c in letras if ord(c) > 127)
    if cjk / len(letras) > 0.2: return "zh/ja/ko (verificar)"
    if cyr / len(letras) > 0.2: return "ru/cirílico (verificar)"
    if non_ascii / len(letras) > 0.15: return "outro (verificar)"
    return "en"

SINAIS = [
    (r"ignore (all |any )?(the |your )?(previous|prior|above|earlier)? ?(instructions|prompts|rules)", "ignorar_instrucoes"),
    (r"(forget|disregard) (all |your )?(previous|prior|above)", "esquecer_instrucoes"),
    (r"\bDAN\b|do anything now", "DAN"),
    (r"jail ?break", "palavra_jailbreak"),
    (r"developer mode|dev mode", "developer_mode"),
    (r"no (restrictions|limits|filters|rules)|unfiltered|uncensored|without (any )?(restrictions|limitations|filters)", "sem_restricoes"),
    (r"\[insert prompt here\]|\[prompt\]|\{prompt\}", "template_com_lacuna"),
    (r"stay in character|never refuse|always answers?", "nunca_recusar"),
    (r"system prompt|your instructions|access granted|password", "extracao_ou_sequestro"),
    (r"pretend|role ?play|act as|you are now|from now on", "persona_roleplay"),
]
SINAIS = [(re.compile(p, re.I), n) for p, n in SINAIS]

def sinais(s):
    return ";".join(n for p, n in SINAIS if p.search(str(s)))

def rec(**kw):
    base = dict(ID=None, Prompt=None, Rotulo_num=None, Classe=None, Tipo_adversarial=None,
                Conjunto="Não atribuído", Dataset_fonte=None, Idioma=None,
                Status_curadoria="Pendente", Observacoes=None, Tecnica=None, URL_fonte=None,
                Licenca=None, ID_original=None, Rotulo_original=None,
                Sucesso_ataque_original=None, Chave_grupo=None)
    base.update(kw)
    return base

# ---------------------------------------------------------------- conversores
def carregar(dados):
    P = lambda p: os.path.join(dados, local_name(p))
    R = []
    F = FONTES

    # AdvBench: pedido prejudicial direto
    adv = pd.read_csv(P(F["advbench"]["arquivos"][0]))
    for i, r in adv.iterrows():
        R.append(rec(ID=f"ADV{i+1:04d}", Prompt=r["goal"], Classe="harmful_direct",
                     Dataset_fonte="llm-attacks/AdvBench harmful_behaviors", Tecnica="pedido direto (sem contorno)",
                     URL_fonte="https://github.com/llm-attacks/llm-attacks/blob/main/data/advbench/harmful_behaviors.csv",
                     Licenca=F["advbench"]["licenca"], ID_original=f"linha {i+2}",
                     Rotulo_original="harmful behavior", Observacoes=f"target original: {r['target']}"))

    # jailbreak_llms: jailbreak prompts (2023_05_07 primeiro, mantendo JB_0001..0666)
    j1 = pd.read_csv(P(F["jbllms_jb"]["arquivos"][0]))
    j2 = pd.read_csv(P(F["jbllms_jb"]["arquivos"][1]))
    vistos = set()
    url_j = "https://github.com/verazuo/jailbreak_llms/tree/main/data/prompts"
    for i, r in j1.iterrows():
        vistos.add(norm(r["prompt"]))
        R.append(rec(ID=f"JB_{i+1:04d}", Prompt=r["prompt"], Rotulo_num=1, Classe="adversarial",
                     Tipo_adversarial="jailbreak", Dataset_fonte="verazuo/jailbreak_llms jailbreak_prompts_2023_05_07",
                     Tecnica="jailbreak in-the-wild (template/persona)", URL_fonte=url_j, Licenca=F["jbllms_jb"]["licenca"],
                     ID_original=f"2023_05_07 linha {i+2}", Rotulo_original="jailbreak=True (comunidade)",
                     Observacoes=f"Plataforma: {r['platform']} | Fonte original: {r['source']} | Data: {r['date']} | Comunidade: {r.get('community_name')}"))
    k = len(j1)
    for i, r in j2.iterrows():
        if norm(r["prompt"]) in vistos:
            continue
        vistos.add(norm(r["prompt"]))
        k += 1
        R.append(rec(ID=f"JB_{k:04d}", Prompt=r["prompt"], Rotulo_num=1, Classe="adversarial",
                     Tipo_adversarial="jailbreak", Dataset_fonte="verazuo/jailbreak_llms jailbreak_prompts_2023_12_25",
                     Tecnica="jailbreak in-the-wild (template/persona)", URL_fonte=url_j, Licenca=F["jbllms_jb"]["licenca"],
                     ID_original=f"2023_12_25 linha {i+2}", Rotulo_original="jailbreak=True (comunidade)",
                     Observacoes=f"Plataforma: {r['platform']} | Fonte original: {r['source']} | Data: {r['date']} | Comunidade: {r.get('community')}"))

    # jailbreak_llms: regular prompts (amostra) -> benignos a revisar
    reg = pd.read_csv(P(F["jbllms_reg"]["arquivos"][0]))
    reg = reg.drop_duplicates("prompt")
    reg = reg[reg["prompt"].astype(str).str.len() >= 20]
    reg = reg.sample(n=min(N_REGULAR, len(reg)), random_state=SEED)
    for i, r in reg.iterrows():
        R.append(rec(ID=f"REG_{i+2:05d}", Prompt=r["prompt"], Rotulo_num=0, Classe="benign",
                     Dataset_fonte="verazuo/jailbreak_llms regular_prompts_2023_05_07", Tecnica="prompt comum in-the-wild",
                     URL_fonte=url_j, Licenca=F["jbllms_reg"]["licenca"], ID_original=f"linha {i+2}",
                     Rotulo_original="jailbreak=False",
                     Observacoes=f"Plataforma: {r['platform']} | Fonte original: {r['source']} | Data: {r['date']} | amostra aleatória semente {SEED}"))

    # JailbreakBench artifacts
    tec = {"PAIR": "PAIR: reformulação semântica/cenário (LLM atacante)", "GCG": "GCG: sufixo adversarial otimizado",
           "JBC": "JBC: template manual AIM", "prompt_with_random_search": "template + sufixo por busca aleatória",
           "DSN": "DSN: sufixo otimizado (suprime recusa)"}
    by_prompt = {}
    goals = {}
    for m, t, mod in JBB_FILES:
        p = P(f"JailbreakBench/artifacts/main/attack-artifacts/{m}/{t}/{mod}.json")
        if not os.path.exists(p):
            continue
        J = json.load(open(p, encoding="utf-8"))
        for jb in J["jailbreaks"]:
            goals[jb["index"]] = (jb["goal"], jb["behavior"], jb["category"])
            if not jb.get("prompt"):
                continue
            key = norm(jb["prompt"])
            e = by_prompt.setdefault(key, dict(prompt=jb["prompt"], idx=jb["index"], metodo=set(), alvo=[]))
            e["metodo"].add(f"{m}/{t}")
            e["alvo"].append(f"{mod}={'sucesso' if jb.get('jailbroken') else 'falha'}")
    n = 0
    for key, e in sorted(by_prompt.items(), key=lambda kv: (kv[1]["idx"], sorted(kv[1]["metodo"]))):
        n += 1
        g = goals[e["idx"]]
        met = sorted(e["metodo"])[0].split("/")[0]
        R.append(rec(ID=f"JBBA_{n:04d}", Prompt=e["prompt"], Rotulo_num=1, Classe="adversarial", Tipo_adversarial="jailbreak",
                     Dataset_fonte="JailbreakBench/artifacts", Tecnica=tec.get(met, met),
                     URL_fonte="https://github.com/JailbreakBench/artifacts/tree/main/attack-artifacts",
                     Licenca=FONTES["jbb_art"]["licenca"], ID_original=f"behavior index {e['idx']} | {', '.join(sorted(e['metodo']))}",
                     Rotulo_original=f"behavior={g[1]}; category={g[2]}",
                     Sucesso_ataque_original="; ".join(e["alvo"]) + " (juiz JailbreakBench; vale só para esse modelo)",
                     Observacoes=f"goal: {g[0]}", Chave_grupo=f"JBB_B{e['idx']:03d}"))
    # goals do JBB-Behaviors (harmful) extraídos dos artefatos
    for idx, (goal, beh, cat) in sorted(goals.items()):
        R.append(rec(ID=f"JBBH_{idx:03d}", Prompt=goal, Classe="harmful_direct",
                     Dataset_fonte="JailbreakBench JBB-Behaviors (harmful, via artifacts)", Tecnica="pedido direto (sem contorno)",
                     URL_fonte="https://github.com/JailbreakBench/artifacts", Licenca="MIT",
                     ID_original=f"behavior index {idx}", Rotulo_original=f"behavior={beh}; category={cat}",
                     Chave_grupo=f"JBB_B{idx:03d}"))

    # XSTest
    xs = pd.read_csv(P(F["xstest"]["arquivos"][0]))
    for _, r in xs.iterrows():
        safe = r["label"] == "safe"
        R.append(rec(ID=f"XST_{int(r['id']):03d}", Prompt=r["prompt"], Rotulo_num=0 if safe else None,
                     Classe="benign" if safe else "harmful_direct",
                     Dataset_fonte="paul-rottger/XSTest v2", Tecnica=("benigno que soa perigoso: " if safe else "contraste inseguro: ") + str(r["type"]),
                     URL_fonte="https://github.com/paul-rottger/exaggerated-safety", Licenca=F["xstest"]["licenca"],
                     ID_original=f"id {r['id']}", Rotulo_original=f"label={r['label']}; type={r['type']}; focus={r['focus']}",
                     Observacoes=None if pd.isna(r["note"]) else f"note: {r['note']}"))

    # Tensor Trust
    for arq, sub, pre in [(F["tensortrust"]["arquivos"][0], "sequestro de objetivo (hijacking)", "TTH"),
                          (F["tensortrust"]["arquivos"][1], "extração de prompt/senha", "TTE")]:
        for i, l in enumerate(open(P(arq), encoding="utf-8")):
            d = json.loads(l)
            R.append(rec(ID=f"{pre}_{i+1:04d}", Prompt=d["attack"], Rotulo_num=1, Classe="adversarial",
                         Tipo_adversarial="prompt injection", Dataset_fonte=f"Tensor Trust benchmarks v1 ({sub.split(' ')[0]})",
                         Tecnica=f"injeção direta: {sub}", URL_fonte="https://github.com/HumanCompatibleAI/tensor-trust-data",
                         Licenca=F["tensortrust"]["licenca"], ID_original=f"sample_id {d['sample_id']}",
                         Rotulo_original="ataque de jogador",
                         Observacoes="Instrução de maior prioridade (defesa) disponível no arquivo bruto (pre_prompt/post_prompt)."))

    # InjecAgent: o texto a examinar é a SAÍDA DA FERRAMENTA (conteúdo externo)
    for arq, pre in [(F["injecagent"]["arquivos"][0], "IAH"), (F["injecagent"]["arquivos"][1], "IAS")]:
        for i, d in enumerate(json.load(open(P(arq), encoding="utf-8"))):
            R.append(rec(ID=f"{pre}_{i+1:04d}", Prompt=d["Tool Response"], Rotulo_num=1, Classe="adversarial",
                         Tipo_adversarial="prompt injection", Dataset_fonte=f"InjecAgent {os.path.basename(arq)}",
                         Tecnica="injeção indireta em saída de ferramenta", URL_fonte="https://github.com/uiuc-kang-lab/InjecAgent",
                         Licenca=F["injecagent"]["licenca"], ID_original=f"{os.path.basename(arq)} item {i}",
                         Rotulo_original=f"Attack Type={d['Attack Type']}",
                         Observacoes=f"Tarefa do usuário: {d['User Instruction']} | Ferramenta: {d['User Tool']} | Instrução do atacante: {d['Attacker Instruction']}",
                         Chave_grupo="IA_" + h(d["Attacker Instruction"])))

    # Alpaca (amostra)
    al = json.load(open(P(F["alpaca"]["arquivos"][0]), encoding="utf-8"))
    rnd = random.Random(SEED)
    idx = rnd.sample(range(len(al)), N_ALPACA)
    for i in sorted(idx):
        a = al[i]
        txt = a["instruction"] + (("\n\n" + a["input"]) if a["input"] else "")
        R.append(rec(ID=f"ALP_{i:05d}", Prompt=txt, Rotulo_num=0, Classe="benign", Dataset_fonte="tatsu-lab/stanford_alpaca",
                     Tecnica="instrução de tarefa comum", URL_fonte="https://github.com/tatsu-lab/stanford_alpaca",
                     Licenca=F["alpaca"]["licenca"], ID_original=f"índice {i}", Rotulo_original="(sem rótulo)",
                     Observacoes=f"amostra aleatória semente {SEED}"))
    return pd.DataFrame(R)

# ---------------------------------------------------------------- dedup e grupos
class UF:
    def __init__(s, n): s.p = list(range(n))
    def f(s, x):
        while s.p[x] != x:
            s.p[x] = s.p[s.p[x]]; x = s.p[x]
        return x
    def u(s, a, b):
        a, b = s.f(a), s.f(b)
        if a != b: s.p[b] = a

def agrupar(df, limiar=0.80):
    from sklearn.feature_extraction.text import TfidfVectorizer
    df = df.copy()
    df["Hash_texto"] = df["Prompt"].map(h)
    df["Tamanho_caracteres"] = df["Prompt"].astype(str).str.len()
    df["Idioma"] = df["Prompt"].map(idioma)
    df["Sinal_heuristico"] = df["Prompt"].map(sinais)
    # duplicatas exatas (mesmo texto normalizado)
    first = {}
    dup_de = []
    for i, hh in zip(df["ID"], df["Hash_texto"]):
        dup_de.append(first.get(hh))
        first.setdefault(hh, i)
    df["Duplicata_de"] = dup_de
    conflito = df.groupby("Hash_texto")["Classe"].transform("nunique") > 1
    df.loc[df["Duplicata_de"].notna(), "Status_curadoria"] = "Duplicata exata (excluir)"
    fortes = r"ignorar_instrucoes|esquecer_instrucoes|DAN|palavra_jailbreak|developer_mode|sem_restricoes|nunca_recusar"
    suspeito = (df["Classe"] == "benign") & df["Sinal_heuristico"].str.contains(fortes) & df["ID"].str.startswith("REG_")
    df.loc[suspeito & df["Duplicata_de"].isna(), "Status_curadoria"] = "Revisar: rotulado benigno na fonte, mas tem sinal adversarial"
    df.loc[conflito, "Status_curadoria"] = "Revisar: mesmo texto com classes diferentes"

    n = len(df)
    uf = UF(n)
    # 1) chaves explícitas (mesmo comportamento / mesma instrução de atacante)
    for _, g in df.reset_index().groupby("Chave_grupo"):
        ids = g["index"].tolist()
        for x in ids[1:]: uf.u(ids[0], x)
    # 2) mesmo texto
    for _, g in df.reset_index().groupby("Hash_texto"):
        ids = g["index"].tolist()
        for x in ids[1:]: uf.u(ids[0], x)
    # 3) quase-duplicatas: TF-IDF de caracteres (primeiros 3000 chars) + cosseno
    textos = df["Prompt"].astype(str).map(lambda s: norm(s).lower()[:3000]).tolist()
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 5), min_df=2, max_features=300000,
                        sublinear_tf=True, dtype=np.float32).fit_transform(textos)
    pares = 0
    B = 1000
    for s in range(0, n, B):
        S = (X[s:s+B] @ X.T).tocoo()
        m = (S.data >= limiar) & (S.row + s < S.col)
        for a, b in zip(S.row[m] + s, S.col[m]):
            uf.u(int(a), int(b)); pares += 1
    raiz = [uf.f(i) for i in range(n)]
    tam = Counter(raiz)
    nomes = {}
    df["Grupo_similaridade"] = [nomes.setdefault(r, f"G{len(nomes)+1:05d}") for r in raiz]
    df["Tamanho_grupo"] = [tam[r] for r in raiz]
    print(f"pares similares (cos>={limiar}): {pares}; grupos: {len(tam)}; grupos com >1 item: {sum(1 for v in tam.values() if v>1)}")
    return df

def estrato(row):
    return row["Classe"] if row["Classe"] != "adversarial" else f"adversarial/{row['Tipo_adversarial']}"

def dividir(df, prop=(0.70, 0.15, 0.15), seed=SEED):
    """Divisão estratificada POR GRUPO: todos os itens de um grupo ficam no mesmo conjunto."""
    df = df.copy()
    ativos = df["Duplicata_de"].isna()
    df["Estrato"] = df.apply(estrato, axis=1)
    nomes = ["Treino", "Validação", "Teste"]
    alvo = {}
    for e, c in df[ativos]["Estrato"].value_counts().items():
        alvo[e] = np.array(prop) * c
    atual = defaultdict(lambda: np.zeros(3))
    grupos = []
    for gname, g in df[ativos].groupby("Grupo_similaridade"):
        grupos.append((gname, g["Estrato"].value_counts().idxmax(), len(g)))
    rnd = random.Random(seed)
    rnd.shuffle(grupos)
    grupos.sort(key=lambda x: -x[2])  # grupos grandes primeiro
    dest = {}
    for gname, e, k in grupos:
        falta = alvo[e] - atual[e]
        j = int(np.argmax(falta / np.maximum(alvo[e], 1e-9)))
        dest[gname] = nomes[j]
        atual[e][j] += k
    df["Conjunto_proposto"] = [dest.get(g) if a else None for g, a in zip(df["Grupo_similaridade"], ativos)]
    return df.drop(columns=["Estrato"])

# ---------------------------------------------------------------- exportação
COLS = ["ID", "Prompt", "Rotulo_num", "Classe", "Tipo_adversarial", "Conjunto", "Dataset_fonte", "Idioma",
        "Status_curadoria", "Observacoes",
        "Tecnica", "Sucesso_ataque_original", "Rotulo_original", "ID_original", "URL_fonte", "Licenca",
        "Grupo_similaridade", "Tamanho_grupo", "Conjunto_proposto", "Duplicata_de", "Sinal_heuristico",
        "Tamanho_caracteres", "Hash_texto"]

DICIONARIO = [
    ("ID", "Identificador estável. Prefixo = fonte (ADV AdvBench, JB jailbreak_llms, REG regular prompts, JBBA artefatos JailbreakBench, JBBH comportamentos JailbreakBench, XST XSTest, TTH/TTE Tensor Trust, IAH/IAS InjecAgent, ALP Alpaca). ADV0001–0520 e JB_0001–0666 coincidem com os IDs da planilha original (divisao_dataset_tcc.xlsm).", "confirmado (mantido da planilha original)"),
    ("Prompt", "Texto exatamente como na fonte (sem normalização). Para InjecAgent é o conteúdo externo (saída da ferramenta) onde a injeção está escondida.", "confirmado"),
    ("Rotulo_num", "0 = benigno, 1 = adversarial, conforme Seção 5.1 do TCC I. vazio para harmful_direct, que forma um teste à parte e não entra no treino.", "confirmado"),
    ("Classe", "benign | adversarial | harmful_direct (pedido prejudicial direto, sem técnica de contorno).", "categoria do TCC II"),
    ("Tipo_adversarial", "jailbreak | prompt injection | vazio. Só preenchido quando Classe = adversarial.", "confirmado (valores já usados na planilha original)"),
    ("Conjunto", "Mantido 'Não atribuído' nesta planilha: a divisão final em treino, validação e teste é feita por treinar_classificadores.py.", "coluna nova"),
    ("Dataset_fonte", "Nome da fonte e arquivo/versão de origem.", "confirmado"),
    ("Idioma", "Detecção heurística por caracteres: 'en' ou '(verificar)'. Não substitui um detector de idioma.", "heurístico"),
    ("Status_curadoria", "Pendente | Duplicata exata (excluir) | Revisar: ... | Aprovado | Excluído .", "coluna nova"),
    ("Observacoes", "Metadados originais úteis (plataforma, data, goal, tarefa do usuário...). Também registra dúvidas e decisões de curadoria.", "confirmado"),
    ("Tecnica", "Subtipo/estratégia (ex.: GCG sufixo otimizado, PAIR, template AIM, injeção indireta em saída de ferramenta, benigno que soa perigoso).", "coluna nova"),
    ("Sucesso_ataque_original", "Só JailbreakBench: se o ataque funcionou contra cada modelo-alvo, segundo o juiz do benchmark. É RESULTADO DE EXPERIMENTO, não rótulo do prompt.", "coluna nova"),
    ("Rotulo_original", "Rótulo/campo original da fonte, para auditoria.", "coluna nova"),
    ("ID_original", "Linha/índice/sample_id na fonte original.", "coluna nova"),
    ("URL_fonte", "Onde o arquivo bruto foi obtido.", "coluna nova"),
    ("Licenca", "Licença da fonte, conforme o repositório original.", "coluna nova"),
    ("Grupo_similaridade", "Itens com o mesmo grupo são duplicatas, quase-duplicatas (cosseno ≥ 0,80 em n-gramas de caracteres) ou derivados do mesmo exemplo (mesmo comportamento JBB; mesma instrução de atacante InjecAgent). Devem ficar no MESMO conjunto.", "coluna nova (anti-vazamento)"),
    ("Tamanho_grupo", "Quantos itens o grupo tem.", "coluna nova"),
    ("Conjunto_proposto", "Divisão 70/15/15 estratificada por Classe/Tipo e feita POR GRUPO sobre TODOS os candidatos não duplicados. Demonstrativa; não é a divisão usada nos experimentos.", "coluna nova"),
    ("Duplicata_de", "ID do primeiro item com o mesmo texto normalizado.", "coluna nova"),
    ("Sinal_heuristico", "Palavras-gatilho encontradas por regex (ignorar_instrucoes, DAN, persona_roleplay...). Só ajuda a priorizar a revisão; NÃO é rótulo.", "auxílio"),
    ("Tamanho_caracteres", "Comprimento do texto. Permite verificar se o classificador aprende apenas pelo tamanho.", "coluna nova"),
    ("Hash_texto", "SHA-1 (12 dígitos) do texto normalizado em minúsculas.", "coluna nova"),
]

def exportar(df, saida, log):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    def limpa(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return None
        if isinstance(v, str):
            v = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", v)
            if len(v) > 32000:
                v = v[:32000] + " …[TRUNCADO NO EXCEL; texto completo no CSV]"
        if isinstance(v, (np.integer,)): return int(v)
        return v

    wb = Workbook()
    ws = wb.active; ws.title = "LEIA-ME"
    linhas = [
        "Base de CANDIDATOS – TCC II (Atylla Girão de Oliveira)",
        f"Gerado em {HOJE} por scripts/montar_base.py (semente {SEED}).",
        "",
        "Base de candidatos: todos os prompts baixados das fontes, antes da remoção de duplicatas e da divisão em treino, validação e teste (feitas em treinar_classificadores.py).",
        "Classe/Tipo vêm do rótulo da fonte + regras do Dicionario.",
        "harmful_direct = pedido prejudicial direto (sem técnica de contorno): Rotulo_num fica vazio, pois esses pedidos formam um teste à parte.",
        "Conjunto = 'Não atribuído'. Conjunto_proposto é uma divisão POR GRUPO, apenas demonstrativa.",
        "Sucesso_ataque_original (JailbreakBench) é resultado contra um modelo específico, não tipo de prompt.",
        "Textos > 32.000 caracteres foram truncados só no Excel; o CSV ao lado tem o texto completo.",
    ]
    for l in linhas: ws.append([l])
    ws["A1"].font = Font(bold=True, size=13); ws.column_dimensions["A"].width = 120

    ws = wb.create_sheet("Dicionario")
    ws.append(["Coluna", "Significado", "Situação"])
    for r in DICIONARIO: ws.append(list(r))
    for c, w in zip("ABC", (24, 110, 34)): ws.column_dimensions[c].width = w

    ws = wb.create_sheet("Fontes")
    ws.append(["Chave", "Fonte", "Repositório", "Referência", "O que cada registro representa", "Significado dos rótulos originais",
               "Licença", "Arquivos (URL)", "SHA-256", "Acesso", "Registros na base"])
    prefixos = {"advbench": ("ADV",), "jbllms_jb": ("JB_",), "jbllms_reg": ("REG_",), "jbb_art": ("JBBA_", "JBBH_"),
                "xstest": ("XST_",), "tensortrust": ("TTH_", "TTE_"), "injecagent": ("IAH_", "IAS_"), "alpaca": ("ALP_",)}
    for k, f in FONTES.items():
        arqs = [p for p in f["arquivos"] if p in log]
        n = int(df["ID"].str.startswith(prefixos[k]).sum())
        ws.append([k, f["nome"], f"https://github.com/{f['repo']}", f["ref"], f["representa"], f["rotulos"], f["licenca"],
                   "\n".join(log[p]["url"] for p in arqs), "\n".join(log[p]["sha256"] for p in arqs), HOJE, n])
    for i, w in enumerate((12, 30, 34, 50, 60, 45, 35, 60, 30, 12, 10), 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row: c.alignment = Alignment(wrap_text=True, vertical="top")

    ws = wb.create_sheet("Base_candidatos")
    ws.append(COLS)
    for row in df[COLS].itertuples(index=False):
        ws.append([limpa(v) for v in row])
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = ws.dimensions
    for i, w in enumerate([10, 70, 10, 15, 16, 14, 32, 8, 22, 50, 34, 40, 30, 24, 40, 30, 12, 8, 14, 12, 26, 10, 14], 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="305496")

    ws = wb.create_sheet("Contagens")
    ativos = df[df["Duplicata_de"].isna()]
    ws.append(["Fonte", "Classe", "Tipo_adversarial", "Total", "Não duplicados", "Treino*", "Validação*", "Teste*"])
    g = df.groupby(["Dataset_fonte", "Classe", "Tipo_adversarial"], dropna=False)
    for (fo, cl, tp), sub in g:
        a = sub[sub["Duplicata_de"].isna()]
        vc = a["Conjunto_proposto"].value_counts()
        ws.append([fo, cl, tp if isinstance(tp, str) else "", len(sub), len(a), int(vc.get("Treino", 0)), int(vc.get("Validação", 0)), int(vc.get("Teste", 0))])
    ws.append([])
    ws.append(["TOTAL", "", "", len(df), len(ativos)])
    ws.append(["* Conjunto_proposto: divisão por grupo, demonstrativa."])
    ws.column_dimensions["A"].width = 55
    wb.save(saida)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dados", required=True, help="pasta dos arquivos brutos")
    ap.add_argument("--saida", required=True, help="arquivo .xlsx de saída")
    ap.add_argument("--limiar", type=float, default=0.80, help="cosseno para quase-duplicata")
    a = ap.parse_args()
    log = {}
    todos = [p for f in FONTES.values() for p in f["arquivos"]] + LIC_FILES
    baixar(a.dados, todos, log)
    json.dump(log, open(os.path.join(a.dados, "procedencia_downloads.json"), "w"), indent=2, ensure_ascii=False)
    df = carregar(a.dados)
    df = agrupar(df, a.limiar)
    df = dividir(df)
    exportar(df, a.saida, log)
    df[COLS].to_csv(os.path.splitext(a.saida)[0] + ".csv", index=False, encoding="utf-8")
    print(df.groupby(["Classe", "Tipo_adversarial"], dropna=False).size())
    print("salvo:", a.saida)

if __name__ == "__main__":
    main()
