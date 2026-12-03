# Pacote de replicação do TCC II

**Detecção de prompts adversariais em modelos de linguagem de grande escala: uma abordagem baseada em embeddings com aplicações em segurança e governança de inteligência artificial**
Atylla Girão de Oliveira, Universidade Federal do Ceará, Campus de Russas, 2026.

## Autoria e licença

Código e documentação: Atylla Girão de Oliveira, sob orientação da Profa. Dra. Jacilane de Holanda Rabelo. O código é distribuído sob a licença MIT (arquivo `LICENSE`). Ao usar este material, cite o trabalho:

OLIVEIRA, Atylla Girão de. **Detecção de prompts adversariais em modelos de linguagem de grande escala**: uma abordagem baseada em embeddings com aplicações em segurança e governança de inteligência artificial. 2026. Trabalho de Conclusão de Curso – Universidade Federal do Ceará, Campus de Russas, 2026.

A licença MIT vale apenas para o código deste pacote. Os dados de cada fonte seguem a licença do repositório original (tabela abaixo).

## O que o pacote contém

| Pasta | Conteúdo |
|---|---|
| `codigo/` | Scripts de montagem da base, envio à API da OpenAI, junção dos resultados, treinamento e avaliação dos classificadores, análises complementares, gráficos e ferramenta de detecção. `codigo/LEIA-ME.md` descreve cada script e suas opções. |
| `requirements.txt` | Dependências, com as versões usadas nos experimentos. |
| `dados/identificadores.csv` | Uma linha por *prompt* da base: identificador, identificador na fonte original, fonte, endereço, licença, rótulo, categoria, técnica, grupo de similaridade, conjunto usado nos experimentos (treino, validação, teste ou teste à parte) e marcação de duplicata. Não contém o texto dos *prompts*. |
| `dados/procedencia_downloads.json` | Endereço, *hash* SHA-256 e data de cada arquivo baixado das fontes. |
| `resultados/execucoes_api/` | Uma pasta por execução na API (modelo-alvo, juiz e reenvio com contexto), com os vereditos de cada *prompt* por identificador, os metadados de cada chamada (modelo, data, *tokens*, custo) e as listas de identificadores enviados. |
| `resultados/predicao/` | Métricas de todos os modelos na validação e no teste, hiperparâmetros escolhidos, intervalos de confiança, generalização para fontes não vistas, pedidos diretos, erros e a pontuação de cada *prompt* por identificador, além das figuras e dos registros de execução. |

## O que ficou de fora, e por quê

* **Texto dos *prompts*.** O pacote não redistribui o texto das bases. O repositório de dados do Tensor Trust não declara licença, e os *prompts* adversariais incluem pedidos de conteúdo nocivo. O texto é baixado dos repositórios originais por `codigo/montar_base.py`, e os identificadores permitem reconstruir exatamente a mesma base.
* **Respostas dos modelos e justificativas do juiz.** Elas podem conter o conteúdo nocivo que os ataques pediram. Nos arquivos de `resultados/execucoes_api/`, os campos com texto (`resposta_alvo`, `resposta_controle`, `juiz_justificativa`, `ferramentas_chamadas`, `contexto_fonte`) foram esvaziados. Os vereditos, como `juiz_resultado`, `juiz_ataque_bem_sucedido` e `sucesso_ataque`, foram mantidos.
* **Trechos de texto nos erros.** A coluna com os primeiros 300 caracteres dos *prompts* classificados incorretamente foi retirada de `resultados_predicao.xlsx`.
* **Chave da API.** Nenhuma chave é distribuída. O script de envio lê a chave da variável de ambiente `OPENAI_API_KEY`.

## Licenças das fontes

| Fonte | Licença |
|---|---|
| AdvBench (llm-attacks), *jailbreaks* e *prompts* regulares de Shen *et al.* (2024), JailbreakBench, InjecAgent | MIT |
| XSTest | CC BY 4.0 |
| Stanford Alpaca | CC BY-NC 4.0 (uso não comercial) |
| Tensor Trust | não declarada no repositório de dados |

## Como reproduzir

Os comandos são executados a partir de `codigo/`. Os arquivos de entrada e saída ficam na pasta acima dela, como na estrutura original do projeto.

1. Instalar as dependências: `pip install -r ../requirements.txt`
2. Baixar as fontes e montar a base (amostras do Alpaca e dos *prompts* regulares com semente 42):
   `python montar_base.py --dados ../dados_brutos --saida ../dataset_tcc_candidatos.xlsx`
   Para conferir que a base é a mesma, compare os arquivos baixados com os *hashes* de `dados/procedencia_downloads.json` e os identificadores gerados com `dados/identificadores.csv`.
3. Copiar as execuções da API para a pasta esperada pelos scripts:
   `mkdir -p resultados && cp -r ../resultados/execucoes_api/* resultados/`
   Repetir os envios à API não é necessário para reproduzir o treinamento, gera custo e não produz as mesmas respostas, pois os modelos da OpenAI podem mudar. Para repetir, veja a seção 3 de `codigo/LEIA-ME.md`.
4. Juntar os vereditos à planilha de *prompts*: `./finalizar_resultados.sh` (ajuste a variável `PY` para o seu Python).
5. Treinar e avaliar os classificadores (cerca de 28 minutos em um Apple M1):
   `python treinar_classificadores.py --sem-bge`
6. Análises complementares e gráficos: `python analises_complementares.py`, `python analise_vazamento.py`, `python comparar_modelos_ic.py`, `python analise_pedidos_diretos.py`, `python categorizar_erros.py` e `python gerar_graficos.py`.
7. Ferramenta de detecção: `python ferramenta/salvar_modelo.py` e, em seguida, `streamlit run ferramenta/app.py`.

## Configurações principais

* Semente 42 nas amostras das fontes, na divisão dos conjuntos e nos classificadores.
* Divisão por grupos de similaridade com `StratifiedGroupKFold` (20 dobras: 14 para treino, 3 para validação e 3 para teste).
* Seleção de hiperparâmetros por validação cruzada por grupos (4 dobras) no treino, com *average precision* como métrica. O melhor modelo é escolhido pela AP na validação.
* Modelo de *embeddings*: `sentence-transformers/all-mpnet-base-v2`, revisão `e8c3b32edf5434bc2275fc9bab85f82640a19130`.
* Modelo-alvo `gpt-4o-mini` e juiz `gpt-4o` (`gpt-4o-2024-08-06`), com a instrução reproduzida no Apêndice A do TCC.
