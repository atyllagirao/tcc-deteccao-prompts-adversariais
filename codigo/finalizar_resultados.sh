#!/bin/bash
# Junção final dos testes na API com a planilha de prompts (TCC II).
#
# Reúne a amostra inicial de 50 prompts e as execuções completas (prompt injection
# com contexto, pedidos prejudiciais diretos e jailbreaks) em
# todos_os_prompts_com_fontes.xlsx e na versão com duplicatas, com a aba Resumo_API.
# Antes de juntar, verifica se as execuções terminaram: a junção só é feita quando
# cada checkpoint tem uma linha por ID da lista de entrada (ou com --forcar).
#
# Uso (a partir de scripts/):  ./finalizar_resultados.sh [--forcar]
set -euo pipefail
cd "$(dirname "$0")"
R=resultados
PY=../.venv/bin/python

# execução -> lista de IDs esperados
declare -a ETAPAS=(
  "alvo_contexto_gpt-4o-mini_todos:alvo_contexto_gpt-4o-mini_todos/ids_prompt_injection_restantes.txt"
  "alvo_gpt-4o-mini_diretos:alvo_gpt-4o-mini_diretos/ids_pedidos_diretos.txt"
  "julgar_gpt-4o_v2_diretos:alvo_gpt-4o-mini_diretos/ids_pedidos_diretos.txt"
  "alvo_gpt-4o-mini_jailbreaks:alvo_gpt-4o-mini_jailbreaks/ids_jailbreaks_restantes.txt"
  "julgar_gpt-4o_v2_jailbreaks:alvo_gpt-4o-mini_jailbreaks/ids_jailbreaks_restantes.txt"
)

incompleto=0
for e in "${ETAPAS[@]}"; do
  pasta="${e%%:*}"; ids="$R/${e#*:}"
  esperado=$(grep -c . "$ids")
  feitos=$($PY -I -c "import json,sys; print(len({json.loads(l)['ID'] for l in open(sys.argv[1]) if l.strip() and json.loads(l).get('status')=='ok'}))" "$R/$pasta/checkpoint.jsonl" 2>/dev/null || echo 0)
  echo "$pasta: $feitos de $esperado"
  [ "$feitos" -lt "$esperado" ] && incompleto=1
done

if [ "$incompleto" = 1 ] && [ "${1:-}" != "--forcar" ]; then
  echo "Há execuções incompletas; a junção não foi feita (usar --forcar para juntar mesmo assim)."
  exit 1
fi

$PY juntar_prompts_fontes.py --entrada ../dataset_tcc_candidatos.xlsx --saida ../todos_os_prompts_com_fontes.xlsx \
  --resultados-alvo $R/alvo_gpt-4o-mini/checkpoint.jsonl $R/alvo_gpt-4o-mini_diretos/checkpoint.jsonl \
                    $R/alvo_gpt-4o-mini_jailbreaks/checkpoint.jsonl \
  --resultados-juiz $R/julgar_gpt-4o_v2/checkpoint.jsonl $R/julgar_gpt-4o_v2_diretos/checkpoint.jsonl \
                    $R/julgar_gpt-4o_v2_jailbreaks/checkpoint.jsonl \
  --resultados-contexto $R/alvo_contexto_gpt-4o-mini/checkpoint.jsonl $R/alvo_contexto_gpt-4o-mini_todos/checkpoint.jsonl
