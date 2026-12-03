"""Figura do fluxo metodológico: mesmo formato da figura aprovada no TCC I, com a etapa Teste dos Ataques."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]
AZUL = "#0b34c4"
W, H, PASSO, ALTURA = 1.48, 0.8, 1.8, 1.45

LINHA = ["Coleta dos\nDados", "Preparação\ndos Dados", "Teste dos\nAtaques", "Geração de\nEmbeddings",
         "Treinamento\ndos Modelos", "Avaliação\ndos Modelos"]
COLUNA = ["Análise dos\nResultados", "Apresentação\ndos Resultados"]
x0 = W / 2 + 0.05
pos = [(x0 + i * PASSO, H / 2 + 0.05) for i in range(len(LINHA))]
pos += [(pos[-1][0], pos[-1][1] + (i + 1) * ALTURA) for i in range(len(COLUNA))]

fig, ax = plt.subplots(figsize=(10, 4.15))
ax.set_xlim(0, pos[5][0] + W / 2 + 0.05)
ax.set_ylim(0, pos[-1][1] + H / 2 + 0.05)
ax.axis("off")
for (x, y), nome in zip(pos, LINHA + COLUNA):
    ax.add_patch(Rectangle((x - W / 2, y - H / 2), W, H, lw=2.4, ec=AZUL, fc="white"))
    ax.text(x, y, nome, ha="center", va="center", color=AZUL, fontsize=10, fontweight="bold", linespacing=1.2)
for i, ((a, b), (c, d)) in enumerate(zip(pos, pos[1:])):
    ini, fim = ((a + W / 2, b), (c - W / 2, d)) if i < 5 else ((a, b + H / 2), (c, d - H / 2))
    ax.add_patch(FancyArrowPatch(ini, fim, arrowstyle="-|>", mutation_scale=15, lw=2.4, color=AZUL, shrinkA=0, shrinkB=0))
fig.savefig(Path(__file__).resolve().parents[1] / "overleaf/Imagens/metodologia.png", dpi=220,
            bbox_inches="tight", pad_inches=0.05, facecolor="white")
