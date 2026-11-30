"""
Todos os "botões" do experimento ficam aqui.
Mude um valor, rode de novo e compare os resultados em resultados/historico.csv.
"""

# ---------------- Labirinto ----------------
LAB_LARGURA = 10          # nº de células na horizontal
LAB_ALTURA = 7            # nº de células na vertical
SEMENTE_LABIRINTO = 42    # mesma semente = mesmo labirinto (troque pra gerar outro)
ATALHOS = 0.0             # 0.0 = labirinto perfeito (1 caminho só); 0.1 = abre ~10% de paredes extras
TAMANHO_TILE = 40         # tamanho do quadradinho na tela (pixels)

# ---------------- Evolução (algoritmo genético) ----------------
POPULACAO = 60            # quantos carrinhos por geração (época)
ELITE = 4                 # os N melhores passam intactos pra próxima geração (aparecem dourados)
TORNEIO = 3               # tamanho do torneio na seleção dos pais
TAXA_CROSSOVER = 0.7      # chance de um filho misturar 2 pais
TAXA_MUTACAO = 0.10       # chance de cada peso sofrer mutação
FORCA_MUTACAO = 0.30      # tamanho da mutação (desvio padrão do ruído)
SEMENTE_GA = None         # None = aleatório a cada execução; um número = reprodutível

# ---------------- Cérebro (rede neural) ----------------
CAMADAS_OCULTAS = [12]    # neurônios por camada oculta. Ex: [8], [16], [12, 8]
NUM_SENSORES = 7          # quantos "raios" de visão o carrinho tem
ABERTURA_SENSORES = 180   # ângulo total coberto pelos sensores (graus)
ALCANCE_SENSOR = 5.0      # até onde o sensor enxerga (em tiles)
SENSOR_DIRECAO_SAIDA = False  # True = carrinho "sente" pra que lado fica a saída (uma bússola)

# ---------------- Carrinho / física ----------------
VEL_MAX = 3.0             # tiles por segundo
GIRO_MAX = 220.0          # graus por segundo
RAIO_CARRO = 0.22         # tamanho do carrinho (em tiles; corredor = 1.0)
TEMPO_MAX = 120.0         # segundos de simulação por geração
TEMPO_SEM_PROGRESSO = 25.0  # morre se ficar esse tempo sem se aproximar da saída (beco maior leva ~21s)
DT = 1 / 30               # passo da simulação (segundos)
