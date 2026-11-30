# Maze AI Learning

Little cars driven by neural networks learn to escape a top-down maze — with no map and no
one teaching them the way. Every **generation** (epoch), the cars that got furthest (and fastest)
become the parents of the next generation, with small random mutations. This is
**neuroevolution**: neural networks trained by a genetic algorithm instead of backpropagation.

Built with Python, NumPy and pygame-ce.

## How it works

| Piece | Details |
|---|---|
| **Maze** | Generated from a seed (randomized depth-first search). Blue square = start, green square = exit. Same seed → same maze. |
| **Sensors** | Each car only "sees" 7 distance rays to the nearest wall (spread over 180°) plus its own speed. It does **not** know the map. |
| **Brain** | A small multilayer perceptron: `8 inputs → 12 hidden (tanh) → 2 outputs`. Outputs are steering and throttle. |
| **Fitness** | Fraction of the path to the exit the car covered (measured by corridor distance, not straight line). Reaching the exit adds +1 plus a bonus for arriving faster. Fitness above 1.0 means the car escaped. |
| **Death** | Hitting a wall, making no progress for 25 s, or exceeding 120 s. |
| **Evolution** | Elitism (top 4 survive unchanged), tournament selection, uniform crossover and Gaussian mutation. |

On screen, **gold** cars are the elite (best of the previous generation), **red** cars are new
offspring, and the cyan lines are the sensors of the current leader. The side panel plots best
(yellow) and average (blue) fitness per generation; the green line marks fitness 1.0 (escaped).

## Installation

Requires Python 3.10+.

```bash
git clone https://github.com/Gabrielkr28/maze-ai-learning.git
cd maze-ai-learning
pip install -r requirements.txt
```

## Usage

| Command | What it does |
|---|---|
| `python main.py` | Train while watching on screen |
| `python main.py --sem-tela -g 200` | Fast headless training for 200 generations |
| `python main.py --continuar` | Resume the saved training |
| `python main.py --assistir` | Watch the best saved brain drive |
| `python main.py --assistir --semente 7` | Test the champion on a maze it has never seen |

Flags: `--sem-tela` = headless, `-g / --geracoes` = number of generations,
`--continuar` = continue, `--assistir` = watch, `--semente` = maze seed.

**Keyboard (window mode):** `SPACE` pause · `+` / `-` simulation speed · `S` toggle sensors ·
`N` skip generation · `ESC` quit (progress is saved every generation).

## Results

Everything is written to `resultados/`:

- `historico.csv` — one row per generation: best/average fitness, how many escaped, best time,
  best progress %, how many crashed, real seconds spent.
- `melhor_cerebro.npz` — weights of the best brain of the last generation.
- `populacao.npz` — the whole population (used by `--continuar`).

## Experimenting

All knobs live in [`config.py`](config.py):

| Setting | Effect |
|---|---|
| `LAB_LARGURA`, `LAB_ALTURA`, `SEMENTE_LABIRINTO` | Maze size and layout |
| `ATALHOS` | `0.0` = perfect maze (single path); `0.1` opens ~10% extra walls, creating loops |
| `POPULACAO`, `ELITE`, `TORNEIO` | Population size and selection pressure |
| `TAXA_MUTACAO`, `FORCA_MUTACAO`, `TAXA_CROSSOVER` | How much offspring differ from parents |
| `CAMADAS_OCULTAS` | Hidden layers, e.g. `[8]`, `[16]`, `[12, 8]` |
| `NUM_SENSORES`, `ABERTURA_SENSORES`, `ALCANCE_SENSOR` | What the car can see |
| `SENSOR_DIRECAO_SAIDA` | `True` gives the car a "compass" pointing to the exit |
| `TEMPO_SEM_PROGRESSO`, `TEMPO_MAX` | How long a car may wander before being removed |

Changing the network shape (hidden layers, sensors or compass) makes old saves incompatible —
start a fresh run without `--continuar`.

### Lessons so far

- With a 5 s "no progress" limit, training plateaued at **75.7%** of the path. The cause: at that
  point the maze has a 32-tile dead end that takes ~21 s to explore and come back from. Memoryless
  cars can only learn reactive rules (like "follow the right wall"), which sometimes require walking
  through dead ends — and the short limit killed exactly that strategy. The limit was raised to 25 s.

## Project structure

```
main.py          training loop, window rendering, headless mode, saving/loading
config.py        all experiment parameters
labirinto.py     maze generation, sensor raycasting (DDA), corridor distance map
carrinho.py      car physics, sensors and fitness
rede_neural.py   the neural network (weights = genome)
genetico.py      selection, crossover and mutation
```
