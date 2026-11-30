"""
All experiment "knobs" live here.
Change a value, run again and compare the results in results/history.csv.
"""

# ---------------- Maze ----------------
MAZE_WIDTH = 10           # number of cells horizontally
MAZE_HEIGHT = 7           # number of cells vertically
MAZE_SEED = 42            # same seed = same maze (change it to generate another one)
SHORTCUTS = 0.0           # 0.0 = perfect maze (single path); 0.1 = opens ~10% extra walls
TILE_SIZE = 40            # size of each tile on screen (pixels)

# ---------------- Evolution (genetic algorithm) ----------------
POPULATION = 60           # cars per generation (epoch)
ELITE = 4                 # the N best pass unchanged to the next generation (shown in gold)
TOURNAMENT = 3            # tournament size for parent selection
CROSSOVER_RATE = 0.7      # chance that a child mixes 2 parents
MUTATION_RATE = 0.10      # chance that each weight gets mutated
MUTATION_STRENGTH = 0.30  # mutation size (standard deviation of the noise)
GA_SEED = None            # None = random on every run; a number = reproducible

# ---------------- Brain (neural network) ----------------
HIDDEN_LAYERS = [12]      # neurons per hidden layer. E.g. [8], [16], [12, 8]
NUM_SENSORS = 7           # how many vision "rays" the car has
SENSOR_SPREAD = 180       # total angle covered by the sensors (degrees)
SENSOR_RANGE = 5.0        # how far a sensor can see (in tiles)
EXIT_COMPASS = False      # True = the car "feels" which direction the exit is

# ---------------- Car / physics ----------------
MAX_SPEED = 3.0           # tiles per second
MAX_TURN = 220.0          # degrees per second
CAR_RADIUS = 0.22         # car size (in tiles; a corridor is 1.0)
MAX_TIME = 120.0          # simulated seconds per generation
NO_PROGRESS_TIMEOUT = 25.0  # dies after this long without getting closer to the exit (biggest dead end takes ~21s)
DT = 1 / 30               # simulation time step (seconds)
