"""
Maze AI Learning — neural-network cars learning to escape a maze through neuroevolution.

Usage:
  python main.py                        # train while watching on screen
  python main.py --headless -g 100      # fast training, no window, 100 generations
  python main.py --resume               # continue where it stopped (results/population.npz)
  python main.py --watch                # just watch the best saved brain
  python main.py --watch --seed 7       # test the champion on a maze it has never seen
"""
import argparse
import csv
import math
import os
import sys
import time

import numpy as np

import config as C
from car import Car, num_inputs
from genetics import next_generation
from maze import Maze
from neural_network import NeuralNetwork, random_genome

FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
POP_FILE = os.path.join(FOLDER, "population.npz")
BEST_FILE = os.path.join(FOLDER, "best_brain.npz")
HISTORY_FILE = os.path.join(FOLDER, "history.csv")
COLUMNS = ["generation", "best_fitness", "avg_fitness", "escaped", "population",
           "best_time_s", "best_progress_pct", "crashed", "real_seconds"]


def _to_float(v):
    return float(v) if v != "" else float("nan")


class Trainer:
    def __init__(self, args):
        self.args = args
        self.layers = [num_inputs(), *C.HIDDEN_LAYERS, 2]
        seed = args.seed if args.seed is not None else C.MAZE_SEED
        self.maze = Maze(C.MAZE_WIDTH, C.MAZE_HEIGHT, seed, C.SHORTCUTS)
        self.rng = np.random.default_rng(C.GA_SEED)
        self.watch = args.watch
        self.generation = 1
        self.history = []
        self.record_time = None
        os.makedirs(FOLDER, exist_ok=True)

        if self.watch:
            data = self._load(BEST_FILE)
            self.genomes = [data["genomes"][0]]
            print(f"Watching the best brain (from generation {int(data['generation'])}).")
        elif args.resume and os.path.exists(POP_FILE):
            data = self._load(POP_FILE)
            self.genomes = list(data["genomes"])
            self.generation = int(data["generation"]) + 1
            if os.path.exists(HISTORY_FILE):
                with open(HISTORY_FILE, newline="", encoding="utf-8") as f:
                    self.history = [{k: _to_float(v) for k, v in r.items()} for r in csv.DictReader(f)]
            while len(self.genomes) < C.POPULATION:
                self.genomes.append(random_genome(self.layers, self.rng))
            self.genomes = self.genomes[:C.POPULATION]
            print(f"Resuming from generation {self.generation}.")
        else:
            self.genomes = [random_genome(self.layers, self.rng) for _ in range(C.POPULATION)]
            with open(HISTORY_FILE, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(COLUMNS)
        print(f"Network: {self.layers}  |  Maze {C.MAZE_WIDTH}x{C.MAZE_HEIGHT} seed {seed}"
              f"  |  optimal path = {self.maze.start_dist} tiles")
        self.start_generation()

    def _load(self, path):
        if not os.path.exists(path):
            sys.exit(f"File {path} does not exist. Train first.")
        data = np.load(path)
        if list(data["layers"]) != self.layers:
            sys.exit(f"The saved brain has layers {list(data['layers'])}, but the current config asks for "
                     f"{self.layers}. Run without --resume (fresh training) or revert the config.")
        return data

    def start_generation(self):
        self.cars = [Car(NeuralNetwork(self.layers, g), self.maze) for g in self.genomes]
        self.real_start = time.time()

    def step(self):
        any_alive = False
        for c in self.cars:
            c.step(C.DT)
            any_alive |= c.alive
        return any_alive

    def leader(self):
        alive = [c for c in self.cars if c.alive]
        if not alive:
            return None
        return min(alive, key=lambda c: (c.best_dist, -c.time))

    def end_generation(self):
        if self.watch:
            c = self.cars[0]
            print(f"  escaped={c.escaped}  time={c.time:.1f}s  progress={c.progress*100:.0f}%")
            self.start_generation()
            return

        fit = np.array([c.fitness() for c in self.cars])
        i_best = int(np.argmax(fit))
        best = self.cars[i_best]
        escaped = [c for c in self.cars if c.escaped]
        best_time = min((c.time for c in escaped), default=float("nan"))
        if escaped and (self.record_time is None or best_time < self.record_time):
            self.record_time = best_time
        row = {
            "generation": self.generation,
            "best_fitness": round(float(fit.max()), 4),
            "avg_fitness": round(float(fit.mean()), 4),
            "escaped": len(escaped),
            "population": len(self.cars),
            "best_time_s": round(best_time, 2) if escaped else "",
            "best_progress_pct": round(best.progress * 100, 1),
            "crashed": sum(c.crashed for c in self.cars),
            "real_seconds": round(time.time() - self.real_start, 1),
        }
        with open(HISTORY_FILE, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([row[k] for k in COLUMNS])
        self.history.append({k: _to_float(v) for k, v in row.items()})

        time_txt = f"{best_time:5.1f}s" if escaped else "  -  "
        print(f"Generation {self.generation:4d} | best {fit.max():.3f} | avg {fit.mean():.3f} | "
              f"escaped {len(escaped):3d}/{len(self.cars)} | best time {time_txt} | "
              f"max progress {best.progress*100:5.1f}% | crashed {row['crashed']}")

        np.savez(BEST_FILE, genomes=np.array([self.genomes[i_best]]),
                 layers=np.array(self.layers), generation=self.generation)
        self.genomes = next_generation(self.genomes, fit, self.rng)
        np.savez(POP_FILE, genomes=np.array(self.genomes),
                 layers=np.array(self.layers), generation=self.generation)
        self.generation += 1
        self.start_generation()


# ======================= headless mode =======================

def run_headless(t, n_generations):
    last = t.generation + n_generations
    while t.generation < last:
        while t.step():
            pass
        t.end_generation()
    print(f"\nDone! History saved to {HISTORY_FILE}")


# ======================= window mode =======================

BG_COLOR = (18, 20, 28)
WALL_COLOR = (52, 58, 80)
FLOOR_COLOR = (28, 31, 42)
START_COLOR = (60, 120, 220)
EXIT_COLOR = (60, 200, 110)
CAR_COLOR = (230, 90, 90)
ELITE_COLOR = (250, 200, 60)
DEAD_COLOR = (70, 70, 80)
TEXT_COLOR = (220, 222, 230)
SENSOR_COLOR = (120, 220, 255)
PANEL = 280


def run_window(t, n_generations):
    import pygame

    pygame.init()
    T = C.TILE_SIZE
    maze_w, maze_h = t.maze.W * T, t.maze.H * T
    screen = pygame.display.set_mode((maze_w + PANEL, max(maze_h, 460)))
    pygame.display.set_caption("Maze AI Learning — neuroevolution")
    font = pygame.font.SysFont("consolas", 16)
    font_big = pygame.font.SysFont("consolas", 22, bold=True)
    clock = pygame.time.Clock()

    background = pygame.Surface((maze_w, maze_h))
    for y in range(t.maze.H):
        for x in range(t.maze.W):
            color = WALL_COLOR if t.maze.grid[y, x] else FLOOR_COLOR
            pygame.draw.rect(background, color, (x * T, y * T, T, T))
    pygame.draw.rect(background, START_COLOR, (1 * T + 4, 1 * T + 4, T - 8, T - 8), 2)
    ex, ey = t.maze.exit
    pygame.draw.rect(background, EXIT_COLOR, (ex * T + 3, ey * T + 3, T - 6, T - 6))

    speed = 1             # simulation steps per frame
    paused = False
    show_sensors = True
    last = t.generation + n_generations if n_generations else None

    def draw_car(c, color):
        px, py = c.x * T, c.y * T
        r = C.CAR_RADIUS * T * 1.6
        pts = [(px + math.cos(c.angle + a) * r * k, py + math.sin(c.angle + a) * r * k)
               for a, k in ((0, 1.2), (2.5, 0.9), (-2.5, 0.9))]
        pygame.draw.polygon(screen, color, pts)

    while True:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                pygame.quit()
                print(f"\nHistory saved to {HISTORY_FILE}")
                return
            if ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_SPACE:
                    paused = not paused
                elif ev.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS, pygame.K_UP):
                    speed = min(speed * 2, 256)
                elif ev.key in (pygame.K_MINUS, pygame.K_KP_MINUS, pygame.K_DOWN):
                    speed = max(speed // 2, 1)
                elif ev.key == pygame.K_s:
                    show_sensors = not show_sensors
                elif ev.key == pygame.K_n:
                    for c in t.cars:
                        c.alive = False

        if not paused:
            for _ in range(speed):
                if not t.step():
                    t.end_generation()
                    if last and t.generation >= last:
                        pygame.quit()
                        print(f"\nDone! History saved to {HISTORY_FILE}")
                        return
                    break

        # ---- drawing ----
        screen.fill(BG_COLOR)
        screen.blit(background, (0, 0))
        for c in t.cars:
            if not c.alive and not c.escaped:
                draw_car(c, DEAD_COLOR)
        for i, c in enumerate(t.cars):
            if c.alive:
                draw_car(c, ELITE_COLOR if (i < C.ELITE and t.generation > 1 and not t.watch) else CAR_COLOR)
        leader = t.leader()
        if leader and show_sensors:
            for a, d in zip(leader.sensor_angles, leader.readings):
                sx = leader.x + math.cos(leader.angle + a) * d
                sy = leader.y + math.sin(leader.angle + a) * d
                pygame.draw.line(screen, SENSOR_COLOR, (leader.x * T, leader.y * T), (sx * T, sy * T), 1)
                pygame.draw.circle(screen, SENSOR_COLOR, (int(sx * T), int(sy * T)), 3)
            pygame.draw.circle(screen, (255, 255, 255), (int(leader.x * T), int(leader.y * T)),
                               int(C.CAR_RADIUS * T * 2.2), 1)

        # ---- side panel ----
        x0 = maze_w + 16
        alive = sum(c.alive for c in t.cars)
        escaped = sum(c.escaped for c in t.cars)
        sim_time = max(c.time for c in t.cars)
        title = "WATCHING" if t.watch else f"GENERATION {t.generation}"
        screen.blit(font_big.render(title, True, ELITE_COLOR), (x0, 14))
        lines = [
            f"alive:    {alive}/{len(t.cars)}",
            f"escaped:  {escaped}",
            f"time:     {sim_time:5.1f}s",
            f"speed:    {speed}x" + ("  (PAUSED)" if paused else ""),
            f"record:   {t.record_time:.1f}s" if t.record_time else "record:   -",
            f"network:  {t.layers}",
        ]
        for k, txt in enumerate(lines):
            screen.blit(font.render(txt, True, TEXT_COLOR), (x0, 52 + k * 22))

        # best fitness (yellow) and average (blue) chart
        gx, gy, gw, gh = x0, 200, PANEL - 32, 140
        pygame.draw.rect(screen, (35, 38, 52), (gx, gy, gw, gh))
        screen.blit(font.render("fitness per generation", True, TEXT_COLOR), (gx, gy - 20))
        h = t.history[-80:]
        if len(h) >= 2:
            top = max(3.0, max(r["best_fitness"] for r in h))
            for key, color in (("avg_fitness", START_COLOR), ("best_fitness", ELITE_COLOR)):
                pts = [(gx + i * (gw - 1) / (len(h) - 1), gy + gh - 1 - r[key] / top * (gh - 2))
                       for i, r in enumerate(h)]
                pygame.draw.lines(screen, color, False, pts, 2)
            y1 = gy + gh - 1 - 1.0 / top * (gh - 2)
            pygame.draw.line(screen, EXIT_COLOR, (gx, y1), (gx + gw, y1), 1)  # above = escaped

        help_lines = ["SPACE pause", "+ / - speed", "S sensors", "N skip generation", "ESC quit"]
        for k, txt in enumerate(help_lines):
            screen.blit(font.render(txt, True, (140, 145, 160)), (x0, 360 + k * 20))

        pygame.display.flip()
        clock.tick(60)


def main():
    p = argparse.ArgumentParser(description="Neural-network cars learning to escape a maze")
    p.add_argument("--headless", action="store_true", help="train without a window (much faster)")
    p.add_argument("-g", "--generations", type=int, default=None, help="how many generations to run")
    p.add_argument("--resume", action="store_true", help="continue the saved training")
    p.add_argument("--watch", action="store_true", help="just watch the best saved brain")
    p.add_argument("--seed", type=int, default=None, help="maze seed (overrides config)")
    args = p.parse_args()

    t = Trainer(args)
    if args.headless:
        if args.watch:
            sys.exit("--watch needs a window.")
        run_headless(t, args.generations or 50)
    else:
        run_window(t, args.generations)


if __name__ == "__main__":
    main()
