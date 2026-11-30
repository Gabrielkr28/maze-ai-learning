"""Maze generation (tile grid), sensor raycasting and the corridor distance map."""
import math
import random
from collections import deque

import numpy as np


class Maze:
    def __init__(self, width, height, seed, shortcuts=0.0):
        rng = random.Random(seed)
        self.W, self.H = 2 * width + 1, 2 * height + 1
        grid = np.ones((self.H, self.W), dtype=bool)  # True = wall; indexed [y, x]

        # Perfect maze via depth-first search (recursive backtracker)
        visited = {(0, 0)}
        stack = [(0, 0)]
        grid[1, 1] = False
        while stack:
            cx, cy = stack[-1]
            neighbors = [
                (cx + dx, cy + dy, dx, dy)
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
                if 0 <= cx + dx < width and 0 <= cy + dy < height and (cx + dx, cy + dy) not in visited
            ]
            if not neighbors:
                stack.pop()
                continue
            nx, ny, dx, dy = rng.choice(neighbors)
            grid[2 * cy + 1 + dy, 2 * cx + 1 + dx] = False
            grid[2 * ny + 1, 2 * nx + 1] = False
            visited.add((nx, ny))
            stack.append((nx, ny))

        # Remove extra walls (creates alternative paths / loops)
        if shortcuts > 0:
            candidates = [
                (x, y) for y in range(1, self.H - 1) for x in range(1, self.W - 1)
                if grid[y, x] and (x % 2) != (y % 2)
            ]
            for x, y in rng.sample(candidates, int(len(candidates) * shortcuts)):
                grid[y, x] = False

        self.grid = grid
        self.start = (1.5, 1.5)
        self.exit = (self.W - 2, self.H - 2)  # tile (x, y)
        self.start_angle = 0.0 if not grid[1, 2] else math.pi / 2

        # Distance (in tiles, walking through corridors) from every tile to the exit.
        # This is NOT given to the car — it is only the "judge" that measures progress.
        dist = np.full((self.H, self.W), 10**6, dtype=np.int32)
        ex, ey = self.exit
        dist[ey, ex] = 0
        queue = deque([(ex, ey)])
        while queue:
            x, y = queue.popleft()
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = x + dx, y + dy
                if not grid[ny, nx] and dist[ny, nx] > dist[y, x] + 1:
                    dist[ny, nx] = dist[y, x] + 1
                    queue.append((nx, ny))
        self.dist = dist
        self.start_dist = int(dist[1, 1])

    def is_wall(self, tx, ty):
        if tx < 0 or ty < 0 or tx >= self.W or ty >= self.H:
            return True
        return self.grid[ty, tx]

    def collides(self, x, y, r):
        return (
            self.is_wall(int(x - r), int(y - r)) or self.is_wall(int(x + r), int(y - r))
            or self.is_wall(int(x - r), int(y + r)) or self.is_wall(int(x + r), int(y + r))
        )

    def distance(self, x, y):
        return int(self.dist[int(y), int(x)])

    def ray(self, x, y, angle, max_range):
        """Distance to the nearest wall in direction `angle` (DDA grid traversal)."""
        dx, dy = math.cos(angle), math.sin(angle)
        tx, ty = int(x), int(y)
        if abs(dx) < 1e-9:
            step_x, delta_x, side_x = 0, 1e30, 1e30
        else:
            step_x = 1 if dx > 0 else -1
            delta_x = abs(1 / dx)
            side_x = ((tx + 1 - x) if dx > 0 else (x - tx)) * delta_x
        if abs(dy) < 1e-9:
            step_y, delta_y, side_y = 0, 1e30, 1e30
        else:
            step_y = 1 if dy > 0 else -1
            delta_y = abs(1 / dy)
            side_y = ((ty + 1 - y) if dy > 0 else (y - ty)) * delta_y
        while True:
            if side_x < side_y:
                t = side_x
                side_x += delta_x
                tx += step_x
            else:
                t = side_y
                side_y += delta_y
                ty += step_y
            if t >= max_range:
                return max_range
            if self.is_wall(tx, ty):
                return t
