"""Geração do labirinto (grade de tiles), raios dos sensores e mapa de distâncias."""
import math
import random
from collections import deque

import numpy as np


class Labirinto:
    def __init__(self, largura, altura, semente, atalhos=0.0):
        rng = random.Random(semente)
        self.W, self.H = 2 * largura + 1, 2 * altura + 1
        grid = np.ones((self.H, self.W), dtype=bool)  # True = parede; indexado [y, x]

        # Labirinto perfeito via DFS (backtracker)
        visitado = {(0, 0)}
        pilha = [(0, 0)]
        grid[1, 1] = False
        while pilha:
            cx, cy = pilha[-1]
            vizinhos = [
                (cx + dx, cy + dy, dx, dy)
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
                if 0 <= cx + dx < largura and 0 <= cy + dy < altura and (cx + dx, cy + dy) not in visitado
            ]
            if not vizinhos:
                pilha.pop()
                continue
            nx, ny, dx, dy = rng.choice(vizinhos)
            grid[2 * cy + 1 + dy, 2 * cx + 1 + dx] = False
            grid[2 * ny + 1, 2 * nx + 1] = False
            visitado.add((nx, ny))
            pilha.append((nx, ny))

        # Paredes extras removidas (cria caminhos alternativos)
        if atalhos > 0:
            candidatas = [
                (x, y) for y in range(1, self.H - 1) for x in range(1, self.W - 1)
                if grid[y, x] and (x % 2) != (y % 2)
            ]
            for x, y in rng.sample(candidatas, int(len(candidatas) * atalhos)):
                grid[y, x] = False

        self.grid = grid
        self.inicio = (1.5, 1.5)
        self.saida = (self.W - 2, self.H - 2)  # tile (x, y)
        self.angulo_inicial = 0.0 if not grid[1, 2] else math.pi / 2

        # Distância (em tiles, andando pelos corredores) de cada tile até a saída.
        # Isso NÃO é dado ao carrinho — é só o "juiz" que mede o quanto ele avançou.
        dist = np.full((self.H, self.W), 10**6, dtype=np.int32)
        sx, sy = self.saida
        dist[sy, sx] = 0
        fila = deque([(sx, sy)])
        while fila:
            x, y = fila.popleft()
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = x + dx, y + dy
                if not grid[ny, nx] and dist[ny, nx] > dist[y, x] + 1:
                    dist[ny, nx] = dist[y, x] + 1
                    fila.append((nx, ny))
        self.dist = dist
        self.dist_inicio = int(dist[1, 1])

    def eh_parede(self, tx, ty):
        if tx < 0 or ty < 0 or tx >= self.W or ty >= self.H:
            return True
        return self.grid[ty, tx]

    def colide(self, x, y, r):
        return (
            self.eh_parede(int(x - r), int(y - r)) or self.eh_parede(int(x + r), int(y - r))
            or self.eh_parede(int(x - r), int(y + r)) or self.eh_parede(int(x + r), int(y + r))
        )

    def distancia(self, x, y):
        return int(self.dist[int(y), int(x)])

    def raio(self, x, y, ang, alcance):
        """Distância até a parede mais próxima na direção `ang` (DDA na grade)."""
        dx, dy = math.cos(ang), math.sin(ang)
        tx, ty = int(x), int(y)
        if abs(dx) < 1e-9:
            passo_x, delta_x, lado_x = 0, 1e30, 1e30
        else:
            passo_x = 1 if dx > 0 else -1
            delta_x = abs(1 / dx)
            lado_x = ((tx + 1 - x) if dx > 0 else (x - tx)) * delta_x
        if abs(dy) < 1e-9:
            passo_y, delta_y, lado_y = 0, 1e30, 1e30
        else:
            passo_y = 1 if dy > 0 else -1
            delta_y = abs(1 / dy)
            lado_y = ((ty + 1 - y) if dy > 0 else (y - ty)) * delta_y
        while True:
            if lado_x < lado_y:
                t = lado_x
                lado_x += delta_x
                tx += passo_x
            else:
                t = lado_y
                lado_y += delta_y
                ty += passo_y
            if t >= alcance:
                return alcance
            if self.eh_parede(tx, ty):
                return t
