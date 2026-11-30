"""O carrinho: enxerga por sensores (raios), decide com a rede neural e se move."""
import math

import numpy as np

import config as C


def n_entradas():
    return C.NUM_SENSORES + 1 + (2 if C.SENSOR_DIRECAO_SAIDA else 0)


class Carrinho:
    def __init__(self, cerebro, lab):
        self.cerebro = cerebro
        self.lab = lab
        self.x, self.y = lab.inicio
        self.ang = lab.angulo_inicial
        self.vel = 0.0
        self.vivo = True
        self.chegou = False
        self.bateu = False
        self.tempo = 0.0
        self.melhor_dist = lab.dist_inicio
        self.tempo_melhor = 0.0
        self.sem_progresso = 0.0
        abertura = math.radians(C.ABERTURA_SENSORES)
        if C.NUM_SENSORES == 1:
            self.angs_sensores = [0.0]
        else:
            self.angs_sensores = [
                -abertura / 2 + abertura * i / (C.NUM_SENSORES - 1) for i in range(C.NUM_SENSORES)
            ]
        self.leituras = [C.ALCANCE_SENSOR] * C.NUM_SENSORES

    def entradas(self):
        self.leituras = [self.lab.raio(self.x, self.y, self.ang + a, C.ALCANCE_SENSOR) for a in self.angs_sensores]
        e = [d / C.ALCANCE_SENSOR for d in self.leituras]
        e.append(self.vel / C.VEL_MAX)
        if C.SENSOR_DIRECAO_SAIDA:
            sx, sy = self.lab.saida
            rel = math.atan2(sy + 0.5 - self.y, sx + 0.5 - self.x) - self.ang
            e += [math.sin(rel), math.cos(rel)]
        return np.array(e)

    def passo(self, dt):
        if not self.vivo:
            return
        saida = self.cerebro.ativar(self.entradas())
        giro = math.tanh(saida[0]) * math.radians(C.GIRO_MAX)
        self.vel = C.VEL_MAX / (1 + math.exp(-saida[1]))  # sigmoide: 0..VEL_MAX
        self.ang += giro * dt
        self.x += math.cos(self.ang) * self.vel * dt
        self.y += math.sin(self.ang) * self.vel * dt
        self.tempo += dt

        if self.lab.colide(self.x, self.y, C.RAIO_CARRO):
            self.vivo, self.bateu = False, True
            return

        d = self.lab.distancia(self.x, self.y)
        if d < self.melhor_dist:
            self.melhor_dist = d
            self.tempo_melhor = self.tempo
            self.sem_progresso = 0.0
        else:
            self.sem_progresso += dt

        if d == 0:
            self.vivo, self.chegou = False, True
        elif self.tempo >= C.TEMPO_MAX or self.sem_progresso >= C.TEMPO_SEM_PROGRESSO:
            self.vivo = False

    @property
    def progresso(self):
        """0..1 — fração do caminho até a saída que ele já percorreu."""
        return (self.lab.dist_inicio - self.melhor_dist) / self.lab.dist_inicio

    def fitness(self):
        f = self.progresso
        if self.chegou:
            f += 1.0 + (1.0 - self.tempo / C.TEMPO_MAX)  # chegou: bônus + bônus de rapidez
        else:
            f += 0.01 * (1.0 - self.tempo_melhor / C.TEMPO_MAX)  # desempate: chegou mais longe mais rápido
        return f
