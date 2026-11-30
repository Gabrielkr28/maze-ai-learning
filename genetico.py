"""Algoritmo genético: seleciona os melhores, cruza e muta para criar a próxima geração."""
import numpy as np

import config as C


def _torneio(genomas, fitness, rng):
    idx = rng.choice(len(genomas), C.TORNEIO, replace=False)
    return genomas[idx[np.argmax(fitness[idx])]]


def nova_geracao(genomas, fitness, rng):
    fitness = np.asarray(fitness)
    ordem = np.argsort(-fitness)
    nova = [genomas[i].copy() for i in ordem[:C.ELITE]]  # elite passa intacta
    n = len(genomas[0])
    while len(nova) < C.POPULACAO:
        p1 = _torneio(genomas, fitness, rng)
        if rng.random() < C.TAXA_CROSSOVER:
            p2 = _torneio(genomas, fitness, rng)
            filho = np.where(rng.random(n) < 0.5, p1, p2)
        else:
            filho = p1.copy()
        mut = rng.random(n) < C.TAXA_MUTACAO
        filho[mut] += rng.normal(0, C.FORCA_MUTACAO, mut.sum())
        nova.append(filho)
    return nova
