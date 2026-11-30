"""
Labirinto IA — carrinhos com rede neural aprendendo a sair de um labirinto por neuroevolução.

Uso:
  python main.py                       # treina vendo na tela
  python main.py --sem-tela -g 100     # treina rápido, sem janela, 100 gerações
  python main.py --continuar           # continua de onde parou (resultados/populacao.npz)
  python main.py --assistir            # só assiste o melhor cérebro salvo
  python main.py --assistir --semente 7   # testa o campeão num labirinto que ele nunca viu
"""
import argparse
import csv
import math
import os
import sys
import time

import numpy as np

import config as C
from carrinho import Carrinho, n_entradas
from genetico import nova_geracao
from labirinto import Labirinto
from rede_neural import RedeNeural, genoma_aleatorio

PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados")
ARQ_POP = os.path.join(PASTA, "populacao.npz")
ARQ_MELHOR = os.path.join(PASTA, "melhor_cerebro.npz")
ARQ_HIST = os.path.join(PASTA, "historico.csv")
COLUNAS = ["geracao", "melhor_fitness", "media_fitness", "chegaram", "populacao",
           "melhor_tempo_s", "melhor_progresso_pct", "bateram", "segundos_reais"]


class Treino:
    def __init__(self, args):
        self.args = args
        self.camadas = [n_entradas(), *C.CAMADAS_OCULTAS, 2]
        semente = args.semente if args.semente is not None else C.SEMENTE_LABIRINTO
        self.lab = Labirinto(C.LAB_LARGURA, C.LAB_ALTURA, semente, C.ATALHOS)
        self.rng = np.random.default_rng(C.SEMENTE_GA)
        self.assistir = args.assistir
        self.geracao = 1
        self.historico = []
        self.recorde_tempo = None
        os.makedirs(PASTA, exist_ok=True)

        if self.assistir:
            dados = self._carregar(ARQ_MELHOR)
            self.genomas = [dados["genomas"][0]]
            print(f"Assistindo o melhor cérebro (da geração {int(dados['geracao'])}).")
        elif args.continuar and os.path.exists(ARQ_POP):
            dados = self._carregar(ARQ_POP)
            self.genomas = list(dados["genomas"])
            self.geracao = int(dados["geracao"]) + 1
            if os.path.exists(ARQ_HIST):
                with open(ARQ_HIST, newline="", encoding="utf-8") as f:
                    self.historico = [{k: (float(v) if v != "" else float("nan")) for k, v in r.items()}
                                      for r in csv.DictReader(f)]
            while len(self.genomas) < C.POPULACAO:
                self.genomas.append(genoma_aleatorio(self.camadas, self.rng))
            self.genomas = self.genomas[:C.POPULACAO]
            print(f"Continuando da geração {self.geracao}.")
        else:
            self.genomas = [genoma_aleatorio(self.camadas, self.rng) for _ in range(C.POPULACAO)]
            with open(ARQ_HIST, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(COLUNAS)
        print(f"Rede: {self.camadas}  |  Labirinto {C.LAB_LARGURA}x{C.LAB_ALTURA} semente {semente}"
              f"  |  caminho ótimo = {self.lab.dist_inicio} tiles")
        self.iniciar_geracao()

    def _carregar(self, arq):
        if not os.path.exists(arq):
            sys.exit(f"Arquivo {arq} não existe. Treine primeiro.")
        dados = np.load(arq)
        if list(dados["camadas"]) != self.camadas:
            sys.exit(f"O cérebro salvo tem camadas {list(dados['camadas'])}, mas o config atual pede "
                     f"{self.camadas}. Rode sem --continuar (treino novo) ou volte o config.")
        return dados

    def iniciar_geracao(self):
        self.carros = [Carrinho(RedeNeural(self.camadas, g), self.lab) for g in self.genomas]
        self.inicio_real = time.time()

    def passo(self):
        algum_vivo = False
        for c in self.carros:
            c.passo(C.DT)
            algum_vivo |= c.vivo
        return algum_vivo

    def lider(self):
        vivos = [c for c in self.carros if c.vivo]
        if not vivos:
            return None
        return min(vivos, key=lambda c: (c.melhor_dist, -c.tempo))

    def fechar_geracao(self):
        if self.assistir:
            c = self.carros[0]
            print(f"  chegou={c.chegou}  tempo={c.tempo:.1f}s  progresso={c.progresso*100:.0f}%")
            self.iniciar_geracao()
            return

        fit = np.array([c.fitness() for c in self.carros])
        i_melhor = int(np.argmax(fit))
        melhor = self.carros[i_melhor]
        chegaram = [c for c in self.carros if c.chegou]
        melhor_tempo = min((c.tempo for c in chegaram), default=float("nan"))
        if chegaram and (self.recorde_tempo is None or melhor_tempo < self.recorde_tempo):
            self.recorde_tempo = melhor_tempo
        linha = {
            "geracao": self.geracao,
            "melhor_fitness": round(float(fit.max()), 4),
            "media_fitness": round(float(fit.mean()), 4),
            "chegaram": len(chegaram),
            "populacao": len(self.carros),
            "melhor_tempo_s": round(melhor_tempo, 2) if chegaram else "",
            "melhor_progresso_pct": round(melhor.progresso * 100, 1),
            "bateram": sum(c.bateu for c in self.carros),
            "segundos_reais": round(time.time() - self.inicio_real, 1),
        }
        with open(ARQ_HIST, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([linha[k] for k in COLUNAS])
        self.historico.append({k: (float(v) if v != "" else float("nan")) for k, v in linha.items()})

        tempo_txt = f"{melhor_tempo:5.1f}s" if chegaram else "  -  "
        print(f"Geração {self.geracao:4d} | melhor {fit.max():.3f} | média {fit.mean():.3f} | "
              f"chegaram {len(chegaram):3d}/{len(self.carros)} | melhor tempo {tempo_txt} | "
              f"progresso máx {melhor.progresso*100:5.1f}% | bateram {linha['bateram']}")

        np.savez(ARQ_MELHOR, genomas=np.array([self.genomas[i_melhor]]),
                 camadas=np.array(self.camadas), geracao=self.geracao)
        self.genomas = nova_geracao(self.genomas, fit, self.rng)
        np.savez(ARQ_POP, genomas=np.array(self.genomas),
                 camadas=np.array(self.camadas), geracao=self.geracao)
        self.geracao += 1
        self.iniciar_geracao()


# ======================= modo sem tela =======================

def rodar_sem_tela(t, n_geracoes):
    ultima = t.geracao + n_geracoes
    while t.geracao < ultima:
        while t.passo():
            pass
        t.fechar_geracao()
    print(f"\nPronto! Histórico em {ARQ_HIST}")


# ======================= modo com tela =======================

COR_FUNDO = (18, 20, 28)
COR_PAREDE = (52, 58, 80)
COR_CHAO = (28, 31, 42)
COR_INICIO = (60, 120, 220)
COR_SAIDA = (60, 200, 110)
COR_CARRO = (230, 90, 90)
COR_ELITE = (250, 200, 60)
COR_MORTO = (70, 70, 80)
COR_TEXTO = (220, 222, 230)
COR_SENSOR = (120, 220, 255)
PAINEL = 280


def rodar_com_tela(t, n_geracoes):
    import pygame

    pygame.init()
    T = C.TAMANHO_TILE
    larg_lab, alt_lab = t.lab.W * T, t.lab.H * T
    tela = pygame.display.set_mode((larg_lab + PAINEL, max(alt_lab, 460)))
    pygame.display.set_caption("Labirinto IA — neuroevolução")
    fonte = pygame.font.SysFont("consolas", 16)
    fonte_g = pygame.font.SysFont("consolas", 22, bold=True)
    relogio = pygame.time.Clock()

    fundo = pygame.Surface((larg_lab, alt_lab))
    for y in range(t.lab.H):
        for x in range(t.lab.W):
            cor = COR_PAREDE if t.lab.grid[y, x] else COR_CHAO
            pygame.draw.rect(fundo, cor, (x * T, y * T, T, T))
    pygame.draw.rect(fundo, COR_INICIO, (1 * T + 4, 1 * T + 4, T - 8, T - 8), 2)
    sx, sy = t.lab.saida
    pygame.draw.rect(fundo, COR_SAIDA, (sx * T + 3, sy * T + 3, T - 6, T - 6))

    velocidade = 1        # passos de simulação por quadro
    pausado = False
    sensores = True
    ultima = t.geracao + n_geracoes if n_geracoes else None

    def desenhar_carro(c, cor):
        px, py = c.x * T, c.y * T
        r = C.RAIO_CARRO * T * 1.6
        pts = [(px + math.cos(c.ang + a) * r * k, py + math.sin(c.ang + a) * r * k)
               for a, k in ((0, 1.2), (2.5, 0.9), (-2.5, 0.9))]
        pygame.draw.polygon(tela, cor, pts)

    while True:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                pygame.quit()
                print(f"\nHistórico em {ARQ_HIST}")
                return
            if ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_SPACE:
                    pausado = not pausado
                elif ev.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS, pygame.K_UP):
                    velocidade = min(velocidade * 2, 256)
                elif ev.key in (pygame.K_MINUS, pygame.K_KP_MINUS, pygame.K_DOWN):
                    velocidade = max(velocidade // 2, 1)
                elif ev.key == pygame.K_s:
                    sensores = not sensores
                elif ev.key == pygame.K_n:
                    for c in t.carros:
                        c.vivo = False

        if not pausado:
            for _ in range(velocidade):
                if not t.passo():
                    t.fechar_geracao()
                    if ultima and t.geracao >= ultima:
                        pygame.quit()
                        print(f"\nPronto! Histórico em {ARQ_HIST}")
                        return
                    break

        # ---- desenho ----
        tela.fill(COR_FUNDO)
        tela.blit(fundo, (0, 0))
        for i, c in enumerate(t.carros):
            if not c.vivo and not c.chegou:
                desenhar_carro(c, COR_MORTO)
        for i, c in enumerate(t.carros):
            if c.vivo:
                desenhar_carro(c, COR_ELITE if (i < C.ELITE and t.geracao > 1 and not t.assistir) else COR_CARRO)
        lider = t.lider()
        if lider and sensores:
            for a, d in zip(lider.angs_sensores, lider.leituras):
                ex = lider.x + math.cos(lider.ang + a) * d
                ey = lider.y + math.sin(lider.ang + a) * d
                pygame.draw.line(tela, COR_SENSOR, (lider.x * T, lider.y * T), (ex * T, ey * T), 1)
                pygame.draw.circle(tela, COR_SENSOR, (int(ex * T), int(ey * T)), 3)
            pygame.draw.circle(tela, (255, 255, 255), (int(lider.x * T), int(lider.y * T)),
                               int(C.RAIO_CARRO * T * 2.2), 1)

        # ---- painel ----
        x0 = larg_lab + 16
        vivos = sum(c.vivo for c in t.carros)
        chegaram = sum(c.chegou for c in t.carros)
        tempo_sim = max(c.tempo for c in t.carros)
        titulo = "ASSISTINDO" if t.assistir else f"GERAÇÃO {t.geracao}"
        tela.blit(fonte_g.render(titulo, True, COR_ELITE), (x0, 14))
        linhas = [
            f"vivos:      {vivos}/{len(t.carros)}",
            f"chegaram:   {chegaram}",
            f"tempo:      {tempo_sim:5.1f}s",
            f"velocidade: {velocidade}x" + ("  (PAUSA)" if pausado else ""),
            f"recorde:    {t.recorde_tempo:.1f}s" if t.recorde_tempo else "recorde:    -",
            f"rede:       {t.camadas}",
        ]
        for k, txt in enumerate(linhas):
            tela.blit(fonte.render(txt, True, COR_TEXTO), (x0, 52 + k * 22))

        # gráfico do melhor fitness (amarelo) e média (azul)
        gx, gy, gw, gh = x0, 200, PAINEL - 32, 140
        pygame.draw.rect(tela, (35, 38, 52), (gx, gy, gw, gh))
        tela.blit(fonte.render("fitness por geração", True, COR_TEXTO), (gx, gy - 20))
        h = t.historico[-80:]
        if len(h) >= 2:
            topo = max(3.0, max(r["melhor_fitness"] for r in h))
            for chave, cor in (("media_fitness", COR_INICIO), ("melhor_fitness", COR_ELITE)):
                pts = [(gx + i * (gw - 1) / (len(h) - 1), gy + gh - 1 - r[chave] / topo * (gh - 2))
                       for i, r in enumerate(h)]
                pygame.draw.lines(tela, cor, False, pts, 2)
            y1 = gy + gh - 1 - 1.0 / topo * (gh - 2)
            pygame.draw.line(tela, COR_SAIDA, (gx, y1), (gx + gw, y1), 1)  # acima disso = chegou

        ajuda = ["ESPAÇO pausa", "+ / - velocidade", "S sensores", "N pula geração", "ESC sai"]
        for k, txt in enumerate(ajuda):
            tela.blit(fonte.render(txt, True, (140, 145, 160)), (x0, 360 + k * 20))

        pygame.display.flip()
        relogio.tick(60)


def main():
    p = argparse.ArgumentParser(description="Carrinhos aprendendo a sair do labirinto")
    p.add_argument("--sem-tela", action="store_true", help="treina sem janela (bem mais rápido)")
    p.add_argument("-g", "--geracoes", type=int, default=None, help="quantas gerações rodar")
    p.add_argument("--continuar", action="store_true", help="continua o treino salvo")
    p.add_argument("--assistir", action="store_true", help="só assiste o melhor cérebro salvo")
    p.add_argument("--semente", type=int, default=None, help="semente do labirinto (sobrepõe o config)")
    args = p.parse_args()

    t = Treino(args)
    if args.sem_tela:
        if args.assistir:
            sys.exit("--assistir precisa de tela.")
        rodar_sem_tela(t, args.geracoes or 50)
    else:
        rodar_com_tela(t, args.geracoes)


if __name__ == "__main__":
    main()
