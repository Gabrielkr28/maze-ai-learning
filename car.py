"""The car: sees through sensors (rays), decides with its neural network and moves."""
import math

import numpy as np

import config as C


def num_inputs():
    return C.NUM_SENSORS + 1 + (2 if C.EXIT_COMPASS else 0)


class Car:
    def __init__(self, brain, maze):
        self.brain = brain
        self.maze = maze
        self.x, self.y = maze.start
        self.angle = maze.start_angle
        self.speed = 0.0
        self.alive = True
        self.escaped = False
        self.crashed = False
        self.time = 0.0
        self.best_dist = maze.start_dist
        self.best_time = 0.0
        self.no_progress = 0.0
        spread = math.radians(C.SENSOR_SPREAD)
        if C.NUM_SENSORS == 1:
            self.sensor_angles = [0.0]
        else:
            self.sensor_angles = [
                -spread / 2 + spread * i / (C.NUM_SENSORS - 1) for i in range(C.NUM_SENSORS)
            ]
        self.readings = [C.SENSOR_RANGE] * C.NUM_SENSORS

    def inputs(self):
        self.readings = [self.maze.ray(self.x, self.y, self.angle + a, C.SENSOR_RANGE) for a in self.sensor_angles]
        e = [d / C.SENSOR_RANGE for d in self.readings]
        e.append(self.speed / C.MAX_SPEED)
        if C.EXIT_COMPASS:
            ex, ey = self.maze.exit
            rel = math.atan2(ey + 0.5 - self.y, ex + 0.5 - self.x) - self.angle
            e += [math.sin(rel), math.cos(rel)]
        return np.array(e)

    def step(self, dt):
        if not self.alive:
            return
        out = self.brain.forward(self.inputs())
        turn = math.tanh(out[0]) * math.radians(C.MAX_TURN)
        self.speed = C.MAX_SPEED / (1 + math.exp(-out[1]))  # sigmoid: 0..MAX_SPEED
        self.angle += turn * dt
        self.x += math.cos(self.angle) * self.speed * dt
        self.y += math.sin(self.angle) * self.speed * dt
        self.time += dt

        if self.maze.collides(self.x, self.y, C.CAR_RADIUS):
            self.alive, self.crashed = False, True
            return

        d = self.maze.distance(self.x, self.y)
        if d < self.best_dist:
            self.best_dist = d
            self.best_time = self.time
            self.no_progress = 0.0
        else:
            self.no_progress += dt

        if d == 0:
            self.alive, self.escaped = False, True
        elif self.time >= C.MAX_TIME or self.no_progress >= C.NO_PROGRESS_TIMEOUT:
            self.alive = False

    @property
    def progress(self):
        """0..1 — fraction of the path to the exit already covered."""
        return (self.maze.start_dist - self.best_dist) / self.maze.start_dist

    def fitness(self):
        f = self.progress
        if self.escaped:
            f += 1.0 + (1.0 - self.time / C.MAX_TIME)  # escaped: bonus + speed bonus
        else:
            f += 0.01 * (1.0 - self.best_time / C.MAX_TIME)  # tie-breaker: got as far, but faster
        return f
