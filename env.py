"""Environnement Gymnasium pour entraîner une IA sur Neon Runner.

Observation (vecteur de nombres) :
  - hauteur du joueur, vitesse verticale, au sol ou non, sens de la gravité, vitesse
  - pour les N prochains obstacles : distance, bas, haut, largeur, valeur, type (one-hot)
    (types : pic, bloc, trou, pad de saut, portail de gravité, portail de vitesse)
Action : 0 = ne rien faire, 1 = sauter
Récompense : + progression, -1 si mort, +2 si niveau terminé
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from game import Game, generate_level, PIT, GRAV, SPEEDP, SPEED, N_KINDS

N_OBS = 8
N_SELF = 5                 # y, vy, au sol, gravité, vitesse
FEATS = 5 + N_KINDS        # dx, bas, haut, largeur, valeur, puis un 1 dans la case du type


class NeonRunnerEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(self, difficulty=(0.3, 1.0), level_length=300.0, frame_skip=2,
                 fixed_seed=None, render_mode=None):
        super().__init__()
        self.difficulty = difficulty
        self.level_length = level_length
        self.frame_skip = frame_skip
        self.fixed_seed = fixed_seed
        self.render_mode = render_mode
        self.renderer = None
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Box(-5.0, 5.0, shape=(N_SELF + N_OBS * FEATS,), dtype=np.float32)
        self.game = None

    def _sample_difficulty(self):
        d = self.difficulty
        return float(self.np_random.uniform(*d)) if isinstance(d, tuple) else float(d)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        lvl_seed = self.fixed_seed if self.fixed_seed is not None else int(self.np_random.integers(0, 2**31))
        self.level_seed = lvl_seed
        self.game = Game(generate_level(lvl_seed, self.level_length, self._sample_difficulty()))
        return self._obs(), {}

    def _obs(self):
        s = self.game.state
        o = np.zeros(N_SELF + N_OBS * FEATS, dtype=np.float32)
        o[0] = s.y / 3.0
        o[1] = s.vy / 20.0
        o[2] = float(s.on_ground)
        o[3] = s.grav
        o[4] = s.speed / SPEED
        for i in range(N_OBS):
            base = N_SELF + i * FEATS
            o[base] = 1.0  # « très loin » par défaut
        for i, ob in enumerate(self.game.upcoming(N_OBS)):
            base = N_SELF + i * FEATS
            bottom, top = (0.0, 0.0) if ob.kind == PIT else (ob.y, ob.top)
            o[base + 0] = np.clip((ob.x - s.x) / 15.0, -1, 1)
            o[base + 1] = bottom / 3.0
            o[base + 2] = top / 3.0
            o[base + 3] = min(ob.w, 25.0) / 5.0
            o[base + 4] = ob.value / SPEED if ob.kind == SPEEDP else ob.value
            o[base + 5 + ob.kind] = 1.0
        return o

    def step(self, action):
        s = self.game.state
        x_before = s.x
        for _ in range(self.frame_skip):
            self.game.step(bool(action))
            if self.render_mode == "human":
                self.render()
            if s.dead or s.won:
                break
        reward = (s.x - x_before) * 0.1
        if s.dead:
            reward -= 1.0
        if s.won:
            reward += 2.0
        terminated = s.dead or s.won
        info = {"progress": self.game.progress, "won": s.won, "level_seed": self.level_seed}
        return self._obs(), reward, terminated, False, info

    def render(self):
        if self.renderer is None:
            from render import Renderer
            self.renderer = Renderer("Neon Runner - IA")
        import pygame
        pygame.event.pump()
        self.renderer.draw(self.game, getattr(self, "hud", []), extra=getattr(self, "extra_draw", None))
        self.renderer.tick(getattr(self, "fps", 60))

    def close(self):
        if self.renderer is not None:
            import pygame
            pygame.quit()
            self.renderer = None
