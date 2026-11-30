"""Neon Runner - moteur de jeu pur (sans affichage).

Toute la logique est ici, indépendante de pygame, pour que l'IA puisse
s'entraîner très vite sans rien dessiner. Unités : 1 unité = la taille du cube.
Le sol est à y = 0, l'axe y monte vers le haut.
"""
import random
from dataclasses import dataclass, field
from typing import List

DT = 1.0 / 60.0          # pas de simulation (60 images/s)
SPEED = 8.5              # vitesse horizontale (unités/s)
GRAVITY = 90.0           # unités/s²
JUMP_VELOCITY = 20.0     # -> hauteur de saut ≈ 2.2, portée ≈ 3.8 unités
PAD_VELOCITY = 28.0      # pad de saut -> hauteur ≈ 4.4 (franchit un mur de 3)
CEIL = 6.0               # hauteur du plafond dans les zones à gravité inversée
FAST_SPEED = 11.5        # portail de vitesse rapide
SLOW_SPEED = 7.0         # portail de vitesse lent
PLAYER_SIZE = 1.0
SPIKE_MARGIN = 0.25      # hitbox des pics plus petite que leur dessin (plus juste)
FALL_DEATH_Y = -3.0

SPIKE, BLOCK, PIT, PAD, GRAV, SPEEDP = 0, 1, 2, 3, 4, 5
N_KINDS = 6
TRIGGERS = (GRAV, SPEEDP)   # portails : s'activent quand le centre du cube les traverse


@dataclass
class Obstacle:
    kind: int     # SPIKE, BLOCK, PIT, PAD, GRAV ou SPEEDP
    x: float      # bord gauche
    y: float      # bas
    w: float
    h: float
    value: float = 0.0   # GRAV : nouvelle gravité (+1/-1) · SPEEDP : nouvelle vitesse · SPIKE : 1 = suspendu

    @property
    def right(self):
        return self.x + self.w

    @property
    def top(self):
        return self.y + self.h


@dataclass
class Level:
    obstacles: List[Obstacle]
    length: float


# --------------------------------------------------------------------------
# Génération procédurale de niveaux : on enchaîne des « motifs » jouables.
# --------------------------------------------------------------------------
def _pattern(kind, x, rng, difficulty, speed=SPEED):
    """Ajoute un motif à partir de x. Renvoie (obstacles, largeur occupée)."""
    obs = []
    if kind == "spike":
        # 3 pics d'affilée seraient infranchissables avec cette physique de saut
        n = rng.choice([1, 2, 2]) if difficulty > 0.3 else rng.choice([1, 1, 2])
        if speed < SPEED:
            n = 1   # en mode lent, les sauts sont trop courts pour 2 pics
        for i in range(n):
            obs.append(Obstacle(SPIKE, x + i, 0, 1, 1))
        return obs, n
    if kind == "block":
        w = rng.randint(2, 5)
        obs.append(Obstacle(BLOCK, x, 0, w, 1))
        if difficulty > 0.5 and w >= 4 and rng.random() < 0.5:
            # pic posé sur le bloc
            obs.append(Obstacle(SPIKE, x + w - 1, 1, 1, 1))
        return obs, w
    if kind == "stairs":
        steps = rng.randint(2, 3)
        cx = x
        for s in range(steps):
            w = 3
            obs.append(Obstacle(BLOCK, cx, 0, w, s + 1))
            cx += w
        return obs, cx - x
    if kind == "pit":
        w = rng.choice([2, 2, 3]) if difficulty > 0.4 and speed >= SPEED else 2
        obs.append(Obstacle(PIT, x, -10, w, 10))
        return obs, w
    if kind == "pit_spike":
        obs.append(Obstacle(SPIKE, x, 0, 1, 1))
        obs.append(Obstacle(PIT, x + 4.5, -10, 2, 10))
        return obs, 6.5
    if kind == "platform":
        # bloc surélevé à franchir en sautant dessus, pics dessous
        obs.append(Obstacle(BLOCK, x, 0, 2, 1))
        obs.append(Obstacle(BLOCK, x + 2, 1, 4, 1))
        obs.append(Obstacle(SPIKE, x + 2, 0, 1, 1))
        obs.append(Obstacle(SPIKE, x + 3, 0, 1, 1))
        return obs, 6
    if kind == "pad":
        # pad de saut puis mur de 3 de haut : impossible à franchir en sautant soi-même
        obs.append(Obstacle(PAD, x, 0, 1, 0.3))
        w = rng.randint(3, 4)
        obs.append(Obstacle(BLOCK, x + 2.5, 0, w, 3))
        return obs, 2.5 + w
    if kind == "gravity":
        # portail -> on court au plafond en évitant des pics suspendus -> portail retour
        obs.append(Obstacle(GRAV, x, 0, 0.6, CEIL, value=-1.0))
        cx = x + 6
        for _ in range(rng.randint(1, 3)):
            n = rng.choice([1, 2])
            for i in range(n):
                obs.append(Obstacle(SPIKE, cx + i, CEIL - 1, 1, 1, value=1.0))
            cx += n + rng.uniform(5.0, 8.0)
        length = cx - x + 1
        obs.append(Obstacle(BLOCK, x, CEIL, length, 1))          # le plafond
        obs.append(Obstacle(GRAV, x + length, 0, 0.6, CEIL, value=1.0))
        return obs, length + 2
    raise ValueError(kind)


def generate_level(seed=None, length=300.0, difficulty=1.0):
    rng = random.Random(seed)
    kinds = ["spike", "spike", "block", "pit"]
    if difficulty > 0.3:
        kinds += ["stairs", "spike"]
    if difficulty > 0.6:
        kinds += ["pit_spike", "platform", "block"]
    if difficulty > 0.3:
        kinds += ["pad"]
    if difficulty > 0.5:
        kinds += ["gravity", "speed"]
    gap_min = 5.5 - 1.5 * difficulty   # jamais < 4 : sinon certains combos sont impossibles

    def gap(speed):
        # plus on va vite, plus il faut d'espace entre deux motifs
        return rng.uniform(gap_min, gap_min + 5.0) * max(1.0, speed / SPEED)

    obstacles = []
    x = 12.0  # zone de départ libre
    while x < length - 15:
        kind = rng.choice(kinds)
        if kind == "speed":
            # portail de vitesse, 2 à 4 motifs simples, puis retour à la vitesse normale
            v = rng.choice([FAST_SPEED, SLOW_SPEED])
            obstacles.append(Obstacle(SPEEDP, x, 0, 0.6, CEIL, value=v))
            x += 6.0 * v / SPEED
            for _ in range(rng.randint(2, 4)):
                if x >= length - 25:
                    break
                new, w = _pattern(rng.choice(["spike", "spike", "block", "pit"]), x, rng, difficulty, v)
                obstacles.extend(new)
                x += w + gap(v)
            obstacles.append(Obstacle(SPEEDP, x, 0, 0.6, CEIL, value=SPEED))
            x += gap(SPEED)
            continue
        if kind == "gravity" and x > length - 50:
            continue
        new, w = _pattern(kind, x, rng, difficulty)
        obstacles.extend(new)
        # espace libre avant le motif suivant (plus serré si difficile)
        x += w + gap(SPEED)
    return Level(obstacles, length)


# --------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------
@dataclass
class GameState:
    level: Level
    x: float = 0.0
    y: float = 0.0
    vy: float = 0.0
    on_ground: bool = True
    dead: bool = False
    won: bool = False
    frames: int = 0
    jumps: int = 0
    grav: float = 1.0       # +1 = normal, -1 = inversée (on court au plafond)
    speed: float = SPEED
    rotation: float = 0.0   # purement visuel


class Game:
    def __init__(self, level: Level):
        self.state = GameState(level=level)
        # trié pour pouvoir chercher rapidement les obstacles proches
        self.obstacles = sorted(level.obstacles, key=lambda o: o.x)
        self._i = 0  # curseur : premier obstacle pas encore dépassé
        self.triggers = [o for o in self.obstacles if o.kind in TRIGGERS]
        self._t = 0  # prochain portail à activer

    # -- requêtes -------------------------------------------------------
    def _advance(self):
        # x ne fait qu'augmenter : on avance un curseur au lieu de tout parcourir
        obs, x = self.obstacles, self.state.x - 8
        while self._i < len(obs) and obs[self._i].right < x:
            self._i += 1

    def nearby(self, kind, x0, x1):
        out = []
        for o in self.obstacles[self._i:]:
            if o.x >= x1:
                break
            if o.kind == kind and o.right > x0:
                out.append(o)
        return out

    def over_pit(self, px):
        # le joueur tombe si son centre est au-dessus d'un trou
        cx = px + PLAYER_SIZE / 2
        return any(p.x <= cx <= p.right for p in self.nearby(PIT, cx - 0.01, cx + 0.01))

    def upcoming(self, n=5):
        s = self.state
        out = []
        for o in self.obstacles[self._i:]:
            if o.right > s.x:
                out.append(o)
                if len(out) == n:
                    break
        return out

    # -- un pas de simulation ------------------------------------------
    def step(self, jump: bool):
        s = self.state
        if s.dead or s.won:
            return
        s.frames += 1
        self._advance()

        if jump and s.on_ground:
            s.vy = JUMP_VELOCITY * s.grav
            s.on_ground = False
            s.jumps += 1

        prev_y = s.y
        s.x += s.speed * DT
        s.vy -= GRAVITY * s.grav * DT
        s.y += s.vy * DT

        # portails (gravité / vitesse)
        trig = self.triggers
        while self._t < len(trig) and s.x + PLAYER_SIZE / 2 >= trig[self._t].x:
            t = trig[self._t]
            if t.kind == GRAV:
                s.grav = t.value
            else:
                s.speed = t.value
            self._t += 1

        px0, px1 = s.x, s.x + PLAYER_SIZE
        s.on_ground = False

        # sol (sauf au-dessus d'un trou)
        if s.grav > 0 and s.y <= 0 and prev_y >= -1e-6 and not self.over_pit(s.x):
            s.y, s.vy, s.on_ground = 0.0, 0.0, True

        # blocs : on peut atterrir dessus (ou dessous si gravité inversée), mais pas les percuter
        for b in self.nearby(BLOCK, px0, px1):
            if s.y < b.top and s.y + PLAYER_SIZE > b.y:
                if s.grav > 0 and prev_y >= b.top - 0.05 and s.vy <= 0:
                    s.y, s.vy, s.on_ground = b.top, 0.0, True
                elif s.grav < 0 and prev_y + PLAYER_SIZE <= b.y + 0.05 and s.vy >= 0:
                    s.y, s.vy, s.on_ground = b.y - PLAYER_SIZE, 0.0, True
                else:
                    s.dead = True
                    return

        # pics : hitbox réduite (la pointe est en bas pour un pic suspendu)
        m = SPIKE_MARGIN
        for k in self.nearby(SPIKE, px0, px1):
            m_top, m_bot = (m * 0.5, m) if k.value else (m, m * 0.5)
            if (px1 > k.x + m and px0 < k.right - m and
                    s.y < k.top - m_top and s.y + PLAYER_SIZE > k.y + m_bot):
                s.dead = True
                return

        # pads de saut : propulsion automatique quand on roule dessus
        if s.on_ground and s.grav > 0:
            for p in self.nearby(PAD, px0, px1):
                if px1 > p.x + 0.2 and px0 < p.right - 0.2 and s.y < 0.1:
                    s.vy, s.on_ground = PAD_VELOCITY, False

        if s.y < FALL_DEATH_Y or s.y > CEIL + 4:
            s.dead = True
            return

        if s.on_ground:
            s.rotation = round(s.rotation / 90.0) * 90.0
        else:
            s.rotation -= 400 * DT

        if s.x >= s.level.length:
            s.won = True

    @property
    def progress(self):
        return min(1.0, self.state.x / self.state.level.length)
