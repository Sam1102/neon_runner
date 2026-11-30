"""Regarder l'IA jouer, et comprendre POURQUOI elle saute.

    python watch.py                 # la meilleure IA, avec ses « pensées » affichées
    python watch.py --compare       # le même niveau joué par l'IA à chaque stade de son apprentissage
    python watch.py --no-explain    # juste regarder, sans explications
    options : --model models/best  --seed 7  --difficulty 1.0  --episodes 1

Touches : Espace = pause · ← / → = ralentir / accélérer · S = passer · Échap = quitter

Ce qu'on affiche :
  * en haut à droite : l'« envie de sauter ». Le réseau donne une note à chaque choix
    (sauter / attendre) = les points qu'il pense gagner ensuite. Il choisit la meilleure.
  * sur les obstacles : on cache chaque obstacle au réseau, un par un, et on regarde
    combien son envie de sauter change. Jaune = cet obstacle le pousse à sauter,
    cyan = il le pousse à attendre. Plus c'est épais, plus il compte.
  * en bas : la courbe de l'envie de sauter au fil du temps, et ▲ = un saut réel.
  * en mode --compare : les ✕ rouges montrent où les versions précédentes sont mortes.
"""
import argparse
import glob
import random
import re

import numpy as np
import pygame
import torch
from stable_baselines3 import DQN, PPO

from env import NeonRunnerEnv, N_OBS, N_SELF, FEATS
from game import SPIKE, BLOCK, PIT, PAD, GRAV, SPEEDP, PLAYER_SIZE, CEIL
from render import W, H, GROUND_PX, UNIT, NEON_CYAN, NEON_PINK, NEON_YELLOW

KIND_NAME = {SPIKE: "du pic", BLOCK: "du bloc", PIT: "du trou", PAD: "du pad de saut",
             GRAV: "du portail de gravité", SPEEDP: "du portail de vitesse"}
VIEW = 15.0   # au-delà, env.py écrase la distance à 1 : l'IA ne sait plus à quelle distance c'est
SPEEDS = [0.1, 0.25, 0.5, 1.0, 2.0]
WHITE = (230, 230, 255)
RED = (255, 70, 70)


class Quit(Exception):
    pass


def load(path):
    try:
        return DQN.load(path, device="cpu")
    except Exception:
        return PPO.load(path, device="cpu")


class Brain:
    """Lit dans la « tête » du réseau de neurones."""

    def __init__(self, model):
        self.model = model
        self.is_dqn = isinstance(model, DQN)

    @torch.no_grad()
    def _scores(self, batch):
        t = torch.as_tensor(batch, dtype=torch.float32)
        if self.is_dqn:
            return self.model.q_net(t).numpy()                     # valeur de chaque action
        return self.model.policy.get_distribution(t).distribution.logits.numpy()

    def explain(self, obs):
        """Renvoie (notes des 2 actions, envie de sauter, effet de chaque obstacle).
        Effet i = de combien l'envie de sauter baisse si on cache l'obstacle i."""
        variants = [obs]
        for i in range(N_OBS):
            o = obs.copy()
            b = N_SELF + i * FEATS
            o[b:b + FEATS] = 0.0
            o[b] = 1.0          # « rien en vue » (même codage que env.py)
            variants.append(o)
        sc = self._scores(np.stack(variants))
        adv = sc[:, 1] - sc[:, 0]
        return sc[0], float(adv[0]), adv[0] - adv[1:]


def model_list(args):
    if not args.compare:
        return [(load(args.model), "meilleure IA")]
    fresh = DQN("MlpPolicy", NeonRunnerEnv(), policy_kwargs=dict(net_arch=[256, 256]),
                device="cpu", seed=0)
    out = [(fresh, "IA jamais entraînée")]
    ckpts = glob.glob("models/ckpt_*_steps.zip")
    steps = lambda p: int(re.search(r"ckpt_(\d+)_steps", p).group(1))
    ckpts = sorted(ckpts, key=steps)
    if len(ckpts) > 4:   # 4 étapes réparties sur tout l'entraînement, pas toutes
        ckpts = [ckpts[round(i * (len(ckpts) - 1) / 3)] for i in range(4)]
    for c in ckpts:
        out.append((load(c), f"après {steps(c) / 1e6:.2f} M décisions d'entraînement"))
    out.append((load(args.model), "meilleure IA"))
    return out


def handle_events(ui):
    for e in pygame.event.get():
        if e.type == pygame.QUIT:
            raise Quit
        if e.type == pygame.KEYDOWN:
            if e.key == pygame.K_ESCAPE:
                raise Quit
            if e.key == pygame.K_SPACE:
                ui["paused"] = not ui["paused"]
            if e.key == pygame.K_LEFT:
                ui["speed"] = max(0, ui["speed"] - 1)
            if e.key == pygame.K_RIGHT:
                ui["speed"] = min(len(SPEEDS) - 1, ui["speed"] + 1)
            if e.key == pygame.K_s:
                ui["skip"] = True


# ---------------------------------------------------------------------------
# Dessins
# ---------------------------------------------------------------------------
def text(scr, font, s, pos, col=WHITE):
    scr.blit(font.render(s, True, col), pos)


def draw_explanation(scr, cam_x, r, ex, explain):
    s = ex["game"].state
    sx = lambda x: int((x - cam_x) * UNIT)

    # où les versions précédentes sont mortes
    for gx, glabel in ex["ghosts"]:
        x = sx(gx + 0.5)
        if -20 < x < W + 20:
            pygame.draw.line(scr, RED, (x - 7, GROUND_PX - 20), (x + 7, GROUND_PX - 6), 3)
            pygame.draw.line(scr, RED, (x + 7, GROUND_PX - 20), (x - 7, GROUND_PX - 6), 3)
            text(scr, r.small, glabel, (x - 20, GROUND_PX - 38), RED)

    # sauts réellement effectués
    for jx in ex["jumps"]:
        x = sx(jx + 0.5)
        if -10 < x < W + 10:
            pygame.draw.polygon(scr, NEON_YELLOW, [(x, GROUND_PX + 4), (x - 6, GROUND_PX + 14),
                                                   (x + 6, GROUND_PX + 14)])
    if not explain:
        return

    # ce que l'IA regarde : chaque obstacle coloré selon son influence
    eff, ups = ex["effects"], ex["upcoming"]
    big = max(1e-6, max((abs(e) for e in eff[:len(ups)]), default=0))
    total = max(1e-6, sum(abs(e) for e in eff[:len(ups)]))
    pcx, pcy = r.to_screen(s.x + PLAYER_SIZE / 2, s.y + PLAYER_SIZE / 2, cam_x)
    for i, ob in enumerate(ups):
        e = eff[i]
        k = abs(e) / big
        col = NEON_YELLOW if e > 0 else NEON_CYAN
        x0 = sx(ob.x)
        if ob.kind == PIT:
            rect = pygame.Rect(x0, GROUND_PX - 6, int(ob.w * UNIT), 30)
        else:
            _, y0 = r.to_screen(ob.x, ob.top, cam_x)
            rect = pygame.Rect(x0, y0, int(ob.w * UNIT), int(ob.h * UNIT))
        rect.inflate_ip(8, 8)
        if k > 0.08:
            pygame.draw.rect(scr, col, rect, 1 + int(4 * k), border_radius=4)
            pygame.draw.line(scr, col, (pcx, pcy), rect.center, 1 + int(3 * k))
            share = abs(e) / total * 100
            text(scr, r.small, f"{'+' if e > 0 else '-'}{share:.0f}%", (rect.x, rect.y - 18), col)

    # panneau « cerveau »
    panel = pygame.Surface((320, 150), pygame.SRCALPHA)
    panel.fill((10, 5, 25, 200))
    scr.blit(panel, (W - 332, 40))
    px, py = W - 322, 48
    text(scr, r.small, "CERVEAU DE L'IA", (px, py), NEON_PINK)
    q = ex["q"]
    text(scr, r.small, f"note si j'attends : {q[0]:+.3f}", (px, py + 20))
    text(scr, r.small, f"note si je saute  : {q[1]:+.3f}", (px, py + 38))
    # jauge attendre <-> sauter
    gx, gy, gw = px, py + 62, 300
    pygame.draw.rect(scr, (50, 40, 80), (gx, gy, gw, 12), border_radius=6)
    v = float(np.tanh(ex["adv"] / ex["scale"]))
    mid = gx + gw // 2
    if v >= 0:
        pygame.draw.rect(scr, NEON_YELLOW, (mid, gy, int(v * gw / 2), 12), border_radius=6)
    else:
        w = int(-v * gw / 2)
        pygame.draw.rect(scr, NEON_CYAN, (mid - w, gy, w, 12), border_radius=6)
    pygame.draw.line(scr, WHITE, (mid, gy - 3), (mid, gy + 15), 2)
    text(scr, r.small, "attendre", (gx, gy + 16), NEON_CYAN)
    text(scr, r.small, "sauter", (gx + gw - 50, gy + 16), NEON_YELLOW)
    if not s.on_ground:
        decision, col = "en l'air : rien à décider", WHITE
    elif ex["adv"] > 0:
        decision, col = "-> JE SAUTE", NEON_YELLOW
    else:
        decision, col = "-> j'attends", NEON_CYAN
    text(scr, r.small, decision, (px, py + 98), col)
    if ex["reason_t"] > 0:
        text(scr, r.small, ex["reason"], (px, py + 118), NEON_YELLOW)

    # courbe de l'envie de sauter (dans la zone du sol)
    hist = ex["hist"][-240:]
    gx0, gy0, gw, gh = 12, GROUND_PX + 22, W - 24, H - GROUND_PX - 30
    zero = gy0 + gh // 2
    pygame.draw.line(scr, (120, 100, 160), (gx0, zero), (gx0 + gw, zero), 1)
    text(scr, r.small, "envie de sauter au fil du temps", (gx0, gy0 - 2), (170, 150, 210))
    n = len(hist)
    for j in range(1, n):
        a, b = hist[j - 1], hist[j]
        x1 = gx0 + gw - (n - j) * gw / 240
        y = lambda v: zero - np.tanh(v / ex["scale"]) * (gh // 2 - 2)
        pygame.draw.line(scr, NEON_YELLOW if b > 0 else NEON_CYAN,
                         (x1 - gw / 240, y(a)), (x1, y(b)), 2)


def reason_for(ex, s):
    ups, eff = ex["upcoming"], ex["effects"]
    if not ups or eff[:len(ups)].max() <= 0:
        return "je saute... par habitude"
    i = int(np.argmax(eff[:len(ups)]))
    dist = max(0.0, ups[i].x - (s.x + PLAYER_SIZE))
    if ups[i].kind == BLOCK and ups[i].y >= CEIL:
        return "surtout à cause du plafond"
    return f"surtout à cause {KIND_NAME[ups[i].kind]} à {dist:.1f} cases"


# ---------------------------------------------------------------------------
def run_episode(env, brain, hud, ghosts, ui, explain):
    obs, _ = env.reset()
    ex = {"game": env.game, "ghosts": ghosts, "jumps": [], "hist": [], "effects": np.zeros(N_OBS),
          "upcoming": [], "q": (0.0, 0.0), "adv": 0.0, "scale": 0.05, "reason": "", "reason_t": 0}
    env.extra_draw = lambda scr, cam_x, r: draw_explanation(scr, cam_x, r, ex, explain)
    env.hud = hud
    env.render()                      # ouvre la fenêtre avant de lire le clavier
    s = env.game.state
    done, info = False, {}
    while not done:
        handle_events(ui)
        while ui["paused"]:
            env.hud = hud + ["PAUSE (Espace)"]
            env.render()
            handle_events(ui)
        if ui["skip"]:
            ui["skip"] = False
            return {"won": False, "progress": env.game.progress, "skipped": True, "x": s.x}
        env.hud = hud + [f"vitesse x{SPEEDS[ui['speed']]}  (<- ->)"]
        env.fps = 60 * SPEEDS[ui["speed"]]

        q, adv, eff = brain.explain(obs)
        action = int(adv > 0)          # le réseau choisit l'action la mieux notée
        ups = [o for o in env.game.upcoming(N_OBS) if o.x - s.x < VIEW]
        ex.update(q=q, adv=adv, effects=eff, upcoming=ups)
        ex["hist"].append(adv)
        ex["scale"] = max(0.02, float(np.percentile(np.abs(ex["hist"][-300:]), 90)))
        ex["reason_t"] -= 1
        x_before, jumps_before = s.x, s.jumps
        if action and s.on_ground:
            ex["reason"], ex["reason_t"] = reason_for(ex, s), 25
        obs, _, done, _, info = env.step(action)
        if s.jumps > jumps_before:
            ex["jumps"].append(x_before)

    # petite pause sur le résultat
    msg = "GAGNÉ !" if info["won"] else f"MORTE à {info['progress'] * 100:.0f}%"
    for _ in range(80):
        handle_events(ui)
        env.renderer.draw(env.game, hud, overlay=msg, extra=env.extra_draw)
        env.renderer.tick(60)
    info["x"] = s.x
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/best")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--difficulty", type=float, default=1.0)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--compare", action="store_true",
                    help="même niveau joué par l'IA à chaque étape de son entraînement")
    ap.add_argument("--no-explain", dest="explain", action="store_false")
    args = ap.parse_args()

    models = model_list(args)
    env = NeonRunnerEnv(difficulty=args.difficulty, render_mode="human")
    ui = {"paused": False, "speed": 2 if args.explain else 3, "skip": False}
    try:
        for ep in range(args.episodes):
            seed = args.seed if args.seed is not None else random.randint(0, 10**6)
            env.fixed_seed = seed
            ghosts = []
            for k, (model, label) in enumerate(models):
                hud = [f"{label}", f"niveau #{seed} - épisode {ep + 1}/{args.episodes}"]
                if len(models) > 1:
                    hud[0] = f"version {k + 1}/{len(models)} : {label}"
                info = run_episode(env, Brain(model), hud, ghosts, ui, args.explain)
                res = "GAGNÉ" if info["won"] else f"morte à {info['progress'] * 100:.0f}%"
                print(f"niveau #{seed} | {label:<40} {res}")
                if not info["won"]:
                    ghosts.append((info["x"], f"v{k + 1}"))
    except Quit:
        pass
    env.close()


if __name__ == "__main__":
    main()
