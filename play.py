"""Jouer soi-même.  Espace / flèche haut / clic = sauter (maintenir = sauts en chaîne).
R = recommencer, N = nouveau niveau, Échap = quitter.

    python play.py [--seed 42] [--difficulty 1.0]
"""
import argparse
import random
import pygame

from game import Game, generate_level
from render import Renderer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--difficulty", type=float, default=1.0)
    args = ap.parse_args()

    seed = args.seed if args.seed is not None else random.randint(0, 10**6)
    r = Renderer()
    game = Game(generate_level(seed, difficulty=args.difficulty))
    attempts = 1

    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                return
            if e.type == pygame.KEYDOWN and e.key in (pygame.K_r, pygame.K_n):
                if e.key == pygame.K_n:
                    seed = random.randint(0, 10**6)
                    attempts = 0
                game = Game(generate_level(seed, difficulty=args.difficulty))
                attempts += 1

        keys = pygame.key.get_pressed()
        jump = keys[pygame.K_SPACE] or keys[pygame.K_UP] or pygame.mouse.get_pressed()[0]
        game.step(jump)

        overlay = None
        if game.state.dead:
            overlay = "BOOM !  [R] rejouer"
        elif game.state.won:
            overlay = "NIVEAU TERMINÉ !"
        r.draw(game, [f"niveau #{seed}", f"essai {attempts}"], overlay)
        r.tick(60)


if __name__ == "__main__":
    main()
