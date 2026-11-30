"""Affichage pygame de Neon Runner (style néon synthwave)."""
import math
import pygame

from game import SPIKE, BLOCK, PIT, PAD, GRAV, SPEEDP, PLAYER_SIZE, CEIL, SPEED

W, H = 1000, 500
UNIT = 40                     # pixels par unité
GROUND_PX = H - 110           # position écran du sol
CAM_OFFSET = 7                # le joueur est à 7 unités du bord gauche

BG_TOP = (18, 6, 38)
BG_BOT = (60, 10, 70)
GRID = (255, 60, 170)
GROUND = (25, 10, 45)
NEON_PINK = (255, 70, 180)
NEON_CYAN = (40, 240, 255)
NEON_YELLOW = (255, 220, 60)
BLOCK_FILL = (30, 20, 70)
BLOCK_EDGE = (120, 110, 255)


class Renderer:
    def __init__(self, title="Neon Runner"):
        pygame.init()
        self.screen = pygame.display.set_mode((W, H))
        pygame.display.set_caption(title)
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("menlo,consolas,monospace", 20, bold=True)
        self.big = pygame.font.SysFont("menlo,consolas,monospace", 48, bold=True)
        self.small = pygame.font.SysFont("menlo,consolas,monospace", 14, bold=True)
        self.bg = self._make_bg()
        self.trail = []

    def _make_bg(self):
        surf = pygame.Surface((W, H))
        for yy in range(H):
            t = yy / H
            c = [int(BG_TOP[i] + (BG_BOT[i] - BG_TOP[i]) * t) for i in range(3)]
            pygame.draw.line(surf, c, (0, yy), (W, yy))
        # soleil rétro
        cx, cy, r = W // 2, GROUND_PX - 20, 120
        for i in range(r, 0, -1):
            t = i / r
            col = (255, int(80 + 140 * (1 - t)), int(120 * t + 40))
            pygame.draw.circle(surf, col, (cx, cy), i)
        for k in range(6):
            y = cy - 10 + k * 14
            pygame.draw.rect(surf, BG_BOT, (cx - r, y, 2 * r, 4 + k))
        return surf

    def to_screen(self, x, y, cam_x):
        return (int((x - cam_x) * UNIT), int(GROUND_PX - y * UNIT))

    def draw(self, game, info_lines=(), overlay=None, extra=None):
        s = game.state
        cam_x = s.x - CAM_OFFSET
        scr = self.screen
        scr.blit(self.bg, (0, 0))

        # sol + grille en perspective qui défile
        pygame.draw.rect(scr, GROUND, (0, GROUND_PX, W, H - GROUND_PX))
        off = (cam_x * UNIT) % UNIT
        for i in range(-1, W // UNIT + 2):
            gx = i * UNIT - off
            pygame.draw.line(scr, (90, 20, 90), (gx, GROUND_PX), (W / 2 + (gx - W / 2) * 3, H), 1)
        for j in range(1, 6):
            gy = GROUND_PX + (j ** 1.6) * 6
            pygame.draw.line(scr, (90, 20, 90), (0, gy), (W, gy), 1)
        pygame.draw.line(scr, GRID, (0, GROUND_PX), (W, GROUND_PX), 3)

        # obstacles
        for o in game.obstacles:
            if o.right < cam_x - 1 or o.x > cam_x + W / UNIT + 1:
                continue
            x0, y0 = self.to_screen(o.x, o.top, cam_x)
            wpx, hpx = int(o.w * UNIT), int(o.h * UNIT)
            if o.kind == PIT:
                pygame.draw.rect(scr, BG_TOP, (x0, GROUND_PX - 1, wpx, H - GROUND_PX + 1))
                pygame.draw.line(scr, NEON_PINK, (x0, GROUND_PX), (x0, H), 2)
                pygame.draw.line(scr, NEON_PINK, (x0 + wpx, GROUND_PX), (x0 + wpx, H), 2)
            elif o.kind == BLOCK:
                pygame.draw.rect(scr, BLOCK_FILL, (x0, y0, wpx, hpx))
                pygame.draw.rect(scr, BLOCK_EDGE, (x0, y0, wpx, hpx), 2)
                edge = y0 + hpx if o.y >= CEIL else y0      # plafond : on court dessous
                pygame.draw.line(scr, NEON_CYAN, (x0, edge), (x0 + wpx, edge), 3)
            elif o.kind == SPIKE:
                if o.value:      # pic suspendu au plafond, pointe en bas
                    pts = [(x0 + 2, y0), (x0 + wpx // 2, y0 + hpx - 2), (x0 + wpx - 2, y0)]
                else:
                    base_y = y0 + hpx
                    pts = [(x0 + 2, base_y), (x0 + wpx // 2, y0 + 2), (x0 + wpx - 2, base_y)]
                pygame.draw.polygon(scr, (60, 0, 30), pts)
                pygame.draw.polygon(scr, NEON_PINK, pts, 3)
            elif o.kind == PAD:
                pad = pygame.Rect(x0 + 2, GROUND_PX - 10, wpx - 4, 14)
                pygame.draw.ellipse(scr, NEON_YELLOW, pad)
                pygame.draw.ellipse(scr, (255, 255, 200), pad, 2)
                for k in range(3):          # petites flèches vers le haut
                    ay = GROUND_PX - 18 - k * 9 - (pygame.time.get_ticks() // 60) % 9
                    pygame.draw.lines(scr, NEON_YELLOW, False,
                                      [(x0 + wpx // 2 - 6, ay + 5), (x0 + wpx // 2, ay), (x0 + wpx // 2 + 6, ay + 5)], 2)
            elif o.kind in (GRAV, SPEEDP):
                self._draw_portal(scr, o, x0, cam_x)

        # traînée + joueur
        px, py = self.to_screen(s.x, s.y + PLAYER_SIZE, cam_x)
        size = int(PLAYER_SIZE * UNIT)
        self.trail.append((s.x, s.y))
        self.trail = self.trail[-14:]
        for i, (tx, ty) in enumerate(self.trail[:-1]):
            sx, sy = self.to_screen(tx + 0.5, ty + 0.5, cam_x)
            r = max(1, int(i * 0.7))
            pygame.draw.circle(scr, (40, 140 + i * 7, 200), (sx, sy), r)
        self._draw_player(px + size // 2, py + size // 2, size, s.rotation, s.dead)

        # barre de progression
        pygame.draw.rect(scr, (60, 30, 80), (W // 4, 14, W // 2, 10), border_radius=5)
        pygame.draw.rect(scr, NEON_CYAN, (W // 4, 14, int(W // 2 * game.progress), 10), border_radius=5)
        pct = self.font.render(f"{int(game.progress * 100)}%", True, (230, 230, 255))
        scr.blit(pct, (W * 3 // 4 + 10, 8))

        if extra is not None:          # dessins en plus (ex. explications de l'IA)
            extra(scr, cam_x, self)

        for i, line in enumerate(info_lines):
            scr.blit(self.font.render(line, True, (230, 230, 255)), (12, 36 + i * 24))
        if overlay:
            txt = self.big.render(overlay, True, NEON_YELLOW)
            scr.blit(txt, txt.get_rect(center=(W // 2, H // 2 - 60)))
        pygame.display.flip()

    def _draw_portal(self, scr, o, x0, cam_x):
        if o.kind == GRAV:
            col = (190, 90, 255) if o.value < 0 else (90, 255, 160)
            label = "^^" if o.value < 0 else "vv"
        else:
            col = (255, 140, 40) if o.value > SPEED else (80, 160, 255) if o.value < SPEED else (200, 200, 200)
            label = ">>>" if o.value > SPEED else ">" if o.value < SPEED else ">>"
        top = int(GROUND_PX - CEIL * UNIT)
        glow = pygame.Surface((26, GROUND_PX - top), pygame.SRCALPHA)
        glow.fill((*col, 55))
        scr.blit(glow, (x0 - 13, top))
        pygame.draw.line(scr, col, (x0, top), (x0, GROUND_PX), 4)
        t = self.font.render(label, True, col)
        scr.blit(t, t.get_rect(center=(x0, GROUND_PX - 3 * UNIT)))

    def _draw_player(self, cx, cy, size, rot, dead):
        """Cube original : coque cyan, cœur losange jaune qui pulse."""
        surf = pygame.Surface((size, size), pygame.SRCALPHA)
        body = (200, 60, 60) if dead else NEON_CYAN
        pygame.draw.rect(surf, (10, 30, 50), (0, 0, size, size), border_radius=6)
        pygame.draw.rect(surf, body, (0, 0, size, size), 3, border_radius=6)
        pulse = 0.5 + 0.15 * math.sin(pygame.time.get_ticks() / 120)
        r = size * pulse / 2
        c = size / 2
        diamond = [(c, c - r), (c + r, c), (c, c + r), (c - r, c)]
        pygame.draw.polygon(surf, NEON_YELLOW, diamond)
        rotated = pygame.transform.rotate(surf, -rot)
        self.screen.blit(rotated, rotated.get_rect(center=(cx, cy)))

    def tick(self, fps=60):
        self.clock.tick(fps)
