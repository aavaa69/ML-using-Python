"""
hud.py — In-race HUD overlay: leaderboard, status bar, and car inspector.
"""

import math
import time as time_mod
import pygame
import numpy as np
from ui import (draw_glass_panel, draw_rounded_rect, draw_glow,
                FONT_SM, FONT_MD, FONT_LG, FONT_XL)
from evolution import compute_fitness


class HUD:
    """Heads-up display rendered on top of the race."""

    def __init__(self, config):
        self.config = config
        self.selected_car = None

    def draw(self, surface, race_mgr, cars):
        """Render all HUD elements."""
        self._draw_top_bar(surface, race_mgr)
        self._draw_leaderboard(surface, race_mgr)

        if race_mgr.elimination_message:
            self._draw_elimination_banner(surface, race_mgr.elimination_message)

        if race_mgr.state == race_mgr.COUNTDOWN:
            self._draw_countdown(surface, race_mgr.countdown_remaining)

        # Elimination timer warning overlay (≤5s remaining)
        if race_mgr.state == race_mgr.RACING and race_mgr.time_remaining <= 5.0:
            self._draw_elim_countdown_overlay(surface, race_mgr.time_remaining)

        if race_mgr.state == race_mgr.FINISHED:
            self._draw_victory(surface, race_mgr.winner)

        if self.selected_car and self.selected_car.alive:
            self._draw_car_inspector(surface, self.selected_car)

    def handle_click(self, pos, cars):
        """Check if user clicked a car."""
        for car in cars:
            if car.alive and car.contains_point(pos[0], pos[1]):
                self.selected_car = car if self.selected_car != car else None
                return
        self.selected_car = None

    # ── top bar ──

    def _draw_top_bar(self, surface, race_mgr):
        sw = surface.get_width()
        draw_glass_panel(surface, (10, 10, sw - 20, 52), alpha=150)

        y = 16

        # Cars remaining
        txt = FONT_MD.render(f"Cars: {race_mgr.num_alive}", True, (0, 220, 255))
        surface.blit(txt, (24, y))

        # Leader laps
        txt2 = FONT_MD.render(f"Lap: {race_mgr.leader_laps}", True, (240, 240, 255))
        surface.blit(txt2, (150, y))

        # Generation
        txt4 = FONT_MD.render(f"Gen: {race_mgr.generation}", True, (50, 220, 120))
        surface.blit(txt4, (270, y))

        # ── Elimination timer bar ──
        if race_mgr.state == race_mgr.RACING:
            bar_x = 400
            bar_w = 260
            bar_h = 16
            bar_y = y + 4

            # Background
            pygame.draw.rect(surface, (40, 40, 60),
                             (bar_x, bar_y, bar_w, bar_h), border_radius=4)

            # Fill — color transitions green → yellow → red
            frac = race_mgr.time_fraction
            fill_w = int(bar_w * frac)
            if frac > 0.5:
                r = int((1.0 - frac) * 2 * 255)
                g = 220
            else:
                r = 255
                g = int(frac * 2 * 220)
            bar_color = (r, g, 40)

            if fill_w > 0:
                pygame.draw.rect(surface, bar_color,
                                 (bar_x, bar_y, fill_w, bar_h), border_radius=4)

            # Border
            pygame.draw.rect(surface, (120, 120, 140),
                             (bar_x, bar_y, bar_w, bar_h), 1, border_radius=4)

            # Timer text
            secs = race_mgr.time_remaining
            time_color = (255, 70, 70) if secs <= 5 else (220, 220, 240)
            txt_timer = FONT_SM.render(f"Elim: {secs:.0f}s", True, time_color)
            surface.blit(txt_timer, (bar_x + bar_w + 10, y + 2))

        # Laps until lap-based elimination
        if race_mgr.state == race_mgr.RACING:
            laps_until = race_mgr.next_elimination_lap - race_mgr.leader_laps
            if laps_until > 0:
                txt3 = FONT_SM.render(f"Lap elim: {laps_until}", True, (180, 140, 170))
                surface.blit(txt3, (sw - 200, y + 2))

        # Mode
        mode_str = "Last Man" if self.config.RACE_MODE == "last_man" else "Endless"
        txt5 = FONT_SM.render(mode_str, True, (140, 140, 170))
        surface.blit(txt5, (sw - txt5.get_width() - 20, y + 2))

    # ── leaderboard ──

    def _draw_leaderboard(self, surface, race_mgr):
        standings = race_mgr.get_standings()
        panel_h = min(len(standings) * 26 + 36, 320)
        sw = surface.get_width()
        px = sw - 220
        draw_glass_panel(surface, (px, 72, 210, panel_h), alpha=120,
                         accent=(100, 200, 255, 30))

        title = FONT_SM.render("LEADERBOARD", True, (0, 200, 255))
        surface.blit(title, (px + 10, 78))

        for i, (car, fit) in enumerate(standings[:10]):
            y = 100 + i * 26
            # Color dot
            pygame.draw.circle(surface, car.color, (px + 16, y + 8), 5)
            # Name
            name_txt = FONT_SM.render(car.name, True, (220, 220, 240))
            surface.blit(name_txt, (px + 28, y))
            # Fitness
            fit_txt = FONT_SM.render(f"{fit:.0f}", True, (140, 140, 170))
            surface.blit(fit_txt, (px + 160, y))

    # ── elimination banner (pulsing) ──

    def _draw_elimination_banner(self, surface, message):
        sw, sh = surface.get_size()
        pulse = 0.5 + 0.5 * math.sin(time_mod.time() * 8.0)
        alpha = int(180 + pulse * 60)
        banner_w = 640
        banner_h = 70

        # Pulsing red glow background
        banner_surf = pygame.Surface((banner_w, banner_h), pygame.SRCALPHA)
        glow_alpha = int(40 + pulse * 40)
        pygame.draw.rect(banner_surf, (255, 30, 30, glow_alpha),
                         (0, 0, banner_w, banner_h), border_radius=12)
        draw_glass_panel(banner_surf, (2, 2, banner_w - 4, banner_h - 4),
                         alpha=alpha, accent=(255, 50, 50, 100))

        # Warning icon
        icon_txt = FONT_LG.render("⚠", True, (255, 80, 80))
        banner_surf.blit(icon_txt, (16, banner_h // 2 - icon_txt.get_height() // 2))

        # Message text
        txt = FONT_MD.render(message, True, (255, 120, 120))
        banner_surf.blit(txt, (50, banner_h // 2 - txt.get_height() // 2))

        surface.blit(banner_surf,
                     (sw // 2 - banner_w // 2, sh // 2 - banner_h // 2))

    # ── elimination countdown overlay (≤5s) ──

    def _draw_elim_countdown_overlay(self, surface, remaining):
        sw, sh = surface.get_size()
        num = max(1, int(math.ceil(remaining)))

        # Semi-transparent red vignette
        pulse = 0.5 + 0.5 * math.sin(time_mod.time() * 6.0)
        overlay = pygame.Surface((sw, sh), pygame.SRCALPHA)
        border_alpha = int(20 + pulse * 30)
        overlay.fill((255, 0, 0, border_alpha))
        # Clear centre (vignette effect)
        inner = pygame.Surface((sw - 100, sh - 100), pygame.SRCALPHA)
        inner.fill((0, 0, 0, 0))
        overlay.blit(inner, (50, 50))
        surface.blit(overlay, (0, 0))

        # Large countdown number
        big_font = pygame.font.SysFont("Arial", 80, bold=True)
        txt = big_font.render(str(num), True, (255, 60, 60))
        txt.set_alpha(int(100 + pulse * 80))
        surface.blit(txt, (sw // 2 - txt.get_width() // 2,
                           sh // 2 + 60))

    # ── countdown ──

    def _draw_countdown(self, surface, remaining):
        sw, sh = surface.get_size()
        num = max(1, int(math.ceil(remaining)))
        txt = FONT_XL.render(str(num), True, (255, 255, 255))
        surface.blit(txt, (sw // 2 - txt.get_width() // 2,
                           sh // 2 - txt.get_height() // 2))

    # ── victory screen ──

    def _draw_victory(self, surface, winner):
        sw, sh = surface.get_size()
        overlay = pygame.Surface((sw, sh), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 120))
        surface.blit(overlay, (0, 0))

        draw_glass_panel(surface, (sw // 2 - 250, sh // 2 - 100, 500, 200),
                         alpha=200, accent=(0, 220, 180, 100))

        title = FONT_XL.render("RACE OVER", True, (0, 220, 180))
        surface.blit(title, (sw // 2 - title.get_width() // 2, sh // 2 - 80))

        if winner:
            wtxt = FONT_LG.render(f"Winner: {winner.name}", True, winner.color)
            surface.blit(wtxt, (sw // 2 - wtxt.get_width() // 2, sh // 2 - 20))

            fit = compute_fitness(winner, self.config)
            ftxt = FONT_MD.render(f"Fitness: {fit:.0f}  |  Laps: {winner.laps}",
                                  True, (200, 200, 220))
            surface.blit(ftxt, (sw // 2 - ftxt.get_width() // 2, sh // 2 + 20))

        hint = FONT_SM.render("Press ESC to return to menu", True, (140, 140, 170))
        surface.blit(hint, (sw // 2 - hint.get_width() // 2, sh // 2 + 65))

    # ── car inspector ──

    def _draw_car_inspector(self, surface, car):
        sw = surface.get_width()
        panel_w, panel_h = 340, 380
        px = 10
        py = 64

        draw_glass_panel(surface, (px, py, panel_w, panel_h), alpha=150,
                         accent=(*car.color, 60))

        y = py + 10

        # Header
        pygame.draw.circle(surface, car.color, (px + 18, y + 8), 7)
        header = FONT_LG.render(car.name, True, car.color)
        surface.blit(header, (px + 32, y - 4))
        y += 30

        # Info
        info_lines = [
            f"Generation: {car.generation}",
            f"Laps: {car.laps}  |  Checkpoints: {car.checkpoints_passed}",
            f"Speed: {car.speed:.1f}  |  Wall Hits: {car.wall_hits}",
            f"Wrong Way: {car.wrong_way_frames}  |  Idle: {car.idle_frames}",
            f"Fitness: {compute_fitness(car, self.config):.0f}",
        ]
        for line in info_lines:
            txt = FONT_SM.render(line, True, (200, 200, 220))
            surface.blit(txt, (px + 14, y))
            y += 20

        y += 5

        # Neural network visualization
        self._draw_nn_graph(surface, car, px + 14, y, panel_w - 28, 160)
        y += 170

        # Bias values
        if car.brain:
            weights = car.brain.get_weights()
            bias_text = "Biases: "
            for i in range(1, len(weights), 2):  # bias arrays
                b = weights[i]
                bias_text += f"[{np.mean(b):.2f}] "
            bt = FONT_SM.render(bias_text[:50], True, (140, 140, 170))
            surface.blit(bt, (px + 14, y))

    def _draw_nn_graph(self, surface, car, x, y, w, h):
        """Draw a simple neural network graph with colored connections."""
        if car.brain is None:
            return

        weights_list = car.brain.get_weights()
        # Determine layer sizes from weight shapes
        layer_sizes = []
        for i in range(0, len(weights_list), 2):
            w_arr = weights_list[i]
            if not layer_sizes:
                layer_sizes.append(w_arr.shape[0])
            layer_sizes.append(w_arr.shape[1] if w_arr.ndim == 2 else w_arr.shape[0])

        num_layers = len(layer_sizes)
        if num_layers < 2:
            return

        # Compute node positions
        nodes = []   # list of list of (nx, ny)
        layer_spacing = w / max(num_layers - 1, 1)
        max_nodes_vis = 10  # limit for readability

        for li, size in enumerate(layer_sizes):
            display_size = min(size, max_nodes_vis)
            layer_x = x + li * layer_spacing
            layer_nodes = []
            node_spacing = h / max(display_size + 1, 2)
            for ni in range(display_size):
                ny_pos = y + (ni + 1) * node_spacing
                layer_nodes.append((int(layer_x), int(ny_pos)))
            nodes.append(layer_nodes)

        # Draw connections (weight-colored)
        for li in range(num_layers - 1):
            w_idx = li * 2
            if w_idx >= len(weights_list):
                break
            w_arr = weights_list[w_idx]
            for ni, (nx1, ny1) in enumerate(nodes[li]):
                for nj, (nx2, ny2) in enumerate(nodes[li + 1]):
                    if ni < w_arr.shape[0] and nj < (w_arr.shape[1] if w_arr.ndim == 2 else 1):
                        val = w_arr[ni, nj] if w_arr.ndim == 2 else w_arr[ni]
                        # Color: green positive, red negative
                        intensity = min(abs(val) * 80, 200)
                        if val > 0:
                            col = (0, int(intensity), 0, 80)
                        else:
                            col = (int(intensity), 0, 0, 80)

                        line_surf = pygame.Surface((abs(nx2-nx1)+2, abs(ny2-ny1)+2),
                                                    pygame.SRCALPHA)
                        start = (0 if nx1 < nx2 else abs(nx2-nx1),
                                 0 if ny1 < ny2 else abs(ny2-ny1))
                        end = (abs(nx2-nx1) if nx1 < nx2 else 0,
                               abs(ny2-ny1) if ny1 < ny2 else 0)
                        pygame.draw.line(line_surf, col, start, end, 1)
                        surface.blit(line_surf,
                                     (min(nx1, nx2), min(ny1, ny2)))

        # Draw nodes
        for li, layer in enumerate(nodes):
            for ni, (nx, ny) in enumerate(layer):
                # Fill with input/output value if available
                val = 0.0
                if li == 0 and car.last_inputs is not None and ni < len(car.last_inputs):
                    val = car.last_inputs[ni]
                elif li == len(nodes) - 1 and car.last_outputs is not None and ni < len(car.last_outputs):
                    val = car.last_outputs[ni]

                brightness = int(min(abs(val), 1.0) * 200) + 55
                col = (brightness, brightness, brightness)
                pygame.draw.circle(surface, col, (nx, ny), 5)
                pygame.draw.circle(surface, (100, 200, 255), (nx, ny), 5, 1)

        # Labels for input/output
        input_labels = ["ray" if i < self.config.NUM_RAYS else ["spd", "ang", "dst"][i - self.config.NUM_RAYS]
                        for i in range(min(layer_sizes[0], max_nodes_vis))]
        output_labels = ["acc", "brk", "str"]

        for ni, (nx, ny) in enumerate(nodes[0]):
            if ni < len(input_labels):
                lbl = FONT_SM.render(input_labels[ni], True, (100, 100, 130))
                surface.blit(lbl, (nx - lbl.get_width() - 6, ny - 7))

        for ni, (nx, ny) in enumerate(nodes[-1]):
            if ni < len(output_labels):
                lbl = FONT_SM.render(output_labels[ni], True, (100, 100, 130))
                surface.blit(lbl, (nx + 8, ny - 7))
