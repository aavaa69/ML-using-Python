"""
menu.py — Full-screen start menu with glassmorphism styling.
Lets user configure all race parameters before starting.
"""

import pygame
import sys
from config import SimConfig, COLORS
from ui import (Button, Slider, Toggle, BackendSelector,
                draw_glass_panel, draw_title_gradient, FONT_SM, FONT_MD, FONT_LG)
from ai import available_backends


class StartMenu:
    """Interactive start menu — returns a configured SimConfig."""

    def __init__(self, screen):
        self.screen = screen
        self.sw = screen.get_width()
        self.sh = screen.get_height()
        self.config = SimConfig()
        self.running = True
        self.start_pressed = False

        backends = available_backends()

        # ── Layout ──
        col_x = self.sw // 2 - 260
        col_w = 520
        y = 130

        self.sliders = []
        self.toggles = []

        # Race mode
        self.mode_toggle = Toggle(col_x, y, col_w, "Race Mode",
                                  ["Last Man Standing", "Endless Evolution"],
                                  selected=0, accent=(0, 200, 255))
        y += 60

        # Vision mode
        self.vision_toggle = Toggle(col_x, y, col_w, "Vision Mode",
                                    ["Ray-Cast", "Pixel Grid"],
                                    selected=0, accent=(220, 50, 220))
        y += 60

        # Backend
        self.backend_sel = BackendSelector(col_x, y, col_w, backends)
        y += 60

        # Threading toggle
        self.thread_toggle = Toggle(col_x, y, col_w, "Multi-Threading",
                                    ["Off", "On"], selected=0,
                                    accent=(50, 220, 120))
        y += 60

        # Graphics quality toggle
        self.gfx_toggle = Toggle(col_x, y, col_w, "Graphics Quality",
                                 ["High", "Low"], selected=0,
                                 accent=(255, 180, 50))
        y += 60

        # Sliders
        slider_defs = [
            ("Number of Cars",     2, 20,   10,  1,  "{:.0f}"),
            ("Max Speed",          2, 20,   8.0, 0.5, "{:.1f}"),

            ("Laps per Elim.",     1, 10,   3,   1,   "{:.0f}"),
            ("Cars Elim./Round",   1, 5,    1,   1,   "{:.0f}"),
            ("Elim Timer (sec)",   10, 120, 30,  5,   "{:.0f}"),
            ("Mutation Rate",      0, 0.5,  0.15, 0.01, "{:.2f}"),
            ("Mutation Strength",  0, 1.0,  0.3,  0.05, "{:.2f}"),
            ("Sensor Rays",        3, 15,   7,    1,   "{:.0f}"),
            ("Track Complexity",   1, 3,    2,    1,   "{:.0f}"),
            ("Push Force",         0, 5.0,  2.0,  0.5, "{:.1f}"),
            ("Top N Brains",       1, 10,   4,    1,   "{:.0f}"),
        ]
        for label, mn, mx, val, step, fmt in slider_defs:
            s = Slider(col_x, y, col_w, label, mn, mx, val, step, fmt)
            self.sliders.append(s)
            y += 55

        # ── Fitness weight sliders ──
        self.fitness_label_y = y
        y += 30  # space for label
        fitness_defs = [
            ("Checkpoint Reward",   0, 5000,  1000,  100, "{:.0f}"),
            ("Lap Reward",          0, 5000,  1000,  100, "{:.0f}"),
            ("Wall Hit Penalty",    0, 100,   0,     1,   "{:.0f}"),
            ("Idle Penalty",        0, 10,    0.5,   0.1, "{:.1f}"),
            ("Wrong Way Penalty",   0, 50,    5.0,   0.5, "{:.1f}"),
        ]
        self.fitness_sliders = []
        for label, mn, mx, val, step, fmt in fitness_defs:
            s = Slider(col_x, y, col_w, label, mn, mx, val, step, fmt)
            self.fitness_sliders.append(s)
            y += 55

        # Preset buttons
        self.btn_easy = Button(col_x, y + 10, 160, 36, "Easy",
                               accent=(50, 220, 120), font=FONT_SM)
        self.btn_normal = Button(col_x + 180, y + 10, 160, 36, "Normal",
                                 accent=(0, 200, 255), font=FONT_SM)
        self.btn_hard = Button(col_x + 360, y + 10, 160, 36, "Hardcore",
                               accent=(255, 70, 70), font=FONT_SM)
        y += 60

        # Start button
        self.btn_start = Button(self.sw // 2 - 120, y + 5, 240, 50,
                                "START RACE", accent=(0, 220, 180), font=FONT_LG)

        # Scrolling support
        self.scroll_y = 0
        self.max_scroll = max(0, y + 80 - self.sh)

    def _offset_event(self, e):
        """Return a copy of the event with mouse position adjusted for scroll."""
        if hasattr(e, 'pos'):
            # MOUSEBUTTONDOWN / MOUSEBUTTONUP / MOUSEMOTION
            new_pos = (e.pos[0], e.pos[1] + self.scroll_y)
            if e.type == pygame.MOUSEMOTION:
                return pygame.event.Event(e.type, pos=new_pos,
                                          rel=e.rel, buttons=e.buttons)
            else:
                return pygame.event.Event(e.type, pos=new_pos, button=e.button)
        return e

    def run(self) -> SimConfig:
        clock = pygame.time.Clock()

        while self.running:
            events = pygame.event.get()
            mouse = pygame.mouse.get_pos()
            # Adjust mouse for scroll so button hover/press checks match widget positions
            scroll_mouse = (mouse[0], mouse[1] + self.scroll_y)
            mouse_down = pygame.mouse.get_pressed()[0]

            # Build scroll-adjusted events for widgets
            adjusted_events = []
            for e in events:
                if e.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()
                if e.type == pygame.MOUSEWHEEL:
                    self.scroll_y = max(0, min(self.max_scroll,
                                               self.scroll_y - e.y * 30))

                adj = self._offset_event(e)
                adjusted_events.append(adj)

                # Pass scroll-adjusted events to widgets
                self.mode_toggle.handle_event(adj)
                self.vision_toggle.handle_event(adj)
                self.backend_sel.handle_event(adj)
                self.thread_toggle.handle_event(adj)
                self.gfx_toggle.handle_event(adj)
                for s in self.sliders:
                    s.handle_event(adj)
                for s in self.fitness_sliders:
                    s.handle_event(adj)

            # Button updates (use scroll-adjusted mouse)
            self.btn_easy.update(scroll_mouse, mouse_down)
            self.btn_normal.update(scroll_mouse, mouse_down)
            self.btn_hard.update(scroll_mouse, mouse_down)
            self.btn_start.update(scroll_mouse, mouse_down)

            # Presets (use scroll-adjusted events)
            if self.btn_easy.clicked(adjusted_events):
                self._apply_preset("easy")
            if self.btn_normal.clicked(adjusted_events):
                self._apply_preset("normal")
            if self.btn_hard.clicked(adjusted_events):
                self._apply_preset("hard")

            # Start
            if self.btn_start.clicked(adjusted_events):
                self._build_config()
                self.running = False
                return self.config

            # ── Render ──
            self.screen.fill(COLORS["bg_dark"])

            # Background particles
            self._draw_bg_particles()

            # Scroll offset
            oy = -self.scroll_y

            # Title
            draw_title_gradient(self.screen, "AI RACE SIMULATOR",
                                self.sw // 2, 30 + oy)
            subtitle = FONT_SM.render("Configure parameters and start the race",
                                      True, (140, 140, 170))
            self.screen.blit(subtitle, (self.sw // 2 - subtitle.get_width() // 2,
                                        88 + oy))

            # Main panel
            panel_rect = (self.sw // 2 - 290, 115 + oy,
                          580, self.btn_start.rect.bottom - 115 + 30)
            draw_glass_panel(self.screen, panel_rect, alpha=120)

            # Draw widgets (offset by scroll)
            # We temporarily shift widget y-positions for drawing
            self._draw_all(oy)

            pygame.display.flip()
            clock.tick(60)

        return self.config

    def _draw_all(self, oy):
        """Draw all widgets with vertical offset."""
        # Apply offset to widget drawing
        save_offset = pygame.Surface((0, 0))  # dummy

        # We'll draw onto a temporary surface with offset
        # Simpler: just adjust draw positions directly
        for widget in [self.mode_toggle, self.vision_toggle,
                       self.backend_sel, self.thread_toggle,
                       self.gfx_toggle]:
            orig_y = widget.y
            widget.y += oy
            widget.draw(self.screen)
            widget.y = orig_y

        for s in self.sliders:
            orig_y = s.y
            s.y += oy
            s.draw(self.screen)
            s.y = orig_y

        # Fitness section header
        label = FONT_SM.render("── Fitness Weights ──", True, (0, 200, 255))
        self.screen.blit(label, (self.screen.get_width() // 2 - label.get_width() // 2,
                                 self.fitness_label_y + oy))

        for s in self.fitness_sliders:
            orig_y = s.y
            s.y += oy
            s.draw(self.screen)
            s.y = orig_y

        for btn in [self.btn_easy, self.btn_normal, self.btn_hard, self.btn_start]:
            orig = btn.rect.y
            btn.rect.y += oy
            btn.draw(self.screen)
            btn.rect.y = orig

    def _draw_bg_particles(self):
        """Animated background particles for visual flair."""
        import math, time
        t = time.time()
        for i in range(30):
            px = (i * 137 + t * (10 + i % 5)) % self.sw
            py = (i * 97 + t * (5 + i % 3)) % self.sh
            alpha = int(40 + 30 * math.sin(t + i))
            size = 2 + (i % 3)
            surf = pygame.Surface((size * 2, size * 2), pygame.SRCALPHA)
            pygame.draw.circle(surf, (100, 200, 255, alpha), (size, size), size)
            self.screen.blit(surf, (int(px), int(py)))

    def _apply_preset(self, preset):
        if preset == "easy":
            vals = [6, 6.0, 5, 1, 60, 0.2, 0.4, 5, 1, 1.0, 4]
            fit_vals = [1000, 1000, 0, 0.5, 5.0]
        elif preset == "normal":
            vals = [10, 8.0, 3, 1, 30, 0.15, 0.3, 7, 2, 2.0, 4]
            fit_vals = [1000, 1000, 0, 0.5, 5.0]
        else:  # hard
            vals = [16, 12.0, 2, 2, 15, 0.1, 0.2, 9, 3, 3.5, 6]
            fit_vals = [1000, 1000, 5, 1.0, 10.0]
        for s, v in zip(self.sliders, vals):
            s.value = v
        for s, v in zip(self.fitness_sliders, fit_vals):
            s.value = v

    def _build_config(self):
        self.config.RACE_MODE = "last_man" if self.mode_toggle.selected == 0 else "endless"
        self.config.VISION_MODE = "raycast" if self.vision_toggle.selected == 0 else "pixel"
        self.config.AI_BACKEND = self.backend_sel.value
        self.config.MULTITHREADING = self.thread_toggle.selected == 1
        self.config.GRAPHICS_QUALITY = "high" if self.gfx_toggle.selected == 0 else "low"

        vals = [s.value for s in self.sliders]
        self.config.NUM_CARS = int(vals[0])
        self.config.MAX_SPEED = vals[1]
        self.config.LAPS_BETWEEN_ELIMINATION = int(vals[2])
        self.config.CARS_ELIMINATED_PER_ROUND = int(vals[3])
        self.config.ELIMINATION_TIMER = int(vals[4])
        self.config.MUTATION_RATE = vals[5]
        self.config.MUTATION_STRENGTH = vals[6]
        self.config.NUM_RAYS = int(vals[7])
        self.config.TRACK_COMPLEXITY = int(vals[8])
        self.config.PUSH_FORCE = vals[9]
        self.config.TOP_N_BRAINS = int(vals[10])

        # Fitness weights
        fvals = [s.value for s in self.fitness_sliders]
        self.config.FIT_W_CHECKPOINT = fvals[0]
        self.config.FIT_W_LAP = fvals[1]
        self.config.FIT_W_WALL = fvals[2]
        self.config.FIT_W_IDLE = fvals[3]
        self.config.FIT_W_WRONG_WAY = fvals[4]
