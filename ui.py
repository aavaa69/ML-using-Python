"""
ui.py — Glassmorphism-style UI components for Pygame.
Semi-transparent panels, rounded rects, animated buttons, sliders, dropdowns.
"""

import pygame
import math
import time

pygame.font.init()

# ─── Fonts ────────────────────────────────────────────────────────────────────

def get_font(size, bold=False):
    """Get a clean sans-serif font."""
    try:
        return pygame.font.SysFont("Segoe UI", size, bold=bold)
    except Exception:
        return pygame.font.SysFont("Arial", size, bold=bold)

FONT_SM = get_font(14)
FONT_MD = get_font(18)
FONT_LG = get_font(24, bold=True)
FONT_XL = get_font(36, bold=True)
FONT_TITLE = get_font(52, bold=True)


# ─── Drawing helpers ──────────────────────────────────────────────────────────

def draw_rounded_rect(surface, rect, color, radius=12, border=0, border_color=None):
    """Draw a rounded rectangle with optional border."""
    r = pygame.Rect(rect)
    shape_surf = pygame.Surface((r.width, r.height), pygame.SRCALPHA)

    if len(color) == 4:
        pygame.draw.rect(shape_surf, color, (0, 0, r.width, r.height),
                         border_radius=radius)
    else:
        pygame.draw.rect(shape_surf, (*color, 255), (0, 0, r.width, r.height),
                         border_radius=radius)

    if border > 0 and border_color:
        bc = border_color if len(border_color) == 4 else (*border_color, 255)
        pygame.draw.rect(shape_surf, bc, (0, 0, r.width, r.height),
                         width=border, border_radius=radius)

    surface.blit(shape_surf, r.topleft)


def draw_glass_panel(surface, rect, alpha=140, accent=None):
    """Draw a frosted-glass panel with subtle gradient."""
    r = pygame.Rect(rect)
    panel = pygame.Surface((r.width, r.height), pygame.SRCALPHA)

    # Base fill
    pygame.draw.rect(panel, (25, 25, 45, alpha), (0, 0, r.width, r.height),
                     border_radius=16)

    # Top edge highlight
    highlight = pygame.Surface((r.width, 2), pygame.SRCALPHA)
    highlight.fill((255, 255, 255, 30))
    panel.blit(highlight, (0, 0))

    # Border glow
    border_col = accent if accent else (100, 200, 255, 40)
    pygame.draw.rect(panel, border_col, (0, 0, r.width, r.height),
                     width=1, border_radius=16)

    surface.blit(panel, r.topleft)


def draw_glow(surface, pos, radius, color, intensity=80):
    """Draw a soft circular glow."""
    glow = pygame.Surface((radius * 4, radius * 4), pygame.SRCALPHA)
    for i in range(radius, 0, -2):
        a = int(intensity * (i / radius) ** 2)
        c = (*color[:3], min(a, 255))
        pygame.draw.circle(glow, c, (radius * 2, radius * 2), i)
    surface.blit(glow, (pos[0] - radius * 2, pos[1] - radius * 2))


# ─── UI Components ───────────────────────────────────────────────────────────

class Button:
    """Animated glass button with hover/click effects."""

    def __init__(self, x, y, w, h, text, accent=(0, 200, 255), font=None):
        self.rect = pygame.Rect(x, y, w, h)
        self.text = text
        self.accent = accent
        self.font = font or FONT_MD
        self.hovered = False
        self.pressed = False
        self._hover_anim = 0.0

    def update(self, mouse_pos, mouse_pressed):
        self.hovered = self.rect.collidepoint(mouse_pos)
        self.pressed = self.hovered and mouse_pressed

        target = 1.0 if self.hovered else 0.0
        self._hover_anim += (target - self._hover_anim) * 0.15

    def draw(self, surface):
        # Background
        alpha = int(120 + 40 * self._hover_anim)
        r, g, b = self.accent
        bg = (r // 4, g // 4, b // 4, alpha)
        draw_rounded_rect(surface, self.rect, bg, radius=12)

        # Border
        ba = int(100 + 155 * self._hover_anim)
        border_col = (*self.accent, ba)
        draw_rounded_rect(surface, self.rect, (0, 0, 0, 0), radius=12,
                          border=2, border_color=border_col)

        # Glow on hover
        if self._hover_anim > 0.1:
            center = self.rect.center
            draw_glow(surface, center, 40, self.accent,
                      intensity=int(40 * self._hover_anim))

        # Text
        color = (255, 255, 255) if self.hovered else (200, 200, 220)
        txt = self.font.render(self.text, True, color)
        surface.blit(txt, (self.rect.centerx - txt.get_width() // 2,
                           self.rect.centery - txt.get_height() // 2))

    def clicked(self, events):
        for e in events:
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                if self.rect.collidepoint(e.pos):
                    return True
        return False


class Slider:
    """Horizontal slider with label and value display."""

    def __init__(self, x, y, w, label, min_val, max_val, value, step=1,
                 fmt="{:.1f}", accent=(0, 200, 255)):
        self.x, self.y, self.w = x, y, w
        self.label = label
        self.min_val = min_val
        self.max_val = max_val
        self.value = value
        self.step = step
        self.fmt = fmt
        self.accent = accent
        self.dragging = False
        self.h = 50

    @property
    def rect(self):
        return pygame.Rect(self.x, self.y, self.w, self.h)

    def _knob_x(self):
        frac = (self.value - self.min_val) / max(self.max_val - self.min_val, 1e-9)
        return self.x + 10 + frac * (self.w - 20)

    def handle_event(self, event):
        track_y = self.y + 35
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            kx = self._knob_x()
            if abs(event.pos[0] - kx) < 14 and abs(event.pos[1] - track_y) < 14:
                self.dragging = True
        elif event.type == pygame.MOUSEBUTTONUP:
            self.dragging = False
        elif event.type == pygame.MOUSEMOTION and self.dragging:
            frac = (event.pos[0] - self.x - 10) / max(self.w - 20, 1)
            frac = max(0, min(1, frac))
            raw = self.min_val + frac * (self.max_val - self.min_val)
            self.value = round(raw / self.step) * self.step
            self.value = max(self.min_val, min(self.max_val, self.value))

    def draw(self, surface):
        # Label
        lbl = FONT_SM.render(self.label, True, (200, 200, 220))
        surface.blit(lbl, (self.x, self.y))

        # Value
        val_str = self.fmt.format(self.value)
        val_surf = FONT_SM.render(val_str, True, self.accent)
        surface.blit(val_surf, (self.x + self.w - val_surf.get_width(), self.y))

        # Track
        track_y = self.y + 35
        pygame.draw.line(surface, (60, 60, 80),
                         (self.x + 10, track_y), (self.x + self.w - 10, track_y), 3)

        # Filled portion
        kx = self._knob_x()
        pygame.draw.line(surface, self.accent,
                         (self.x + 10, track_y), (int(kx), track_y), 3)

        # Knob
        pygame.draw.circle(surface, self.accent, (int(kx), track_y), 8)
        pygame.draw.circle(surface, (255, 255, 255), (int(kx), track_y), 4)


class Toggle:
    """Two-option toggle switch."""

    def __init__(self, x, y, w, label, options, selected=0, accent=(0, 200, 255)):
        self.x, self.y, self.w = x, y, w
        self.label = label
        self.options = options
        self.selected = selected
        self.accent = accent
        self.h = 50

    @property
    def rect(self):
        return pygame.Rect(self.x, self.y, self.w, self.h)

    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            oy = self.y + 25
            btn_w = (self.w - 10) // len(self.options)
            for i in range(len(self.options)):
                bx = self.x + 5 + i * btn_w
                r = pygame.Rect(bx, oy, btn_w, 22)
                if r.collidepoint(event.pos):
                    self.selected = i

    def draw(self, surface):
        # Label
        lbl = FONT_SM.render(self.label, True, (200, 200, 220))
        surface.blit(lbl, (self.x, self.y))

        oy = self.y + 25
        btn_w = (self.w - 10) // len(self.options)
        for i, opt in enumerate(self.options):
            bx = self.x + 5 + i * btn_w
            r = pygame.Rect(bx, oy, btn_w, 22)
            if i == self.selected:
                draw_rounded_rect(surface, r, (*self.accent, 180), radius=6)
                txt_col = (255, 255, 255)
            else:
                draw_rounded_rect(surface, r, (50, 50, 70, 120), radius=6)
                txt_col = (160, 160, 180)
            txt = FONT_SM.render(opt, True, txt_col)
            surface.blit(txt, (r.centerx - txt.get_width() // 2,
                               r.centery - txt.get_height() // 2))


class BackendSelector:
    """Three-option selector for AI backend with availability display."""

    def __init__(self, x, y, w, backends_available, accent=(0, 200, 255)):
        self.x, self.y, self.w = x, y, w
        self.backends = ["scratch", "pytorch", "tensorflow"]
        self.labels = ["Scratch (NumPy)", "PyTorch", "TensorFlow"]
        self.available = backends_available   # dict name → bool
        self.selected = 0
        self.accent = accent
        self.h = 50

    @property
    def value(self):
        return self.backends[self.selected]

    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            oy = self.y + 25
            btn_w = (self.w - 10) // 3
            for i in range(3):
                if not self.available.get(self.backends[i], False):
                    continue
                bx = self.x + 5 + i * btn_w
                r = pygame.Rect(bx, oy, btn_w, 22)
                if r.collidepoint(event.pos):
                    self.selected = i

    def draw(self, surface):
        lbl = FONT_SM.render("AI Backend", True, (200, 200, 220))
        surface.blit(lbl, (self.x, self.y))

        oy = self.y + 25
        btn_w = (self.w - 10) // 3
        for i, name in enumerate(self.labels):
            bx = self.x + 5 + i * btn_w
            r = pygame.Rect(bx, oy, btn_w, 22)
            avail = self.available.get(self.backends[i], False)

            if i == self.selected:
                draw_rounded_rect(surface, r, (*self.accent, 180), radius=6)
                txt_col = (255, 255, 255)
            elif avail:
                draw_rounded_rect(surface, r, (50, 50, 70, 120), radius=6)
                txt_col = (160, 160, 180)
            else:
                draw_rounded_rect(surface, r, (40, 40, 50, 80), radius=6)
                txt_col = (80, 80, 90)

            txt = FONT_SM.render(name, True, txt_col)
            surface.blit(txt, (r.centerx - txt.get_width() // 2,
                               r.centery - txt.get_height() // 2))


def draw_title_gradient(surface, text, x, y, font=None):
    """Draw text with an animated gradient shimmer."""
    font = font or FONT_TITLE
    t = time.time()

    # Render text to get size
    base = font.render(text, True, (255, 255, 255))
    w, h = base.get_size()

    # Create gradient strip
    grad = pygame.Surface((w, h), pygame.SRCALPHA)
    for col in range(w):
        phase = (col / w * 2 * math.pi) + t * 2
        r = int(128 + 127 * math.sin(phase))
        g = int(128 + 127 * math.sin(phase + 2.1))
        b = int(128 + 127 * math.sin(phase + 4.2))
        pygame.draw.line(grad, (r, g, b, 255), (col, 0), (col, h))

    # Apply text as mask
    grad.blit(base, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
    surface.blit(grad, (x - w // 2, y))
