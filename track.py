"""
track.py — Procedural track generation, collision geometry, checkpoints,
ray-casting, and pixel-based vision sampling.
"""

import math
import numpy as np
import pygame

# ─── Catmull-Rom spline utilities ─────────────────────────────────────────────

def _catmull_rom(p0, p1, p2, p3, t):
    """Evaluate Catmull-Rom spline between p1 and p2 at parameter t ∈ [0,1]."""
    t2, t3 = t * t, t * t * t
    return 0.5 * (
        (2 * p1) +
        (-p0 + p2) * t +
        (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 +
        (-p0 + 3 * p1 - 3 * p2 + p3) * t3
    )


def _spline_points(controls, num_per_seg=20):
    """Generate smooth spline through control points (closed loop)."""
    n = len(controls)
    pts = []
    for i in range(n):
        p0 = np.array(controls[(i - 1) % n], dtype=float)
        p1 = np.array(controls[i], dtype=float)
        p2 = np.array(controls[(i + 1) % n], dtype=float)
        p3 = np.array(controls[(i + 2) % n], dtype=float)
        for t in np.linspace(0, 1, num_per_seg, endpoint=False):
            pts.append(_catmull_rom(p0, p1, p2, p3, t))
    return np.array(pts)


# ─── Track class ──────────────────────────────────────────────────────────────

class Track:
    """A closed-loop race track with inner/outer walls and checkpoints."""

    PRESETS = {
        1: "oval",
        2: "medium",
        3: "complex",
    }

    def __init__(self, config):
        self.config = config
        self.width = 80   # road half-width
        cx, cy = config.SCREEN_W // 2, config.SCREEN_H // 2

        controls = self._control_points(config.TRACK_COMPLEXITY, cx, cy)

        self.centre = _spline_points(controls, num_per_seg=30)
        self.num_pts = len(self.centre)

        # Build inner/outer boundaries
        self.inner = np.empty_like(self.centre)
        self.outer = np.empty_like(self.centre)
        for i in range(self.num_pts):
            nx, ny = self._normal(i)
            self.outer[i] = self.centre[i] + np.array([nx, ny]) * self.width
            self.inner[i] = self.centre[i] - np.array([nx, ny]) * self.width

        # Checkpoints — every 15 spline points
        step = max(1, self.num_pts // 20)
        self.checkpoints = list(range(0, self.num_pts, step))
        self.num_checkpoints = len(self.checkpoints)

        # Pre-render track surface
        self._surface = None

    # ── control point presets ──

    @staticmethod
    def _control_points(complexity, cx, cy):
        rx, ry = 420, 220
        if complexity == 1:
            # Simple oval
            n = 8
            return [(cx + rx * math.cos(2 * math.pi * i / n),
                     cy + ry * math.sin(2 * math.pi * i / n)) for i in range(n)]
        elif complexity == 2:
            return [
                (cx - 380, cy - 160),
                (cx - 200, cy - 220),
                (cx + 50,  cy - 180),
                (cx + 280, cy - 230),
                (cx + 420, cy - 100),
                (cx + 350, cy + 60),
                (cx + 150, cy + 100),
                (cx + 50,  cy + 200),
                (cx - 180, cy + 180),
                (cx - 400, cy + 60),
            ]
        else:
            return [
                (cx - 400, cy - 80),
                (cx - 280, cy - 240),
                (cx - 80,  cy - 200),
                (cx + 80,  cy - 280),
                (cx + 300, cy - 180),
                (cx + 440, cy - 50),
                (cx + 380, cy + 100),
                (cx + 200, cy + 220),
                (cx + 50,  cy + 120),
                (cx - 100, cy + 250),
                (cx - 300, cy + 180),
                (cx - 440, cy + 50),
            ]

    def _normal(self, idx):
        """Unit normal at spline point idx."""
        nxt = (idx + 1) % self.num_pts
        prv = (idx - 1) % self.num_pts
        dx = self.centre[nxt][0] - self.centre[prv][0]
        dy = self.centre[nxt][1] - self.centre[prv][1]
        length = math.hypot(dx, dy) + 1e-9
        return -dy / length, dx / length

    # ── geometry queries ──

    def point_on_track(self, x, y):
        """Return True if (x,y) is inside the track boundaries."""
        # Check against closest segment — fast approximate test
        idx = self._closest_centre_idx(x, y)
        nx, ny = self._normal(idx)
        cx, cy = self.centre[idx]
        # signed distance from centre-line along normal
        d = (x - cx) * nx + (y - cy) * ny
        return abs(d) < self.width

    def nearest_centreline_point(self, x, y):
        idx = self._closest_centre_idx(x, y)
        return self.centre[idx]

    def _closest_centre_idx(self, x, y):
        dists = (self.centre[:, 0] - x) ** 2 + (self.centre[:, 1] - y) ** 2
        return int(np.argmin(dists))

    def nearest_centre_index(self, x, y):
        """Find the index of the nearest centre-line point."""
        dists = (self.centre[:, 0] - x) ** 2 + (self.centre[:, 1] - y) ** 2
        return int(np.argmin(dists))

    def track_direction_at(self, x, y):
        """Return the forward track direction (degrees) at the nearest point."""
        idx = self.nearest_centre_index(x, y)
        nxt = (idx + 1) % self.num_pts
        dx = self.centre[nxt][0] - self.centre[idx][0]
        dy = self.centre[nxt][1] - self.centre[idx][1]
        return math.degrees(math.atan2(dy, dx))

    def checkpoint_pos(self, cp_idx):
        """Return (x, y) of checkpoint."""
        return self.centre[self.checkpoints[cp_idx % self.num_checkpoints]]

    def start_position(self):
        """Return (x, y, angle) for starting position."""
        p = self.centre[0]
        nxt = self.centre[1]
        angle = math.degrees(math.atan2(nxt[1] - p[1], nxt[0] - p[0]))
        return p[0], p[1], angle

    # ── ray-casting ──

    def cast_rays(self, x, y, angle_deg, num_rays, ray_length):
        """Cast rays from (x,y) and return normalised distances (0..1).

        Rays are spread evenly around a 180° forward arc.
        """
        distances = np.ones(num_rays)
        spread = 180.0
        start_angle = angle_deg - spread / 2

        for i in range(num_rays):
            ray_angle = math.radians(start_angle + spread * i / max(1, num_rays - 1))
            dx = math.cos(ray_angle)
            dy = math.sin(ray_angle)

            # Step along ray
            for step in range(1, ray_length + 1):
                rx = x + dx * step
                ry = y + dy * step
                if not self.point_on_track(rx, ry):
                    distances[i] = step / ray_length
                    break
        return distances

    def cast_rays_endpoints(self, x, y, angle_deg, num_rays, ray_length):
        """Like cast_rays but also return (endpoint_x, endpoint_y) for visualisation."""
        distances = np.ones(num_rays)
        endpoints = []
        spread = 180.0
        start_angle = angle_deg - spread / 2

        for i in range(num_rays):
            ray_angle = math.radians(start_angle + spread * i / max(1, num_rays - 1))
            dx = math.cos(ray_angle)
            dy = math.sin(ray_angle)

            end_x = x + dx * ray_length
            end_y = y + dy * ray_length

            for step in range(1, ray_length + 1):
                rx = x + dx * step
                ry = y + dy * step
                if not self.point_on_track(rx, ry):
                    distances[i] = step / ray_length
                    end_x, end_y = rx, ry
                    break
            endpoints.append((end_x, end_y))
        return distances, endpoints

    # ── pixel-based vision ──

    def sample_pixels(self, x, y, angle_deg, grid_size, cell_size=8):
        """Sample a grid_size×grid_size grid in front of the car.

        Returns flattened array of 0 (off-track) / 1 (on-track).
        """
        grid = np.zeros(grid_size * grid_size)
        rad = math.radians(angle_deg)
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        perp_x, perp_y = -sin_a, cos_a
        half = grid_size // 2

        idx = 0
        for row in range(grid_size):
            fwd = (row + 1) * cell_size
            for col in range(grid_size):
                lateral = (col - half) * cell_size
                px = x + cos_a * fwd + perp_x * lateral
                py = y + sin_a * fwd + perp_y * lateral
                grid[idx] = 1.0 if self.point_on_track(px, py) else 0.0
                idx += 1
        return grid

    # ── rendering ──

    def render(self, surface):
        """Draw the track onto a Pygame surface."""
        if self._surface is None:
            high = self.config.GRAPHICS_QUALITY == "high"
            sw, sh = self.config.SCREEN_W, self.config.SCREEN_H
            self._surface = pygame.Surface((sw, sh))

            # ── Grass background ──
            if high:
                # Two-tone gradient grass
                for row in range(sh):
                    t = row / sh
                    r = int(25 + 15 * t)
                    g = int(80 + 30 * t)
                    b = int(35 + 15 * t)
                    pygame.draw.line(self._surface, (r, g, b), (0, row), (sw, row))
            else:
                self._surface.fill((30, 90, 40))

            # ── Road polygon ──
            road_pts = list(self.outer) + list(reversed(self.inner))
            road_pts_int = [(int(p[0]), int(p[1])) for p in road_pts]
            if high:
                # Darker asphalt
                pygame.draw.polygon(self._surface, (42, 42, 55), road_pts_int)
                # Subtle speckle texture
                import random
                rng = random.Random(42)
                for _ in range(600):
                    idx = rng.randint(0, self.num_pts - 1)
                    cx, cy = self.centre[idx]
                    ox = rng.uniform(-self.width * 0.8, self.width * 0.8)
                    oy = rng.uniform(-self.width * 0.8, self.width * 0.8)
                    nx, ny = self._normal(idx)
                    px = int(cx + nx * ox)
                    py = int(cy + ny * ox)
                    shade = rng.randint(48, 65)
                    pygame.draw.circle(self._surface, (shade, shade, shade + 5),
                                       (px, py), rng.randint(1, 3))
            else:
                pygame.draw.polygon(self._surface, (55, 55, 70), road_pts_int)

            # ── Racing kerbs (high only) ──
            if high:
                kerb_width = 8
                for edge, boundary in [("outer", self.outer), ("inner", self.inner)]:
                    for i in range(len(boundary)):
                        if i % 12 < 6:
                            color = (200, 40, 40)
                        else:
                            color = (220, 220, 220)
                        p = boundary[i]
                        nxt = boundary[(i + 1) % len(boundary)]
                        # Draw small kerb segment
                        nx, ny = self._normal(i)
                        sign = 1.0 if edge == "outer" else -1.0
                        k1 = (int(p[0]), int(p[1]))
                        k2 = (int(p[0] + sign * nx * kerb_width),
                               int(p[1] + sign * ny * kerb_width))
                        k3 = (int(nxt[0] + sign * nx * kerb_width),
                               int(nxt[1] + sign * ny * kerb_width))
                        k4 = (int(nxt[0]), int(nxt[1]))
                        pygame.draw.polygon(self._surface, color, [k1, k2, k3, k4])

            # ── Road edge lines ──
            outer_int = [(int(p[0]), int(p[1])) for p in self.outer]
            inner_int = [(int(p[0]), int(p[1])) for p in self.inner]
            edge_color = (220, 220, 220) if high else (200, 200, 200)
            edge_w = 3 if high else 2
            pygame.draw.lines(self._surface, edge_color, True, outer_int, edge_w)
            pygame.draw.lines(self._surface, edge_color, True, inner_int, edge_w)

            # ── Dashed centre-line ──
            dash_len = 8
            gap_len = 8
            for i in range(0, self.num_pts, dash_len + gap_len):
                end = min(i + dash_len, self.num_pts - 1)
                if end > i:
                    pygame.draw.line(
                        self._surface, (180, 180, 200),
                        (int(self.centre[i][0]), int(self.centre[i][1])),
                        (int(self.centre[end][0]), int(self.centre[end][1])), 1)

            # ── Chequered start/finish line ──
            s_out = self.outer[0]
            s_in = self.inner[0]
            dx = s_in[0] - s_out[0]
            dy = s_in[1] - s_out[1]
            length = math.hypot(dx, dy)
            num_squares = 10
            sq_size = length / num_squares
            ux, uy = dx / length, dy / length
            for j in range(num_squares):
                sx = s_out[0] + ux * j * sq_size
                sy = s_out[1] + uy * j * sq_size
                ex = s_out[0] + ux * (j + 1) * sq_size
                ey = s_out[1] + uy * (j + 1) * sq_size
                # Alternating black/white
                col = (255, 255, 255) if j % 2 == 0 else (30, 30, 30)
                # Draw as a thick line segment
                pygame.draw.line(self._surface, col,
                                 (int(sx), int(sy)), (int(ex), int(ey)), 5)

            # ── Checkpoint markers ──
            for cp_idx in self.checkpoints[1:]:
                o = self.outer[cp_idx]
                ip = self.inner[cp_idx]
                if high:
                    # Glowing cyan checkpoint line
                    for thickness, alpha_val in [(5, 30), (3, 50), (1, 90)]:
                        cp_surf = pygame.Surface((sw, sh), pygame.SRCALPHA)
                        pygame.draw.line(cp_surf, (0, 220, 255, alpha_val),
                                         (int(o[0]), int(o[1])),
                                         (int(ip[0]), int(ip[1])), thickness)
                        self._surface.blit(cp_surf, (0, 0))
                else:
                    pygame.draw.line(self._surface, (255, 255, 100),
                                     (int(o[0]), int(o[1])),
                                     (int(ip[0]), int(ip[1])), 1)

        surface.blit(self._surface, (0, 0))

