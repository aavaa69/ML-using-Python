"""
car.py — Car entity: state, rendering, sensor input collection.
Physics is delegated to the pluggable PhysicsEngine.
"""

import math
import colorsys
import time
import pygame
import numpy as np


class Car:
    """A single car in the race."""

    BODY_LENGTH = 24
    BODY_WIDTH = 12

    def __init__(self, x, y, angle, color, brain, car_id, generation=0):
        # Position / motion
        self.x = x
        self.y = y
        self.angle = angle       # degrees
        self.speed = 0.0

        # Identity
        self.car_id = car_id
        self.color = color       # (R, G, B)
        self.brain = brain       # NeuralNetwork instance
        self.generation = generation
        self.name = f"Car {car_id}"

        # Geometry
        self.radius = 14         # collision circle radius

        # Race stats
        self.laps = 0
        self.checkpoints_passed = 0
        self.next_checkpoint = 1  # index into track.checkpoints
        self.wall_hits = 0
        self.idle_frames = 0
        self.wrong_way_frames = 0
        self.alive = True
        self.fitness = 0.0

        # Sensor data (stored for HUD display)
        self.last_inputs = None
        self.last_outputs = None
        self.last_ray_endpoints = None

        # Idle detection
        self._prev_x = x
        self._prev_y = y
        self._idle_accum = 0

    # ── sensor input ──

    def get_inputs(self, track, config):
        """Collect neural network inputs from the track environment.

        Returns numpy array of inputs, also stores ray endpoints for vis.
        """
        if config.VISION_MODE == "raycast":
            dists, endpoints = track.cast_rays_endpoints(
                self.x, self.y, self.angle, config.NUM_RAYS, config.RAY_LENGTH)
            self.last_ray_endpoints = endpoints

            # Additional inputs
            cp = track.checkpoint_pos(self.next_checkpoint)
            dx, dy = cp[0] - self.x, cp[1] - self.y
            angle_to_cp = math.atan2(dy, dx) - math.radians(self.angle)
            angle_to_cp = math.atan2(math.sin(angle_to_cp), math.cos(angle_to_cp))

            dist_to_cp = min(math.hypot(dx, dy) / 500.0, 1.0)
            norm_speed = self.speed / max(config.MAX_SPEED, 0.01)

            inputs = np.concatenate([
                dists,
                [norm_speed, angle_to_cp / math.pi, dist_to_cp]
            ])
        else:
            # Pixel-based vision
            grid = track.sample_pixels(
                self.x, self.y, self.angle, config.PIXEL_GRID_SIZE)
            self.last_ray_endpoints = None

            cp = track.checkpoint_pos(self.next_checkpoint)
            dx, dy = cp[0] - self.x, cp[1] - self.y
            angle_to_cp = math.atan2(dy, dx) - math.radians(self.angle)
            angle_to_cp = math.atan2(math.sin(angle_to_cp), math.cos(angle_to_cp))
            dist_to_cp = min(math.hypot(dx, dy) / 500.0, 1.0)
            norm_speed = self.speed / max(config.MAX_SPEED, 0.01)

            inputs = np.concatenate([
                grid,
                [norm_speed, angle_to_cp / math.pi, dist_to_cp]
            ])

        self.last_inputs = inputs
        return inputs

    def think(self, inputs):
        """Run the neural network and return (accel, brake, steer)."""
        out = self.brain.forward(inputs)
        self.last_outputs = out
        return float(out[0]), float(out[1]), float(out[2])

    # ── checkpoint / lap logic ──

    def update_checkpoints(self, track):
        """Check if car has reached the next checkpoint / completed a lap."""
        cp_pos = track.checkpoint_pos(self.next_checkpoint)
        dx = cp_pos[0] - self.x
        dy = cp_pos[1] - self.y
        if math.hypot(dx, dy) < 60:
            self.checkpoints_passed += 1
            self.next_checkpoint += 1
            if self.next_checkpoint >= track.num_checkpoints:
                self.next_checkpoint = 0
                self.laps += 1

    def update_idle(self):
        """Track if car is stuck."""
        moved = math.hypot(self.x - self._prev_x, self.y - self._prev_y)
        self._prev_x, self._prev_y = self.x, self.y
        if moved < 0.3:
            self._idle_accum += 1
            if self._idle_accum > 30:
                self.idle_frames += 1
        else:
            self._idle_accum = 0

    def update_wrong_way(self, track):
        """Check if car is moving opposite to track direction."""
        if self.speed < 0.5:
            return  # too slow to tell
        track_dir = track.track_direction_at(self.x, self.y)
        diff = abs(self.angle - track_dir) % 360
        if diff > 180:
            diff = 360 - diff
        if diff > 90:
            self.wrong_way_frames += 1

    # ── rendering ──

    def render(self, surface, selected=False, config=None):
        """Draw the car body as a polygon with enhanced visuals."""
        if not self.alive:
            return

        high = config is not None and config.GRAPHICS_QUALITY == "high"
        rad = math.radians(self.angle)
        cos_a, sin_a = math.cos(rad), math.sin(rad)

        hl = self.BODY_LENGTH / 2
        hw = self.BODY_WIDTH / 2

        # ── Shadow (high only) ──
        if high:
            shadow_r = 16
            shadow_surf = pygame.Surface((shadow_r * 2, shadow_r * 2), pygame.SRCALPHA)
            pygame.draw.ellipse(shadow_surf, (0, 0, 0, 35),
                                (0, 4, shadow_r * 2, shadow_r + 4))
            surface.blit(shadow_surf,
                         (int(self.x) - shadow_r, int(self.y) - shadow_r + 3))

        # ── Speed trail (high only) ──
        if high and self.speed > 2.0:
            trail_count = min(4, int(self.speed / 2))
            for t in range(1, trail_count + 1):
                alpha = max(10, 60 - t * 15)
                offset = t * 8
                tx = self.x - cos_a * offset
                ty = self.y - sin_a * offset
                trail_surf = pygame.Surface((12, 12), pygame.SRCALPHA)
                trail_r = max(2, 5 - t)
                pygame.draw.circle(trail_surf, (*self.color, alpha), (6, 6), trail_r)
                surface.blit(trail_surf, (int(tx) - 6, int(ty) - 6))

        # ── Tapered body (pentagon — pointed front) ──
        nose_x = self.x + cos_a * (hl + 4)
        nose_y = self.y + sin_a * (hl + 4)
        corners = [
            (nose_x, nose_y),  # front nose
        ]
        for lx, ly in [(hl * 0.4, -hw), (-hl, -hw), (-hl, hw), (hl * 0.4, hw)]:
            rx = self.x + lx * cos_a - ly * sin_a
            ry = self.y + lx * sin_a + ly * cos_a
            corners.append((rx, ry))

        # Draw body fill
        pygame.draw.polygon(surface, self.color, corners)

        # Darker outline
        darker = tuple(max(0, c - 60) for c in self.color)
        pygame.draw.polygon(surface, darker, corners, 2)

        # ── Windshield (tinted stripe) ──
        ws_front = 0.15
        ws_back = -0.2
        ws_inset = 0.7
        ws_corners = []
        for lx, ly in [(hl * ws_front, -hw * ws_inset),
                        (hl * ws_back, -hw * ws_inset),
                        (hl * ws_back, hw * ws_inset),
                        (hl * ws_front, hw * ws_inset)]:
            rx = self.x + lx * cos_a - ly * sin_a
            ry = self.y + lx * sin_a + ly * cos_a
            ws_corners.append((rx, ry))
        ws_surf = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        pygame.draw.polygon(ws_surf, (20, 20, 40, 140), ws_corners)
        surface.blit(ws_surf, (0, 0))

        # ── Headlights ──
        if high:
            for side in [-1, 1]:
                lx = hl * 0.6
                ly = hw * 0.5 * side
                hx = self.x + lx * cos_a - ly * sin_a
                hy = self.y + lx * sin_a + ly * cos_a
                # Glow
                glow_surf = pygame.Surface((20, 20), pygame.SRCALPHA)
                pygame.draw.circle(glow_surf, (255, 255, 200, 50), (10, 10), 8)
                surface.blit(glow_surf, (int(hx) - 10, int(hy) - 10))
                # Dot
                pygame.draw.circle(surface, (255, 255, 220), (int(hx), int(hy)), 2)
        else:
            # Simple front indicator
            front_x = self.x + cos_a * hl
            front_y = self.y + sin_a * hl
            pygame.draw.circle(surface, (255, 255, 255),
                               (int(front_x), int(front_y)), 2)

        # ── Selection ring (animated pulsing) ──
        if selected:
            pulse = 0.5 + 0.5 * math.sin(time.time() * 5.0)
            ring_r = int(20 + pulse * 6)
            alpha = int(120 + pulse * 100)
            ring_surf = pygame.Surface((ring_r * 2 + 4, ring_r * 2 + 4),
                                       pygame.SRCALPHA)
            pygame.draw.circle(ring_surf, (0, 220, 255, alpha),
                               (ring_r + 2, ring_r + 2), ring_r, 2)
            surface.blit(ring_surf,
                         (int(self.x) - ring_r - 2, int(self.y) - ring_r - 2))

    def render_rays(self, surface):
        """Draw sensor rays (only when car is selected)."""
        if self.last_ray_endpoints is None:
            return
        for ex, ey in self.last_ray_endpoints:
            pygame.draw.line(surface, (0, 255, 100, 128),
                             (int(self.x), int(self.y)),
                             (int(ex), int(ey)), 1)

    def contains_point(self, px, py):
        """Check if screen point (px,py) is within the car body (for click)."""
        return math.hypot(px - self.x, py - self.y) < self.radius + 6

    # ── reset for new round ──

    def reset_position(self, x, y, angle):
        """Reset car to a new position (after elimination round)."""
        self.x, self.y, self.angle = x, y, angle
        self.speed = 0.0
        self.wall_hits = 0
        self.idle_frames = 0
        self.wrong_way_frames = 0
        self.checkpoints_passed = 0
        self.next_checkpoint = 1
        self._prev_x, self._prev_y = x, y
        self._idle_accum = 0


def generate_colors(n):
    """Generate n maximally-spaced colours using HSL."""
    colors = []
    for i in range(n):
        hue = i / n
        r, g, b = colorsys.hls_to_rgb(hue, 0.55, 0.85)
        colors.append((int(r * 255), int(g * 255), int(b * 255)))
    return colors
