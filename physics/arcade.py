"""
physics/arcade.py — Fast arcade-style physics implementation.
Simple velocity + angle model with circle-based collisions.
"""

import math
from physics.base import PhysicsEngine


class ArcadePhysics(PhysicsEngine):
    """Lightweight arcade physics — suitable for real-time neuroevolution."""

    # ---- public interface ---------------------------------------------------

    def update(self, car, action, config):
        accel, brake, steer = action

        # Steering
        car.angle += steer * config.TURN_RATE

        # Acceleration / braking
        car.speed += accel * config.ACCELERATION
        car.speed -= brake * config.ACCELERATION * 0.6
        car.speed = max(0.0, min(car.speed, config.MAX_SPEED))

        # Friction
        car.speed *= config.FRICTION

        # Update position
        rad = math.radians(car.angle)
        car.x += math.cos(rad) * car.speed
        car.y += math.sin(rad) * car.speed

    def resolve_wall_collision(self, car, track, config):
        if track.point_on_track(car.x, car.y):
            return False

        # Push car back onto track towards centre-line
        cx, cy = track.nearest_centreline_point(car.x, car.y)
        dx, dy = cx - car.x, cy - car.y
        dist = math.hypot(dx, dy)
        if dist > 0:
            car.x += dx / dist * 3.0
            car.y += dy / dist * 3.0
        car.speed *= 0.3          # heavy speed penalty
        car.wall_hits += 1
        return True

    def resolve_car_collision(self, a, b, config):
        dx = b.x - a.x
        dy = b.y - a.y
        dist = math.hypot(dx, dy)
        min_dist = a.radius + b.radius
        if dist >= min_dist or dist == 0:
            return False

        # Normalised push direction
        nx, ny = dx / dist, dy / dist
        overlap = min_dist - dist
        push = overlap * 0.5 + config.PUSH_FORCE * 0.5

        a.x -= nx * push
        a.y -= ny * push
        b.x += nx * push
        b.y += ny * push

        # Speed exchange (simple)
        a.speed *= 0.9
        b.speed *= 0.9
        return True
