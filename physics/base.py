"""
physics/base.py — Abstract interface for a pluggable physics engine.
Subclass this and override the three methods to add a new physics model.
"""

from abc import ABC, abstractmethod


class PhysicsEngine(ABC):
    """Abstract physics engine that car.py delegates to."""

    @abstractmethod
    def update(self, car, action, config):
        """Apply one frame of physics to *car* given *action* (accel, brake, steer).

        Args:
            car:    Car instance (has .x, .y, .speed, .angle, etc.)
            action: tuple (accel 0-1, brake 0-1, steer -1..+1)
            config: SimConfig instance
        """

    @abstractmethod
    def resolve_wall_collision(self, car, track, config):
        """Detect & resolve collision between *car* and track walls.

        Returns True if a collision occurred.
        """

    @abstractmethod
    def resolve_car_collision(self, car_a, car_b, config):
        """Detect & resolve collision between two cars.

        Returns True if a collision occurred.
        """
