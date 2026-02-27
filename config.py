"""
config.py — Central configuration for the AI Car Racing Simulator.
All user-tunable parameters live here as a dataclass.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class SimConfig:
    """All simulation parameters — passed around by reference."""
    # Race
    NUM_CARS: int = 10
    RACE_MODE: str = "last_man"          # "last_man" or "endless"
    LAPS_BETWEEN_ELIMINATION: int = 3
    CARS_ELIMINATED_PER_ROUND: int = 1

    # Car physics
    MAX_SPEED: float = 8.0
    ACCELERATION: float = 0.3
    TURN_RATE: float = 4.0               # degrees / frame
    FRICTION: float = 0.97
    PUSH_FORCE: float = 2.0              # car-to-car collision push

    # Track
    TRACK_COMPLEXITY: int = 2            # 1=oval, 2=medium, 3=complex

    # Sensors / Vision
    VISION_MODE: str = "raycast"         # "raycast" or "pixel"
    NUM_RAYS: int = 7
    RAY_LENGTH: int = 150
    PIXEL_GRID_SIZE: int = 5             # NxN grid for pixel vision

    # Neural network
    AI_BACKEND: str = "scratch"          # "scratch", "pytorch", "tensorflow"
    NN_HIDDEN: List[int] = field(default_factory=lambda: [16, 12])

    # Evolution
    MUTATION_RATE: float = 0.15
    MUTATION_STRENGTH: float = 0.3

    # Fitness weights (user-tunable)
    FIT_W_CHECKPOINT: float = 1000.0
    FIT_W_LAP: float = 1000.0
    FIT_W_WALL: float = 0.0
    FIT_W_IDLE: float = 0.5
    FIT_W_WRONG_WAY: float = 5.0

    # Performance
    MULTITHREADING: bool = False
    WORKER_COUNT: int = 4                 # process pool workers
    TOP_N_BRAINS: int = 4                 # top brains to keep across workers
    SIM_FRAMES: int = 1800                # frames per headless sim (30s @60fps)

    # Graphics
    GRAPHICS_QUALITY: str = "high"        # "high" or "low"

    # Elimination timer
    ELIMINATION_TIMER: int = 30           # seconds per round before elimination

    # Display
    SCREEN_W: int = 1280
    SCREEN_H: int = 720
    FPS: int = 60

    # Derived (computed after init)
    def input_size(self) -> int:
        if self.VISION_MODE == "raycast":
            return self.NUM_RAYS + 3      # rays + speed + angle + dist
        else:
            return self.PIXEL_GRID_SIZE ** 2 + 3

    @property
    def output_size(self) -> int:
        return 3                          # accel, brake, steer


# ----- Colour palette for glass UI -----
COLORS = {
    "bg_dark":      (15, 15, 25),
    "bg_panel":     (30, 30, 50, 160),
    "accent_cyan":  (0, 220, 255),
    "accent_mag":   (220, 50, 220),
    "accent_green": (50, 220, 120),
    "text_white":   (240, 240, 255),
    "text_dim":     (140, 140, 170),
    "danger":       (255, 70, 70),
    "road":         (55, 55, 70),
    "grass":        (30, 90, 40),
    "kerb_red":     (200, 40, 40),
    "kerb_white":   (220, 220, 220),
    "checkpoint":   (255, 255, 100, 60),
}
