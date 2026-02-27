"""
sim_worker.py — Headless simulation runner for parallel training.
Runs a complete race without rendering and returns (fitness, weights) tuples.
"""

import math
import numpy as np
from dataclasses import dataclass


def run_headless_sim(config_dict, centre_pts, inner_pts, outer_pts,
                     checkpoints, num_checkpoints, track_width,
                     brain_weights_list, num_frames):
    """Run a headless simulation and return sorted (fitness, weights) list.

    All arguments must be picklable (no pygame or complex objects).

    Args:
        config_dict:       dict of SimConfig fields
        centre_pts:        np.ndarray of track centre-line points
        inner_pts:         np.ndarray of track inner boundary
        outer_pts:         np.ndarray of track outer boundary
        checkpoints:       list of checkpoint indices
        num_checkpoints:   int
        track_width:       float
        brain_weights_list: list of list-of-np.ndarray (one per car)
        num_frames:        how many frames to simulate

    Returns:
        List of (fitness_score, brain_weights) sorted by fitness desc.
    """
    # Reconstruct minimal config
    cfg = _MinConfig(config_dict)

    # Reconstruct minimal track
    track = _MinTrack(centre_pts, inner_pts, outer_pts,
                      checkpoints, num_checkpoints, track_width)

    # Create cars with brains
    from ai import create_network
    sx, sy, sa = track.start_position()
    cars = []
    for i, weights in enumerate(brain_weights_list):
        brain = create_network(cfg.AI_BACKEND, cfg.input_size,
                               cfg.NN_HIDDEN, cfg.output_size)
        brain.set_weights(weights)

        offset = i * 30
        rad = math.radians(sa)
        cx = sx - math.cos(rad) * offset
        cy = sy - math.sin(rad) * offset

        car = _MinCar(cx, cy, sa, brain, car_id=i + 1)
        cars.append(car)

    # Run sim
    for frame in range(num_frames):
        alive = [c for c in cars if c.alive]
        if not alive:
            break

        for car in alive:
            # AI inference
            inputs = _get_inputs(car, track, cfg)
            action = car.brain.forward(inputs)

            # Physics update
            accel, brake, steer = float(action[0]), float(action[1]), float(action[2])
            car.speed += (accel - brake) * cfg.ACCELERATION
            car.speed = max(-cfg.MAX_SPEED * 0.3, min(cfg.MAX_SPEED, car.speed))
            car.speed *= cfg.FRICTION
            car.angle += steer * cfg.TURN_RATE

            rad = math.radians(car.angle)
            car.x += math.cos(rad) * car.speed
            car.y += math.sin(rad) * car.speed

            # Wall collision
            if not track.point_on_track(car.x, car.y):
                car.wall_hits += 1
                # Push back onto track
                nearest = track.nearest_centreline_point(car.x, car.y)
                car.x = 0.8 * car.x + 0.2 * nearest[0]
                car.y = 0.8 * car.y + 0.2 * nearest[1]
                car.speed *= 0.5

            # Checkpoints
            _update_checkpoints(car, track)

            # Idle detection
            _update_idle(car)

            # Wrong-way detection
            _update_wrong_way(car, track)

        # Kill cars that are too idle
        for car in alive:
            if car.idle_frames > 300:
                car.alive = False

    # Compute fitness and return
    results = []
    for car in cars:
        fit = _compute_fitness(car, cfg)
        results.append((fit, car.brain.get_weights()))

    results.sort(key=lambda x: -x[0])
    return results


# ─── Minimal data classes (no pygame dependency) ────────────────────────────


class _MinConfig:
    """Lightweight config reconstructed from dict."""
    def __init__(self, d):
        self.AI_BACKEND = d['AI_BACKEND']
        self.NN_HIDDEN = d['NN_HIDDEN']
        self.input_size = d['input_size']
        self.output_size = d['output_size']
        self.NUM_RAYS = d['NUM_RAYS']
        self.RAY_LENGTH = d['RAY_LENGTH']
        self.VISION_MODE = d['VISION_MODE']
        self.MAX_SPEED = d['MAX_SPEED']
        self.ACCELERATION = d['ACCELERATION']
        self.TURN_RATE = d['TURN_RATE']
        self.FRICTION = d['FRICTION']
        self.MUTATION_RATE = d['MUTATION_RATE']
        self.MUTATION_STRENGTH = d['MUTATION_STRENGTH']
        self.FIT_W_CHECKPOINT = d.get('FIT_W_CHECKPOINT', 1000)
        self.FIT_W_LAP = d.get('FIT_W_LAP', 1000)
        self.FIT_W_WALL = d.get('FIT_W_WALL', 0)
        self.FIT_W_IDLE = d.get('FIT_W_IDLE', 0.5)
        self.FIT_W_WRONG_WAY = d.get('FIT_W_WRONG_WAY', 5.0)


class _MinTrack:
    """Lightweight track with just the geometry needed for simulation."""
    def __init__(self, centre, inner, outer, checkpoints, num_checkpoints, width):
        self.centre = centre
        self.inner = inner
        self.outer = outer
        self.checkpoints = checkpoints
        self.num_checkpoints = num_checkpoints
        self.width = width
        self.num_pts = len(centre)

    def point_on_track(self, x, y):
        idx = self._closest_centre_idx(x, y)
        nx, ny = self._normal(idx)
        cx, cy = self.centre[idx]
        d = (x - cx) * nx + (y - cy) * ny
        return abs(d) < self.width

    def nearest_centreline_point(self, x, y):
        idx = self._closest_centre_idx(x, y)
        return self.centre[idx]

    def _closest_centre_idx(self, x, y):
        dists = (self.centre[:, 0] - x) ** 2 + (self.centre[:, 1] - y) ** 2
        return int(np.argmin(dists))

    def _normal(self, idx):
        nxt = (idx + 1) % self.num_pts
        prv = (idx - 1) % self.num_pts
        dx = self.centre[nxt][0] - self.centre[prv][0]
        dy = self.centre[nxt][1] - self.centre[prv][1]
        length = math.hypot(dx, dy) + 1e-9
        return -dy / length, dx / length

    def start_position(self):
        p = self.centre[0]
        nxt = self.centre[1]
        angle = math.degrees(math.atan2(nxt[1] - p[1], nxt[0] - p[0]))
        return p[0], p[1], angle

    def track_direction_at(self, x, y):
        idx = self._closest_centre_idx(x, y)
        nxt = (idx + 1) % self.num_pts
        dx = self.centre[nxt][0] - self.centre[idx][0]
        dy = self.centre[nxt][1] - self.centre[idx][1]
        return math.degrees(math.atan2(dy, dx))

    def cast_rays(self, x, y, angle_deg, num_rays, ray_length):
        distances = np.ones(num_rays)
        spread = 180.0
        start_angle = angle_deg - spread / 2
        for i in range(num_rays):
            ray_angle = math.radians(start_angle + spread * i / max(1, num_rays - 1))
            dx = math.cos(ray_angle)
            dy = math.sin(ray_angle)
            for step in range(1, ray_length + 1):
                rx = x + dx * step
                ry = y + dy * step
                if not self.point_on_track(rx, ry):
                    distances[i] = step / ray_length
                    break
        return distances

    def checkpoint_pos(self, cp_idx):
        return self.centre[self.checkpoints[cp_idx % self.num_checkpoints]]


class _MinCar:
    """Lightweight car for headless simulation (no rendering)."""
    def __init__(self, x, y, angle, brain, car_id):
        self.x = x
        self.y = y
        self.angle = angle
        self.speed = 0.0
        self.brain = brain
        self.car_id = car_id
        self.alive = True

        self.laps = 0
        self.checkpoints_passed = 0
        self.next_checkpoint = 1
        self.wall_hits = 0
        self.idle_frames = 0
        self.wrong_way_frames = 0

        self._prev_x = x
        self._prev_y = y
        self._idle_accum = 0


# ─── Helper functions ───────────────────────────────────────────────────────


def _get_inputs(car, track, cfg):
    """Collect NN inputs (raycast mode only for headless)."""
    rays = track.cast_rays(car.x, car.y, car.angle,
                           cfg.NUM_RAYS, cfg.RAY_LENGTH)

    nearest = track.nearest_centreline_point(car.x, car.y)
    dist_centre = math.hypot(car.x - nearest[0], car.y - nearest[1]) / track.width

    extras = np.array([
        car.speed / cfg.MAX_SPEED,
        (car.angle % 360) / 360.0,
        dist_centre,
    ])
    return np.concatenate([rays, extras])


def _update_checkpoints(car, track):
    if car.next_checkpoint >= track.num_checkpoints:
        car.next_checkpoint = 0
        car.laps += 1

    cp_idx = track.checkpoints[car.next_checkpoint]
    cp = track.centre[cp_idx]
    dist = math.hypot(car.x - cp[0], car.y - cp[1])
    if dist < 60:
        car.checkpoints_passed += 1
        car.next_checkpoint += 1

        if car.next_checkpoint >= track.num_checkpoints:
            car.next_checkpoint = 0
            car.laps += 1


def _update_idle(car):
    dx = car.x - car._prev_x
    dy = car.y - car._prev_y
    dist = math.hypot(dx, dy)
    car._prev_x = car.x
    car._prev_y = car.y

    car._idle_accum += 1
    if car._idle_accum >= 10:
        if dist < 5:
            car.idle_frames += 10
        else:
            car._idle_accum = 0


def _update_wrong_way(car, track):
    if car.speed < 0.5:
        return
    track_dir = track.track_direction_at(car.x, car.y)
    diff = abs(car.angle - track_dir) % 360
    if diff > 180:
        diff = 360 - diff
    if diff > 90:
        car.wrong_way_frames += 1


def _compute_fitness(car, cfg):
    return (
        car.checkpoints_passed * cfg.FIT_W_CHECKPOINT
        + car.laps * cfg.FIT_W_LAP
        - car.wall_hits * cfg.FIT_W_WALL
        - car.idle_frames * cfg.FIT_W_IDLE
        - car.wrong_way_frames * cfg.FIT_W_WRONG_WAY
    )
