"""
race_manager.py — Race state machine: countdown → racing → elimination → repeat.
Handles laps, checkpoints, elimination triggers, and race modes.
"""

import time
from evolution import compute_fitness, breed_next_generation, blend_colors
from ai import create_network


class RaceManager:
    """Manages the overall race state, elimination logic, and generations."""

    # States
    COUNTDOWN = "countdown"
    RACING = "racing"
    ELIMINATING = "eliminating"
    FINISHED = "finished"

    def __init__(self, cars, config, track):
        self.cars = cars
        self.config = config
        self.track = track
        self.state = self.COUNTDOWN
        self.countdown_start = time.time()
        self.countdown_duration = 3.0   # seconds

        self.generation = 1
        self.elimination_count = 0
        self.leader_laps = 0
        self.next_elimination_lap = config.LAPS_BETWEEN_ELIMINATION

        # Time-based elimination
        self.round_start_time = time.time() + self.countdown_duration
        self.elimination_timer_seconds = config.ELIMINATION_TIMER

        # Elimination animation
        self._elim_timer = 0
        self._elim_car = None
        self._elim_message = ""

    @property
    def alive_cars(self):
        return [c for c in self.cars if c.alive]

    @property
    def num_alive(self):
        return len(self.alive_cars)

    def update(self):
        """Called once per frame. Drives the state machine."""
        if self.state == self.COUNTDOWN:
            elapsed = time.time() - self.countdown_start
            if elapsed >= self.countdown_duration:
                self.state = self.RACING
                self.round_start_time = time.time()

        elif self.state == self.RACING:
            self._update_racing()

        elif self.state == self.ELIMINATING:
            self._elim_timer -= 1
            if self._elim_timer <= 0:
                self.state = self.RACING

        elif self.state == self.FINISHED:
            pass

    def _update_racing(self):
        """Check for elimination triggers (lap-based or time-based)."""
        alive = self.alive_cars
        if len(alive) <= 1:
            self.state = self.FINISHED
            return

        # Track leader's lap count
        self.leader_laps = max(c.laps for c in alive)

        # Trigger elimination: whichever comes first — laps or timer
        if self.leader_laps >= self.next_elimination_lap or self.time_remaining <= 0:
            self._do_elimination()

    def _do_elimination(self):
        """Eliminate the weakest car(s)."""
        alive = self.alive_cars
        if not alive:
            return

        # Determine number to eliminate
        count = self.config.CARS_ELIMINATED_PER_ROUND
        if self.config.RACE_MODE == "last_man":
            # Ensure at least 1 survivor
            count = min(count, len(alive) - 1)
        
        if count <= 0:
            return

        # Sort by fitness (ascending)
        fitnesses = [compute_fitness(c, self.config) for c in alive]
        paired = sorted(zip(alive, fitnesses), key=lambda x: x[1])
        
        # Identify victims
        victims = paired[:count]
        eliminated_names = []

        for car, fit in victims:
            car.alive = False
            eliminated_names.append(car.name)
            
            # In endless mode, replace with offspring immediately
            if self.config.RACE_MODE == "endless":
                # Survivors are those NOT in the victim list (plus any previously revived in this loop)
                # But simpler: just take current alive (which excludes this car now)
                survivors = self.alive_cars
                if not survivors:
                    survivors = [car] # fallback
                
                surv_fit = [compute_fitness(c, self.config) for c in survivors]
                offspring_brains = breed_next_generation(
                    survivors, surv_fit, 1, self.config, create_network
                )
                if offspring_brains:
                    car.alive = True  # Revive as offspring
                    car.brain = offspring_brains[0]
                    car.generation = self.generation + 1
                    # Blend colour
                    if len(survivors) >= 2:
                        parent_colors = [c.color for c in survivors[:2]]
                        car.color = blend_colors(parent_colors)
                    
                    # Reset stats (pos reset happens below for everyone)
                    car.laps = self.leader_laps

        self.elimination_count += 1
        
        # Message
        if count == 1:
            self._elim_message = f"{eliminated_names[0]} ELIMINATED"
        else:
            self._elim_message = f"{count} CARS ELIMINATED"
            
        self._elim_timer = 120
        self.next_elimination_lap = self.leader_laps + self.config.LAPS_BETWEEN_ELIMINATION
        self.round_start_time = time.time()
        
        if self.config.RACE_MODE == "endless":
            self.generation += 1

        # ── RESET ALL CARS TO START LINE FOR NEXT ROUND ──
        # Get start position from track
        import math
        sx, sy, sa = self.track.start_position()
        
        # Reset every alive car (including the new offspring)
        for i, car in enumerate(self.alive_cars):
            # Stagger start positions
            offset = i * 30
            rad = math.radians(sa)
            cx = sx - math.cos(rad) * offset
            cy = sy - math.sin(rad) * offset
            
            # Reset physics/state but KEEP LAPS (so race progress continues)
            saved_laps = car.laps
            car.reset_position(cx, cy, sa)
            car.laps = saved_laps

        # Check if race is over
        remaining = self.alive_cars
        if len(remaining) <= 1 and self.config.RACE_MODE == "last_man":
            self.state = self.FINISHED
        else:
            self.state = self.ELIMINATING

    @property
    def countdown_remaining(self):
        if self.state != self.COUNTDOWN:
            return 0
        return max(0, self.countdown_duration - (time.time() - self.countdown_start))

    @property
    def time_remaining(self):
        """Seconds remaining until time-based elimination."""
        if self.state != self.RACING:
            return self.elimination_timer_seconds
        elapsed = time.time() - self.round_start_time
        return max(0.0, self.elimination_timer_seconds - elapsed)

    @property
    def time_fraction(self):
        """Fraction of time remaining (1.0 = full, 0.0 = expired)."""
        return self.time_remaining / max(1, self.elimination_timer_seconds)

    @property
    def elimination_message(self):
        if self._elim_timer > 0:
            return self._elim_message
        return ""

    def get_standings(self):
        """Return alive cars sorted by fitness (desc)."""
        alive = self.alive_cars
        fitnesses = [compute_fitness(c, self.config) for c in alive]
        paired = sorted(zip(alive, fitnesses), key=lambda x: -x[1])
        return paired

    @property
    def winner(self):
        if self.state == self.FINISHED:
            alive = self.alive_cars
            if alive:
                return alive[0]
        return None
