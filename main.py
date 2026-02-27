"""
main.py — Entry point for the AI Car Racing Simulator.
Game loop: menu → init → race → parallel training → repeat.
"""

import sys
import math
import pygame
import concurrent.futures

from config import SimConfig, COLORS
from track import Track
from car import Car, generate_colors
from physics.arcade import ArcadePhysics
from ai import create_network
from race_manager import RaceManager
from hud import HUD
from menu import StartMenu
from evolution import compute_fitness, breed_next_generation, blend_colors


def create_cars(config, track, brain_weights_list=None):
    """Initialise all cars with unique colours and neural networks.

    If brain_weights_list is provided, use those weights instead of random init.
    """
    colors = generate_colors(config.NUM_CARS)
    sx, sy, sa = track.start_position()
    cars = []

    for i in range(config.NUM_CARS):
        brain = create_network(config.AI_BACKEND,
                               config.input_size(),
                               config.NN_HIDDEN,
                               config.output_size)
        if brain_weights_list and i < len(brain_weights_list):
            brain.set_weights(brain_weights_list[i])

        # Stagger start positions along the track
        offset = i * 30
        rad = math.radians(sa)
        cx = sx - math.cos(rad) * offset
        cy = sy - math.sin(rad) * offset

        car = Car(cx, cy, sa, colors[i], brain, car_id=i + 1)
        cars.append(car)

    return cars


def _serialize_config(config):
    """Convert SimConfig to a plain dict for worker processes."""
    return {
        'AI_BACKEND': config.AI_BACKEND,
        'NN_HIDDEN': config.NN_HIDDEN,
        'input_size': config.input_size(),
        'output_size': config.output_size,
        'NUM_RAYS': config.NUM_RAYS,
        'RAY_LENGTH': config.RAY_LENGTH,
        'VISION_MODE': config.VISION_MODE,
        'MAX_SPEED': config.MAX_SPEED,
        'ACCELERATION': config.ACCELERATION,
        'TURN_RATE': config.TURN_RATE,
        'FRICTION': config.FRICTION,
        'MUTATION_RATE': config.MUTATION_RATE,
        'MUTATION_STRENGTH': config.MUTATION_STRENGTH,
        'FIT_W_CHECKPOINT': config.FIT_W_CHECKPOINT,
        'FIT_W_LAP': config.FIT_W_LAP,
        'FIT_W_WALL': config.FIT_W_WALL,
        'FIT_W_IDLE': config.FIT_W_IDLE,
        'FIT_W_WRONG_WAY': config.FIT_W_WRONG_WAY,
    }


def _serialize_track(track):
    """Extract picklable track geometry arrays."""
    return (track.centre.copy(), track.inner.copy(), track.outer.copy(),
            list(track.checkpoints), track.num_checkpoints, track.width)


def _dispatch_workers(executor, config, track, all_brain_weights, num_workers):
    """Submit headless sims to worker pool and return futures."""
    from sim_worker import run_headless_sim

    config_dict = _serialize_config(config)
    centre, inner, outer, cps, num_cp, width = _serialize_track(track)

    # Split brains across workers (each gets a subset to evaluate)
    chunks = [[] for _ in range(num_workers)]
    for idx, w in enumerate(all_brain_weights):
        chunks[idx % num_workers].append(w)

    futures = []
    for chunk in chunks:
        if chunk:
            f = executor.submit(run_headless_sim,
                                config_dict, centre, inner, outer,
                                cps, num_cp, width,
                                chunk, config.SIM_FRAMES)
            futures.append(f)
    return futures


def _collect_worker_results(futures, timeout=120):
    """Gather (fitness, weights) results from all workers."""
    all_results = []
    for f in concurrent.futures.as_completed(futures, timeout=timeout):
        try:
            results = f.result()
            all_results.extend(results)
        except Exception as e:
            print(f"Worker error: {e}")
    return all_results


def run_race(screen, config):
    """Run one complete race with the given config."""
    clock = pygame.time.Clock()

    # Initialise systems
    track = Track(config)
    physics = ArcadePhysics()
    cars = create_cars(config, track)
    race_mgr = RaceManager(cars, config, track)
    hud = HUD(config)

    # Worker pool for parallel headless sims
    executor = None
    worker_futures = []
    generation = 1
    training_active = False

    if config.MULTITHREADING:
        try:
            executor = concurrent.futures.ProcessPoolExecutor(
                max_workers=config.WORKER_COUNT)
        except Exception:
            executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=config.WORKER_COUNT)

        # Launch first batch of workers with current brains
        all_weights = [c.brain.get_weights() for c in cars]
        worker_futures = _dispatch_workers(executor, config, track,
                                           all_weights, config.WORKER_COUNT)
        training_active = True

    running = True
    while running:
        events = pygame.event.get()
        for e in events:
            if e.type == pygame.QUIT:
                running = False
                if executor:
                    executor.shutdown(wait=False, cancel_futures=True)
                pygame.quit()
                sys.exit()
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    running = False
                    if executor:
                        executor.shutdown(wait=False, cancel_futures=True)
                    return  # back to menu
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                hud.handle_click(e.pos, cars)

        # ── Update ──
        race_mgr.update()

        if race_mgr.state == race_mgr.RACING:
            alive = race_mgr.alive_cars

            # Sequential AI + physics (rendering thread always sequential)
            for car in alive:
                inputs = car.get_inputs(track, config)
                action = car.think(inputs)
                physics.update(car, action, config)

            # Collisions
            for i, ca in enumerate(alive):
                physics.resolve_wall_collision(ca, track, config)
                for cb in alive[i + 1:]:
                    physics.resolve_car_collision(ca, cb, config)

            # Checkpoints, idle, & wrong-way detection
            for car in alive:
                car.update_checkpoints(track)
                car.update_idle()
                car.update_wrong_way(track)

        # ── Check if live race finished → collect workers → breed ──
        if race_mgr.state == race_mgr.FINISHED and training_active and executor:
            # Collect live race results
            live_results = []
            for car in cars:
                fit = compute_fitness(car, config)
                live_results.append((fit, car.brain.get_weights()))

            # Collect worker results
            worker_results = _collect_worker_results(worker_futures, timeout=60)

            # Pool all results — live + workers
            all_results = live_results + worker_results
            all_results.sort(key=lambda x: -x[0])

            # Pick global top N brains
            top_n = config.TOP_N_BRAINS
            top_brains = all_results[:top_n]

            # Breed next generation from top brains
            new_weights = _breed_from_top(top_brains, config.NUM_CARS, config)

            # Increment generation
            generation += 1
            race_mgr.generation = generation

            # Reset: create new cars with evolved brains
            cars = create_cars(config, track, new_weights)
            race_mgr = RaceManager(cars, config, track)
            race_mgr.generation = generation
            hud.selected_car = None

            # Launch next batch of workers
            worker_futures = _dispatch_workers(executor, config, track,
                                               new_weights, config.WORKER_COUNT)

        # ── Render ──
        track.render(screen)

        # Draw cars
        for car in cars:
            car.render(screen, selected=(car == hud.selected_car), config=config)

        # Sensor rays for selected car
        if hud.selected_car and hud.selected_car.alive:
            hud.selected_car.render_rays(screen)

        # HUD
        hud.draw(screen, race_mgr, cars)

        # Generation & training indicator
        if config.MULTITHREADING and training_active:
            train_txt = pygame.font.SysFont("Consolas", 12).render(
                f"Gen {generation} | Workers training...", True, (50, 220, 120))
            screen.blit(train_txt, (10, screen.get_height() - 20))

        # FPS counter
        fps = clock.get_fps()
        fps_txt = pygame.font.SysFont("Consolas", 12).render(
            f"FPS: {fps:.0f}", True, (100, 100, 130))
        screen.blit(fps_txt, (screen.get_width() - 80, screen.get_height() - 20))

        pygame.display.flip()
        clock.tick(config.FPS)

    if executor:
        executor.shutdown(wait=False, cancel_futures=True)


def _breed_from_top(top_brains, num_cars, config):
    """Create num_cars weight sets by breeding from top brains.

    top_brains: list of (fitness, weights) sorted desc.
    Returns: list of weight arrays (one per car).
    """
    import numpy as np
    from evolution import crossover, mutate_weights

    new_weights = []

    # Elitism: keep top brains unchanged
    for fit, w in top_brains:
        new_weights.append(w)
        if len(new_weights) >= num_cars:
            break

    # Fill remaining with crossover + mutation
    while len(new_weights) < num_cars:
        # Tournament-style: pick 2 random parents from top
        idx_a = np.random.randint(0, len(top_brains))
        idx_b = np.random.randint(0, len(top_brains))
        pa_weights = top_brains[idx_a][1]
        pb_weights = top_brains[idx_b][1]

        child = crossover(pa_weights, pb_weights)
        child = mutate_weights(child, config.MUTATION_RATE,
                               config.MUTATION_STRENGTH)
        new_weights.append(child)

    return new_weights[:num_cars]


def main():
    pygame.init()
    screen = pygame.display.set_mode((1280, 720), pygame.RESIZABLE)
    pygame.display.set_caption("AI Race Simulator")

    while True:
        # Show menu
        menu = StartMenu(screen)
        config = menu.run()

        # Run race
        run_race(screen, config)


if __name__ == "__main__":
    main()
