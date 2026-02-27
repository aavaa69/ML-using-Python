"""
evolution.py — Genetic algorithm for neuroevolution.
Operates entirely on numpy weight arrays, so it is backend-agnostic.
"""

import numpy as np
import random
from typing import List, Tuple


def compute_fitness(car, config=None) -> float:
    """Compute fitness score for a car based on its race performance.

    Uses configurable weights from config if provided; otherwise uses defaults.
    """
    if config is not None:
        wc = config.FIT_W_CHECKPOINT
        wl = config.FIT_W_LAP
        ww = config.FIT_W_WALL
        wi = config.FIT_W_IDLE
        wr = config.FIT_W_WRONG_WAY
    else:
        wc, wl, ww, wi, wr = 1000, 1000, 0, 0.5, 5.0

    score = (
        car.checkpoints_passed * wc
        + car.laps * wl
        - car.wall_hits * ww
        - car.idle_frames * wi
        - getattr(car, 'wrong_way_frames', 0) * wr
    )
    return score


def tournament_select(population: list, fitnesses: list, k: int = 3):
    """Tournament selection — pick k random individuals, return the fittest."""
    indices = random.sample(range(len(population)), min(k, len(population)))
    best = max(indices, key=lambda i: fitnesses[i])
    return population[best]


def crossover(parent_a_weights: List[np.ndarray],
              parent_b_weights: List[np.ndarray]) -> List[np.ndarray]:
    """Uniform crossover — for each weight, randomly pick from parent A or B."""
    child = []
    for wa, wb in zip(parent_a_weights, parent_b_weights):
        mask = np.random.random(wa.shape) < 0.5
        child.append(np.where(mask, wa, wb))
    return child


def mutate_weights(weights: List[np.ndarray], rate: float, strength: float) -> List[np.ndarray]:
    """Apply Gaussian mutation to a list of weight arrays."""
    mutated = []
    for w in weights:
        mask = np.random.random(w.shape) < rate
        noise = np.random.randn(*w.shape) * strength
        mutated.append(w + mask * noise)
    return mutated


def breed_next_generation(
    survivors: list,
    fitnesses: list,
    num_offspring: int,
    config,
    nn_factory,
) -> list:
    """Breed offspring to fill eliminated slots.

    Args:
        survivors:     list of surviving Car objects (have .brain attribute)
        fitnesses:     corresponding fitness scores
        num_offspring:  how many new cars to create
        config:        SimConfig
        nn_factory:    callable(backend, in_size, hidden, out_size) → NeuralNetwork

    Returns:
        List of new NeuralNetwork instances for the offspring.
    """
    if len(survivors) < 2:
        # Not enough to breed — create random
        return [nn_factory(config.AI_BACKEND,
                           config.input_size(),
                           config.NN_HIDDEN,
                           config.output_size)
                for _ in range(num_offspring)]

    brains = [s.brain for s in survivors]
    offspring_brains = []

    # Elitism — keep the best unchanged
    best_idx = int(np.argmax(fitnesses))
    elite = brains[best_idx].clone()
    offspring_brains.append(elite)

    for _ in range(num_offspring - 1):
        pa = tournament_select(brains, fitnesses)
        pb = tournament_select(brains, fitnesses)
        child_weights = crossover(pa.get_weights(), pb.get_weights())
        child_weights = mutate_weights(child_weights, config.MUTATION_RATE,
                                       config.MUTATION_STRENGTH)
        child = nn_factory(config.AI_BACKEND,
                           config.input_size(),
                           config.NN_HIDDEN,
                           config.output_size)
        child.set_weights(child_weights)
        offspring_brains.append(child)

    return offspring_brains


def blend_colors(colors: List[Tuple[int, int, int]]) -> Tuple[int, int, int]:
    """Blend multiple HSL-ish colours with a random shift for offspring."""
    avg = np.mean(colors, axis=0).astype(int)
    shift = np.random.randint(-20, 20, size=3)
    result = np.clip(avg + shift, 0, 255)
    return tuple(result.tolist())
