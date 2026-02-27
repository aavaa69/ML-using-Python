"""
ai/base.py — Abstract neural network interface.
All backends (Scratch, PyTorch, TensorFlow) implement this ABC.
The genetic algorithm operates on get_weights()/set_weights() which
always use plain numpy arrays, making evolution backend-agnostic.
"""

from abc import ABC, abstractmethod
from typing import List
import numpy as np


class NeuralNetwork(ABC):
    """Abstract neural network that every backend must implement."""

    @abstractmethod
    def forward(self, inputs: np.ndarray) -> np.ndarray:
        """Run a forward pass.

        Args:
            inputs: 1-D float array of shape (input_size,)

        Returns:
            1-D float array of shape (output_size,)
        """

    @abstractmethod
    def get_weights(self) -> List[np.ndarray]:
        """Return all trainable parameters as a list of numpy arrays.

        Convention: [W1, b1, W2, b2, ..., Wn, bn]
        """

    @abstractmethod
    def set_weights(self, weights: List[np.ndarray]):
        """Load parameters from a list of numpy arrays (same format as get_weights)."""

    @abstractmethod
    def clone(self) -> "NeuralNetwork":
        """Return an independent deep copy of this network."""

    def mutate(self, rate: float = 0.15, strength: float = 0.3):
        """In-place Gaussian mutation of weights.

        Args:
            rate:     probability of each weight being mutated
            strength: std-dev of the Gaussian noise added
        """
        weights = self.get_weights()
        for i, w in enumerate(weights):
            mask = np.random.random(w.shape) < rate
            noise = np.random.randn(*w.shape) * strength
            weights[i] = w + mask * noise
        self.set_weights(weights)
