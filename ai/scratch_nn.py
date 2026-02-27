"""
ai/scratch_nn.py — Pure NumPy feed-forward neural network.
No external ML dependency — always available.
"""

import numpy as np
from ai.base import NeuralNetwork
from typing import List
import copy


class ScratchNN(NeuralNetwork):
    """Feed-forward neural network implemented with raw NumPy."""

    def __init__(self, input_size: int, hidden_sizes: List[int], output_size: int):
        self.layer_sizes = [input_size] + hidden_sizes + [output_size]
        self.weights: List[np.ndarray] = []
        self.biases: List[np.ndarray] = []

        for i in range(len(self.layer_sizes) - 1):
            fan_in = self.layer_sizes[i]
            fan_out = self.layer_sizes[i + 1]
            # He initialisation
            w = np.random.randn(fan_in, fan_out) * np.sqrt(2.0 / fan_in)
            b = np.zeros(fan_out)
            self.weights.append(w)
            self.biases.append(b)

    # -- forward pass ---------------------------------------------------------

    @staticmethod
    def _relu(x: np.ndarray) -> np.ndarray:
        return np.maximum(0, x)

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        x = np.clip(x, -10, 10)
        return 1.0 / (1.0 + np.exp(-x))

    @staticmethod
    def _tanh(x: np.ndarray) -> np.ndarray:
        return np.tanh(x)

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        x = inputs.astype(np.float64)
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            x = x @ w + b
            if i < len(self.weights) - 1:
                x = self._relu(x)

        # Output activations: sigmoid for accel (0-1), sigmoid for brake (0-1),
        # tanh for steering (-1..+1)
        out = np.empty(3)
        out[0] = self._sigmoid(x[0])   # accel
        out[1] = self._sigmoid(x[1])   # brake
        out[2] = self._tanh(x[2])      # steer
        return out

    # -- weight access (for GA) -----------------------------------------------

    def get_weights(self) -> List[np.ndarray]:
        result = []
        for w, b in zip(self.weights, self.biases):
            result.append(w.copy())
            result.append(b.copy())
        return result

    def set_weights(self, weights: List[np.ndarray]):
        idx = 0
        for i in range(len(self.weights)):
            self.weights[i] = weights[idx].copy()
            self.biases[i] = weights[idx + 1].copy()
            idx += 2

    def clone(self) -> "ScratchNN":
        return copy.deepcopy(self)
