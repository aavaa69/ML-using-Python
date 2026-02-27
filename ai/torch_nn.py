"""
ai/torch_nn.py — PyTorch-backed neural network.
Implements the same NeuralNetwork interface so it is drop-in swappable.
Gracefully unavailable if torch is not installed.
"""

import numpy as np
from typing import List
from ai.base import NeuralNetwork

import torch
import torch.nn as nn


class TorchNN(NeuralNetwork):
    """Feed-forward NN using PyTorch under the hood."""

    def __init__(self, input_size: int, hidden_sizes: List[int], output_size: int):
        layers = []
        prev = input_size
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, output_size))
        self.model = nn.Sequential(*layers)
        self.model.eval()

        self.layer_sizes = [input_size] + hidden_sizes + [output_size]

    @torch.no_grad()
    def forward(self, inputs: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(inputs.astype(np.float32))
        raw = self.model(x).numpy()

        out = np.empty(3)
        out[0] = 1.0 / (1.0 + np.exp(-np.clip(raw[0], -10, 10)))  # accel
        out[1] = 1.0 / (1.0 + np.exp(-np.clip(raw[1], -10, 10)))  # brake
        out[2] = np.tanh(raw[2])                                     # steer
        return out

    def get_weights(self) -> List[np.ndarray]:
        result = []
        for p in self.model.parameters():
            arr = p.data.cpu().numpy().copy()
            # nn.Linear stores weights as (out, in) — transpose to (in, out)
            if arr.ndim == 2:
                arr = arr.T
            result.append(arr)
        return result

    def set_weights(self, weights: List[np.ndarray]):
        idx = 0
        for p in self.model.parameters():
            w = weights[idx].copy()
            if w.ndim == 2:
                w = w.T  # back to (out, in) for nn.Linear
            p.data = torch.from_numpy(w.astype(np.float32))
            idx += 1

    def clone(self) -> "TorchNN":
        import copy
        new = copy.deepcopy(self)
        return new
