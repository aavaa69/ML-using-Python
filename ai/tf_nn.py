"""
ai/tf_nn.py — TensorFlow / Keras-backed neural network.
Implements the same NeuralNetwork interface so it is drop-in swappable.
Gracefully unavailable if tensorflow is not installed.
"""

import numpy as np
from typing import List
from ai.base import NeuralNetwork

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # suppress TF warnings

import tensorflow as tf  # noqa: E402


class TensorFlowNN(NeuralNetwork):
    """Feed-forward NN using TensorFlow/Keras under the hood."""

    def __init__(self, input_size: int, hidden_sizes: List[int], output_size: int):
        self.layer_sizes = [input_size] + hidden_sizes + [output_size]

        layers = [tf.keras.layers.InputLayer(input_shape=(input_size,))]
        for h in hidden_sizes:
            layers.append(tf.keras.layers.Dense(h, activation="relu"))
        layers.append(tf.keras.layers.Dense(output_size))
        self.model = tf.keras.Sequential(layers)

        # Build the model
        self.model.predict(np.zeros((1, input_size)), verbose=0)

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        x = inputs.astype(np.float32).reshape(1, -1)
        raw = self.model.predict(x, verbose=0)[0]

        out = np.empty(3)
        out[0] = 1.0 / (1.0 + np.exp(-np.clip(raw[0], -10, 10)))  # accel
        out[1] = 1.0 / (1.0 + np.exp(-np.clip(raw[1], -10, 10)))  # brake
        out[2] = np.tanh(raw[2])                                     # steer
        return out

    def get_weights(self) -> List[np.ndarray]:
        result = []
        for layer in self.model.layers:
            ws = layer.get_weights()
            for w in ws:
                result.append(w.copy())
        return result

    def set_weights(self, weights: List[np.ndarray]):
        idx = 0
        for layer in self.model.layers:
            n = len(layer.get_weights())
            if n > 0:
                layer.set_weights([weights[idx + i].copy() for i in range(n)])
                idx += n

    def clone(self) -> "TensorFlowNN":
        new = TensorFlowNN.__new__(TensorFlowNN)
        new.layer_sizes = list(self.layer_sizes)
        new.model = tf.keras.models.clone_model(self.model)
        new.model.set_weights(self.model.get_weights())
        return new
