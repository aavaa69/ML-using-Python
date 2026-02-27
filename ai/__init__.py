"""
ai package — Factory for creating neural network backends.
"""


def create_network(backend: str, input_size: int, hidden_sizes: list, output_size: int):
    """Create a NeuralNetwork instance for the chosen backend.

    Args:
        backend:      "scratch", "pytorch", or "tensorflow"
        input_size:   number of input neurons
        hidden_sizes: list of hidden layer widths, e.g. [16, 12]
        output_size:  number of output neurons (usually 3)

    Returns:
        An instance implementing ai.base.NeuralNetwork
    """
    if backend == "scratch":
        from ai.scratch_nn import ScratchNN
        return ScratchNN(input_size, hidden_sizes, output_size)

    elif backend == "pytorch":
        try:
            from ai.torch_nn import TorchNN
            return TorchNN(input_size, hidden_sizes, output_size)
        except ImportError:
            raise ImportError(
                "PyTorch is not installed. Install it with: pip install torch"
            )

    elif backend == "tensorflow":
        try:
            from ai.tf_nn import TensorFlowNN
            return TensorFlowNN(input_size, hidden_sizes, output_size)
        except ImportError:
            raise ImportError(
                "TensorFlow is not installed. Install it with: pip install tensorflow"
            )

    else:
        raise ValueError(f"Unknown AI backend: {backend!r}")


def available_backends() -> dict:
    """Return dict of backend_name -> bool (available)."""
    avail = {"scratch": True}

    try:
        import torch  # noqa: F401
        avail["pytorch"] = True
    except ImportError:
        avail["pytorch"] = False

    try:
        import tensorflow  # noqa: F401
        avail["tensorflow"] = True
    except ImportError:
        avail["tensorflow"] = False

    return avail
