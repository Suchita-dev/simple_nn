"""Simple Neural Network - A basic feedforward neural network implementation."""

from .simple_nn import SimpleNeuralNetwork
from .optimizers import create_optimizer

__version__ = "0.1.0"
__all__ = ["SimpleNeuralNetwork", "create_optimizer"]