import numpy as np
from abc import ABC, abstractmethod

class Optimizer(ABC):
    @abstractmethod
    def apply_one_step_update(self, params, grads):
        raise NotImplementedError("use a specific optimizer") # best practice - protocol

    @abstractmethod
    def get_abc(self):
        pass
    

class SGD(Optimizer):
    def __init__(self, learning_rate=0.01):
        self.learning_rate = learning_rate

    def apply_one_step_update(self, params, grads):
        for value in params:
            params[value] -= self.learning_rate * grads[value]
    
    def get_abc(self):
        return "SGD Optimizer"

class Momentum(Optimizer):
    def __init__(self, learning_rate=0.01, beta=0.9):
        self.learning_rate = learning_rate
        self.beta = beta
        self.velocity = {}

    def apply_one_step_update(self, params, grads):
        for value in params:
            if value not in self.velocity:
                self.velocity[value] = np.zeros_like(params[value])
            self.velocity[value] = self.beta * self.velocity[value] + (1 - self.beta) * grads[value]
            params[value] -= self.learning_rate * self.velocity[value]

    def get_abc(self):
        return "Momentum Optimizer"

class Adagrad(Optimizer):
    def __init__(self, learning_rate=0.01, epsilon=1e-8):
        self.learning_rate = learning_rate
        self.epsilon = epsilon
        self.sum_of_squared_gradients = {}

    def apply_one_step_update(self, params, grads):
        for value in params:
            if value not in self.sum_of_squared_gradients:
                self.sum_of_squared_gradients[value] = np.zeros_like(params[value])
            self.sum_of_squared_gradients[value] += grads[value] ** 2
            params[value] -= self.learning_rate * grads[value] / (np.sqrt(self.sum_of_squared_gradients[value]) + self.epsilon)

    def get_abc(self):
        return "Adagrad Optimizer"

class RMSprop(Optimizer):
    def __init__(self, learning_rate=0.01, beta=0.9, epsilon=1e-8):
        self.learning_rate = learning_rate
        self.beta = beta
        self.epsilon = epsilon
        self.expo_weighted_avg_squared_gradients = {}

    def apply_one_step_update(self, params, grads):
        for value in params:
            if value not in self.expo_weighted_avg_squared_gradients:
                self.expo_weighted_avg_squared_gradients[value] = np.zeros_like(params[value])
            self.expo_weighted_avg_squared_gradients[value] = self.beta * self.expo_weighted_avg_squared_gradients[value] + (1 - self.beta) * grads[value] ** 2
            params[value] -= self.learning_rate * grads[value] / (np.sqrt(self.expo_weighted_avg_squared_gradients[value]) + self.epsilon)

    def get_abc(self):
        return "RMSprop Optimizer"

class Adam(Optimizer):
    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.velocity = {}
        self.sum_of_squared_gradients = {}
        self.t = 0

    def apply_one_step_update(self, params, grads):
        self.t += 1
        for value in params:
            if value not in self.velocity:
                self.velocity[value] = np.zeros_like(params[value])
            if value not in self.sum_of_squared_gradients:
                self.sum_of_squared_gradients[value] = np.zeros_like(params[value])
            self.velocity[value] = self.beta1 * self.velocity[value] + (1 - self.beta1) * grads[value]
            self.sum_of_squared_gradients[value] = self.beta2 * self.sum_of_squared_gradients[value] + (1 - self.beta2) * grads[value] ** 2

            velocity_bias_correction = self.velocity[value] / (1 - self.beta1 ** self.t)
            sum_of_squared_gradients_correction = self.sum_of_squared_gradients[value] / (1 - self.beta2 ** self.t)
            params[value] -= self.learning_rate * velocity_bias_correction / (np.sqrt(sum_of_squared_gradients_correction) + self.epsilon)

    def get_abc(self):
        return "Adam Optimizer"