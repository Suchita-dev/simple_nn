import numpy as np


class NN:
    def __init__(self,input_size, hidden_size, output_size, optimizer="gd", lr=0.01, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.W1 = np.random.randn(input_size, hidden_size) * 0.1
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * 0.1
        self.b2 = np.zeros((1, output_size))

        # Parameters
        self.optimizer = optimizer
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon

        # Optimizer specific parameters (arrays, not scalars)
        self.vdW1 = np.zeros_like(self.W1)
        self.vdW2 = np.zeros_like(self.W2)
        self.vdb1 = np.zeros_like(self.b1)
        self.vdb2 = np.zeros_like(self.b2)
        self.sdW1 = np.zeros_like(self.W1)
        self.sdW2 = np.zeros_like(self.W2)
        self.sdb1 = np.zeros_like(self.b1)
        self.sdb2 = np.zeros_like(self.b2)
        self.t = 0  # Time step for Adam

    # Forward Pass
    def forward(self, x):
        self.z1 = np.dot(x, self.W1) + self.b1
        self.a1 = np.tanh(self.z1) # used tanh instead of sigmoid
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = np.tanh(self.z2)
        return self.a2
    
    # Backward pass
    def backward(self, x, y):
        m = y.shape[0]
        dz2 = self.a2 - y
        self.dW2 = (1/m) * np.dot(self.a1.T, dz2)
        self.db2 = (1/m) * np.sum(dz2, axis=0, keepdims=True)
        da1 = np.dot(dz2, self.W2.T)
        dz1 = da1 * (1 - np.tanh(self.z1)**2)
        self.dW1 = (1/m) * np.dot(x.T, dz1)
        self.db1 = (1/m) * np.sum(dz1, axis=0, keepdims=True)

    # optimizers
    def gd(self):
        self.W1 -= self.lr * self.dW1
        self.b1 -= self.lr * self.db1
        self.W2 -= self.lr * self.dW2
        self.b2 -= self.lr * self.db2

    def momentum(self):
        # calculate velocities
        self.vdW1 = self.beta1 * self.vdW1 + (1 - self.beta1) * self.dW1
        self.vdW2 = self.beta1 * self.vdW2 + (1 - self.beta1) * self.dW2
        self.vdb1 = self.beta1 * self.vdb1 + (1 - self.beta1) * self.db1
        self.vdb2 = self.beta1 * self.vdb2 + (1 - self.beta1) * self.db2

        # update parameters using momentum
        self.W1 -= self.lr * self.vdW1
        self.b1 -= self.lr * self.vdb1
        self.W2 -= self.lr * self.vdW2
        self.b2 -= self.lr * self.vdb2

    def adagrad(self):
        self.sdW1 += self.dW1**2
        self.sdW2 += self.dW2**2
        self.sdb1 += self.db1**2
        self.sdb2 += self.db2**2

        # update parameters using sums
        self.W1 -= self.lr * self.dW1 / (np.sqrt(self.sdW1) + self.epsilon)
        self.b1 -= self.lr * self.db1 / (np.sqrt(self.sdb1) + self.epsilon)
        self.W2 -= self.lr * self.dW2 / (np.sqrt(self.sdW2) + self.epsilon)
        self.b2 -= self.lr * self.db2 / (np.sqrt(self.sdb2) + self.epsilon)

    def rmsprop(self):
        self.sdW1 = self.beta2 * self.sdW1 + (1 - self.beta2) * self.dW1**2
        self.sdW2 = self.beta2 * self.sdW2 + (1 - self.beta2) * self.dW2**2
        self.sdb1 = self.beta2 * self.sdb1 + (1 - self.beta2) * self.db1**2
        self.sdb2 = self.beta2 * self.sdb2 + (1 - self.beta2) * self.db2**2

        # update parameters using RMSProp
        self.W1 -= self.lr * self.dW1 / (np.sqrt(self.sdW1) + self.epsilon)
        self.b1 -= self.lr * self.db1 / (np.sqrt(self.sdb1) + self.epsilon)
        self.W2 -= self.lr * self.dW2 / (np.sqrt(self.sdW2) + self.epsilon)
        self.b2 -= self.lr * self.db2 / (np.sqrt(self.sdb2) + self.epsilon)

    def adam(self):
        self.t += 1
        # Momentum
        self.vdW1 = self.beta1 * self.vdW1 + (1 - self.beta1) * self.dW1
        self.vdW2 = self.beta1 * self.vdW2 + (1 - self.beta1) * self.dW2
        self.vdb1 = self.beta1 * self.vdb1 + (1 - self.beta1) * self.db1
        self.vdb2 = self.beta1 * self.vdb2 + (1 - self.beta1) * self.db2

        # RMSProp
        self.sdW1 = self.beta2 * self.sdW1 + (1 - self.beta2) * self.dW1**2
        self.sdW2 = self.beta2 * self.sdW2 + (1 - self.beta2) * self.dW2**2
        self.sdb1 = self.beta2 * self.sdb1 + (1 - self.beta2) * self.db1**2
        self.sdb2 = self.beta2 * self.sdb2 + (1 - self.beta2) * self.db2**2

        # Bias correction
        vdW1_corr = self.vdW1 / (1 - self.beta1**self.t)
        vdW2_corr = self.vdW2 / (1 - self.beta1**self.t)
        vdb1_corr = self.vdb1 / (1 - self.beta1**self.t)
        vdb2_corr = self.vdb2 / (1 - self.beta1**self.t)
        sdW1_corr = self.sdW1 / (1 - self.beta2**self.t)
        sdW2_corr = self.sdW2 / (1 - self.beta2**self.t)
        sdb1_corr = self.sdb1 / (1 - self.beta2**self.t)
        sdb2_corr = self.sdb2 / (1 - self.beta2**self.t)

        # Update parameters using Adam
        self.W1 -= self.lr * vdW1_corr / (np.sqrt(sdW1_corr) + self.epsilon)
        self.b1 -= self.lr * vdb1_corr / (np.sqrt(sdb1_corr) + self.epsilon)
        self.W2 -= self.lr * vdW2_corr / (np.sqrt(sdW2_corr) + self.epsilon)
        self.b2 -= self.lr * vdb2_corr / (np.sqrt(sdb2_corr) + self.epsilon)

    def update_parameters(self):
        if self.optimizer == "gd":
            self.gd()
        elif self.optimizer == "momentum":
            self.momentum()
        elif self.optimizer == "adagrad":
            self.adagrad()
        elif self.optimizer == "rmsprop":
            self.rmsprop()
        elif self.optimizer == "adam":
            self.adam()

    # Training Loop
    def train(self, X, y, epochs=1000, verbose=100):
        for epoch in range(epochs):
            # Forward pass
            output = self.forward(X)

            # Backward pass
            self.backward(X, y)

            # Update parameters
            self.update_parameters()

            if verbose and epoch % verbose == 0:
                loss = np.mean((output - y) ** 2)
                print(f"Epoch {epoch}, Loss: {loss:6f}")

## Example
if __name__ == "__main__":

    # dataset
    np.random.seed(42)
    X = np.random.rand(100,2) * 0.5
    y = np.sum(X, axis=1, keepdims=True)

    # training
    nn = NN(input_size=2, hidden_size=4, output_size=1, optimizer="adam", lr=0.05)
    nn.train(X, y, epochs=1000, verbose=100)

    # inference
    test_input = np.array([[0.3, 0.1]])
    predicted = nn.forward(test_input)
    print(f"\nTest input: {test_input[0]}")
    print(f"Predicted sum: {predicted[0][0]:.4f}")
    print(f"Actual sum: {np.sum(test_input):.4f}")