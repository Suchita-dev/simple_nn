import numpy as np
from simple_nn import SimpleNeuralNetwork

np.random.seed(42)
X = np.random.rand(100, 2) * 0.5
y = np.sum(X, axis=1, keepdims=True)

nn = SimpleNeuralNetwork(input_size=2, hidden_size=4, output_size=1, optimizer="rmsprop", learning_rate=0.05, dropout_rate=0.3)
nn.fit(X, y, epochs=1000, verbose=100)
mse = nn.score(X, y)
print(f"\nFinal MSE on training data: {mse:.6f}")

test_input = np.array([[0.3, 0.1]])
predicted = nn.predict(test_input)
print(f"\nTest input: {test_input[0]}")
print(f"Predicted sum: {predicted[0][0]:.4f}")
print(f"Actual sum: {np.sum(test_input):.4f}")