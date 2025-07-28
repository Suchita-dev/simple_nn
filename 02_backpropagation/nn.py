import numpy as np

class ANN:
    """
    A simple neural network implementation focusing on clarity and learning.
    Features:
    - One hidden layer
    - Sigmoid activation
    - Mean Squared Error loss
    - Basic backpropagation
    """
    
    def __init__(self, input_size, hidden_size, output_size):
        """
        Initialize the neural network with one hidden layer.
        
        Args:
            input_size: Number of input features
            hidden_size: Number of neurons in hidden layer
            output_size: Number of output neurons
        """
        # Initialize weights with small random values
        self.W1 = np.random.randn(input_size, hidden_size) * 0.1
        self.b1 = np.zeros((1, hidden_size))
        
        self.W2 = np.random.randn(hidden_size, output_size) * 0.1
        self.b2 = np.zeros((1, output_size))
        
        # Store intermediate values for backpropagation
        self.x = None      # Input
        self.z1 = None     # Hidden layer pre-activation
        self.a1 = None     # Hidden layer activation
        self.z2 = None     # Output layer pre-activation
        self.a2 = None     # Output layer activation (final output)
    
    def sigmoid(self, x):
        """Sigmoid activation function"""
        return 1 / (1 + np.exp(-x))
    
    def sigmoid_derivative(self, x):
        """Derivative of sigmoid function"""
        return x * (1 - x)
    
    def forward(self, x):
        """
        Forward pass through the network.
        Similar to your forward pass example but vectorized.
        """
        self.x = x
        
        # Hidden layer
        self.z1 = np.dot(x, self.W1) + self.b1
        self.a1 = self.sigmoid(self.z1)
        
        # Output layer
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = self.sigmoid(self.z2)
        
        return self.a2
    
    def backward(self, x, y, learning_rate=0.1):
        """
        Backward pass (backpropagation).
        Updates weights and biases using gradient descent.
        """
        m = x.shape[0]  # Number of samples
        
        # Output layer error
        error = self.a2 - y  
        delta2 = error * self.sigmoid_derivative(self.a2)
        
        # Hidden layer error
        delta1 = np.dot(delta2, self.W2.T) * self.sigmoid_derivative(self.a1)
        
        # Update weights and biases
        self.W2 -= learning_rate * np.dot(self.a1.T, delta2) / m
        self.b2 -= learning_rate * np.sum(delta2, axis=0, keepdims=True) / m
        
        self.W1 -= learning_rate * np.dot(x.T, delta1) / m
        self.b1 -= learning_rate * np.sum(delta1, axis=0, keepdims=True) / m
    
    def train(self, X, y, epochs=1000, learning_rate=0.1):
        """Train the neural network"""
        for epoch in range(epochs):
            # Forward pass
            output = self.forward(X)
            
            # Backward pass
            self.backward(X, y, learning_rate)
            
            # Calculate and print loss every 100 epochs
            if epoch % 100 == 0:
                loss = np.mean((output - y) ** 2)
                print(f"Epoch {epoch}, Loss: {loss:.4f}")

# Example usage
if __name__ == "__main__":
    # Create a simple dataset
    np.random.seed(42)
    X = np.random.rand(100, 2) * 0.5  # 100 samples, 2 features
    y = np.sum(X, axis=1, keepdims=True)  # sum of inputs
    
    # Create and train the network
    nn = ANN(input_size=2, hidden_size=2, output_size=1)
    nn.train(X, y, epochs=1000, learning_rate=0.1)
    
    # Test the network
    test_input = np.array([[0.3, 0.1]])
    predicted = nn.forward(test_input)
    print(f"\nTest input: {test_input[0]}")
    print(f"Predicted sum: {predicted[0][0]:.4f}")
    print(f"Actual sum: {np.sum(test_input):.4f}")