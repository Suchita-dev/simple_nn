import numpy as np
from .optimizers import SGD, Momentum, Adagrad, RMSprop, Adam, Optimizer


class SimpleNeuralNetwork:
    """
    A simple feedforward neural network with one hidden layer.

    Limitations:
    - Only supports a single hidden layer (not a deep network).
    - Uses sigmoid activation for both hidden and output layers.
    - Suitable for small regression or binary classification tasks.

    Parameters:
        input_size (int): Number of input features.
        hidden_size (int): Number of neurons in the hidden layer.
        output_size (int): Number of output neurons.
        optimizer (str): Optimizer to use ('sgd', 'momentum', 'adagrad', 'rmsprop', 'adam').
        learning_rate (float): Learning rate for the optimizer.
        beta1, beta2, epsilon: Optimizer-specific hyperparameters.
    """

    def __init__(self, input_size, hidden_size, output_size,
                 optimizer="sgd",
                 learning_rate=0.01,
                 beta1=0.9,
                 beta2=0.999,
                 epsilon=1e-8):
        """
        Initialize the neural network and optimizer.

        Args:
            input_size (int): Number of input features.
            hidden_size (int): Number of neurons in the hidden layer.
            output_size (int): Number of output neurons.
            optimizer (str): Optimizer to use ('sgd', 'momentum', 'adagrad', 'rmsprop', 'adam').
            learning_rate (float): Learning rate for the optimizer.
            beta1, beta2, epsilon: Optimizer-specific hyperparameters.
        """

        # Initialize Weights and biases
        self.Weight_hid_layer = np.random.randn(input_size, hidden_size) * 0.1
        self.bias_hid_layer = np.zeros((1, hidden_size))
        self.Weight_output_layer = np.random.randn(hidden_size, output_size) * 0.1
        self.bias_output_layer = np.zeros((1, output_size))        

        # Choose optimizer
        if optimizer == "sgd":
            self.optimizer = SGD(learning_rate=learning_rate)
        elif optimizer == "momentum":
            self.optimizer = Momentum(learning_rate=learning_rate, beta=beta1)
        elif optimizer == "adagrad":
            self.optimizer = Adagrad(learning_rate=learning_rate, epsilon=epsilon)
        elif optimizer == "rmsprop":
            self.optimizer = RMSprop(learning_rate=learning_rate, beta=beta2, epsilon=epsilon)
        elif optimizer == "adam":
            self.optimizer = Adam(learning_rate=learning_rate, beta1=beta1, beta2=beta2, epsilon=epsilon)
        else:
            raise ValueError("Unknown optimizer")
        print("Optimizer:", self.optimizer)
        

    def sigmoid(self, x):
        """
        Sigmoid activation function.
        Args:
            x (np.ndarray): Input array.
        Returns:
            np.ndarray: Output after applying sigmoid.
        """
        return 1 / (1 + np.exp(-x))

    def sigmoid_derivative(self, x):
        """
        Derivative of the sigmoid function.
        Args:
            x (np.ndarray): Input array.
        Returns:
            np.ndarray: Derivative values.
        """
        return x * (1 - x)

    # Forward Pass
    def forward_pass(self, X):
        """
        Perform a forward pass through the network.
        Args:
            X (np.ndarray): Input data.
        Returns:
            np.ndarray: Output layer activations.
        """
        self.hid_layer_input = np.dot(X, self.Weight_hid_layer) + self.bias_hid_layer
        self.hid_layer_act_output = self.sigmoid(self.hid_layer_input)
        self.output_layer_input = np.dot(self.hid_layer_act_output, self.Weight_output_layer) + self.bias_output_layer
        self.output_layer_act_output = self.sigmoid(self.output_layer_input)
        return self.output_layer_act_output

    # Backward Pass
    def backward_pass(self, X, y):
        """
        Perform a backward pass and compute gradients for all parameters.
        Args:
            X (np.ndarray): Input data.
            y (np.ndarray): Target values.
        """
        no_of_sample = y.shape[0]

        prediction_error = self.output_layer_act_output - y

        diff_output_layer_act_output = prediction_error * self.sigmoid_derivative(self.output_layer_act_output)
        
        grad_Weight_output_layer = (1/no_of_sample) * np.dot(self.hid_layer_act_output.T, diff_output_layer_act_output)
        grad_bias_output_layer = (1/no_of_sample) * np.sum(diff_output_layer_act_output, axis=0, keepdims=True)

        diff_hid_layer_act_output = np.dot(diff_output_layer_act_output, self.Weight_output_layer.T)
        diff_hid_layer_input = diff_hid_layer_act_output * self.sigmoid_derivative(self.hid_layer_act_output)
        
        grad_Weights_hid_layer = (1/no_of_sample) * np.dot(X.T, diff_hid_layer_input)
        grad_bias_hid_layer = (1/no_of_sample) * np.sum(diff_hid_layer_input, axis=0, keepdims=True)

        self.grads = {
            "Weight_hid_layer": grad_Weights_hid_layer,
            "bias_hid_layer": grad_bias_hid_layer,
            "Weight_output_layer": grad_Weight_output_layer,
            "bias_output_layer": grad_bias_output_layer
        }

    def update_parameters(self):
        """
        Update network parameters using the selected optimizer.
        """
        params = {
            "Weight_hid_layer": self.Weight_hid_layer,
            "bias_hid_layer": self.bias_hid_layer,
            "Weight_output_layer": self.Weight_output_layer,
            "bias_output_layer": self.bias_output_layer
        }
        self.optimizer.apply_one_step_update(params, self.grads)
        self.Weight_hid_layer = params["Weight_hid_layer"]
        self.bias_hid_layer = params["bias_hid_layer"]
        self.Weight_output_layer = params["Weight_output_layer"]
        self.bias_output_layer = params["bias_output_layer"]

    # Model training loop
    def fit(self, X, y, epochs=1000, verbose=100):
        """
        Train the neural network on data X and targets y.

        Args:
            X (np.ndarray): Training data.
            y (np.ndarray): Target values.
            epochs (int): Number of training epochs.
            verbose (int): Print loss every 'verbose' epochs if > 0.
        """
        for epoch in range(epochs):
            output = self.forward_pass(X)
            self.backward_pass(X, y)
            self.update_parameters()
            if verbose and epoch % verbose == 0:
                loss = np.mean((output - y) ** 2)
                print(f"Epoch {epoch}, Loss: {loss:.6f}")

    def score(self, X, y):
        """
        Returns mean squared error on the given data.

        Args:
            X (np.ndarray): Input data.
            y (np.ndarray): True target values.
        Returns:
            float: Mean squared error.
        """
        y_pred = self.predict(X)
        return np.mean((y_pred - y) ** 2)

    def predict(self, X):
        """
        Predict output for new data X.

        Args:
            X (np.ndarray): Input data.
        Returns:
            np.ndarray: Predicted outputs.
        """
        return self.forward_pass(X)