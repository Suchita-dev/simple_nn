import numpy as np
from .optimizers import create_optimizer
from tqdm.auto import tqdm

class SimpleNeuralNetwork:

    def __init__(self, 
                 input_size: int, 
                 hidden_size: int, 
                 output_size: int,
                 optimizer: str = "sgd",
                 learning_rate: float = 0.01,
                 beta1: float = 0.9,
                 beta2: float = 0.999,
                 epsilon: float = 1e-8,
                 dropout_rate: float = 0.0) -> None:
        """

        Args:
            input_size (int): Number of input features.
            hidden_size (int): Number of neurons in the hidden layer.
            output_size (int): Number of output neurons.
            optimizer (str): Optimizer to use ('sgd', 'momentum', 'adagrad', 'rmsprop', 'adam').
            learning_rate (float): Learning rate for the optimizer.
            beta1, beta2, epsilon: Optimizer-specific hyperparameters.
            epsilon (float): Small constant to prevent division by zero in optimizers.
            dropout_rate (float): Dropout rate for regularization (between 0 and 1
        """

        self.dropout_rate = dropout_rate

        self.weight_hid_layer = np.random.randn(input_size, hidden_size) * 0.1
        self.bias_hid_layer = np.zeros((1, hidden_size))
        self.weight_output_layer = np.random.randn(hidden_size, output_size) * 0.1
        self.bias_output_layer = np.zeros((1, output_size))        

        self.optimizer = create_optimizer(
            optimizer,
            learning_rate=learning_rate,
            beta1=beta1,
            beta2=beta2,
            epsilon=epsilon,
        )
        print("Optimizer:", self.optimizer)
        

    def sigmoid(self, x: np.ndarray) -> np.ndarray:

        return 1 / (1 + np.exp(-x))

    def sigmoid_derivative(self, x: np.ndarray) -> np.ndarray:

        return x * (1 - x)
    
    def apply_dropout(self, layer_output: np.ndarray, training: bool = True) -> np.ndarray:

        if not training or self.dropout_rate == 0.0:
            return layer_output
        
        keep_probability = 1 - self.dropout_rate
        neuron_keep_pattern = np.random.binomial(1, keep_probability, size=layer_output.shape)
        return layer_output * neuron_keep_pattern / keep_probability

    def forward_pass(self, X: np.ndarray, training: bool = True) -> np.ndarray:

        self.hid_layer_input = np.dot(X, self.weight_hid_layer) + self.bias_hid_layer
        self.hid_layer_act_output = self.sigmoid(self.hid_layer_input)

        self.hid_layer_act_with_dropout = self.apply_dropout(self.hid_layer_act_output, training=training)
        self.output_layer_input = np.dot(self.hid_layer_act_with_dropout, self.weight_output_layer) + self.bias_output_layer
        self.output_layer_act_output = self.sigmoid(self.output_layer_input)
        return self.output_layer_act_output

    def backward_pass(self, X: np.ndarray, y: np.ndarray) -> None:

        no_of_sample = y.shape[0]

        prediction_error = self.output_layer_act_output - y

        diff_output_layer_act_output = prediction_error * self.sigmoid_derivative(self.output_layer_act_output)
        
        grad_weight_output_layer = (1/no_of_sample) * np.dot(self.hid_layer_act_with_dropout.T, diff_output_layer_act_output)
        grad_bias_output_layer = (1/no_of_sample) * np.sum(diff_output_layer_act_output, axis=0, keepdims=True)

        diff_hid_layer_act_output = np.dot(diff_output_layer_act_output, self.weight_output_layer.T)
        diff_hid_layer_input = diff_hid_layer_act_output * self.sigmoid_derivative(self.hid_layer_act_output)
        
        grad_weight_hid_layer = (1/no_of_sample) * np.dot(X.T, diff_hid_layer_input)
        grad_bias_hid_layer = (1/no_of_sample) * np.sum(diff_hid_layer_input, axis=0, keepdims=True)

        self.grads = {
            "weight_hid_layer": grad_weight_hid_layer,
            "bias_hid_layer": grad_bias_hid_layer,
            "weight_output_layer": grad_weight_output_layer,
            "bias_output_layer": grad_bias_output_layer
        }

    def update_parameters(self) -> None:

        params = {
            "weight_hid_layer": self.weight_hid_layer,
            "bias_hid_layer": self.bias_hid_layer,
            "weight_output_layer": self.weight_output_layer,
            "bias_output_layer": self.bias_output_layer
        }
        self.optimizer.apply_one_step_update(params, self.grads)
        self.weight_hid_layer = params["weight_hid_layer"]
        self.bias_hid_layer = params["bias_hid_layer"]
        self.weight_output_layer = params["weight_output_layer"]
        self.bias_output_layer = params["bias_output_layer"]

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 1000, verbose: int = 100) -> None:

        pbar = tqdm(range(epochs), desc="Training", unit="epoch")
        for epoch in pbar:
            output = self.forward_pass(X, training=True)
            self.backward_pass(X, y)
            self.update_parameters()
            loss = np.mean((output - y) ** 2)
            try:
                pbar.set_postfix({"loss": f"{loss:.6f}"})
            except Exception:
                pass
            if verbose and epoch % verbose == 0:
               pbar.write(f"Epoch {epoch}, Loss: {loss:.6f}")

    def score(self, X: np.ndarray, y: np.ndarray) -> float:

        y_pred = self.predict(X)
        return np.mean((y_pred - y) ** 2)

    def predict(self, X: np.ndarray) -> np.ndarray:

        return self.forward_pass(X, training=False)