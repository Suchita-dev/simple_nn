
# Deep Learning from Scratch


I am working on this project to learn deep learning by means of hands-on coding. This repository is my journey to understand and build deep learning concepts from scratch.

---

## 🚀 Motivation
This project is built to **demystify deep learning** by implementing neural networks and optimizers from scratch, without relying on high-level frameworks. It is ideal for learners who want to understand the inner workings of neural networks and experiment with their own ideas.

## 📁 Project Structure

- `simple_nn/` — Minimal neural network library (core code)
- `main.py` — Example usage and training script
- `pyproject.toml` — Project metadata and dependencies
- `README.md` — Project documentation (this file)

## ✨ Features

- Feedforward neural network with one hidden layer
- Customizable architecture (input, hidden, output sizes)
- Multiple optimizers: SGD, Momentum, Adagrad, RMSprop, Adam
- Dropout regularization support
- Minimal dependencies (`numpy`, `tqdm`)
- Clean, readable code for learning and extension


## 🛠️ Installation & Setup

1. **Clone the repository:**
	```bash
	git clone https://github.com/your-username/deep-learning.git
	cd deep-learning
	```

2. **(Recommended) Create and activate a virtual environment:**
	```bash
	python3 -m venv .venv
	source .venv/bin/activate
	```

3. **Install dependencies:**
	- If you use [uv](https://github.com/astral-sh/uv) (recommended):
	  ```bash
	  uv pip install --all
	  ```
	- Or, with pip:
	  ```bash
	  pip install -r requirements.txt
	  ```

All dependencies are listed in `pyproject.toml` and `requirements.txt` for compatibility.

## 🧑‍💻 Usage Example

See `main.py` for a runnable example. Here is a quick start:

```python
import numpy as np
from simple_nn import SimpleNeuralNetwork

# Generate toy data
X = np.random.rand(100, 2)
y = np.sum(X, axis=1, keepdims=True)

# Initialize and train the network
nn = SimpleNeuralNetwork(input_size=2, hidden_size=4, output_size=1, optimizer="adam", learning_rate=0.01)
nn.fit(X, y, epochs=500)

# Evaluate
print("MSE:", nn.score(X, y))
```

## 🤝 Contributing

Contributions, suggestions, and issues are welcome! Please open an issue or submit a pull request.

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---
Happy learning and coding!
