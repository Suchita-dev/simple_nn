# Perceptron

A perceptron is the simplest type of neural network — a single-layer binary classifier. It makes decisions by weighing input features, summing them up, and passing through an activation function (usually step function).

## Steps

1. Takes multiple inputs
2. Multiplies each input with a corresponding weight
3. Sums them all and adds a bias
4. Passes the result through an activation function to produce output

```mermaid
flowchart LR
    A[Inputs] --> B[Weight Multiplication]
    B --> C[Sum + Bias]
    C --> D[Activation Function]
```

## Mathematical Representation

### Basic Equation

The fundamental perceptron equation can be written as:

```math
y = f(\sum_{i=1}^{n} w_i x_i + b)
```

**Components:**

- $y$ : output value
- $w_i$ : weights for each input
- $x_i$ : input features
- $b$ : bias term
- $f$ : activation function

### Activation Function

The step activation function is defined as:

```math
f(z) = \begin{cases} 
1 & \text{if } z \geq 0 \\
0 & \text{if } z < 0
\end{cases}
```

### Vector Notation

For more compact representation, we can use vector notation:

```math
y = f(\mathbf{w}^T\mathbf{x} + b)
```

**Where:**

- $\mathbf{w}$ : weight vector
- $\mathbf{x}$ : input vector
- $^T$ : transpose operation

# Feedforward Neural Network

The perceptron can be viewed as the simplest form of a feedforward neural network:

1. **Single Layer**: A perceptron is essentially a single-layer feedforward network
2. **Building Block**: Each neuron in a feedforward network operates like a perceptron:
   - Takes multiple inputs
   - Applies weights and bias
   - Passes through an activation function
3. **Multiple Layers**: Feedforward networks can have multiple layers of neurons, allowing for more complex decision boundaries
