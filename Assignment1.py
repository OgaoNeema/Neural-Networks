import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple

# Set a random seed for reproducibility
np.random.seed(42)

# PERCEPTRON
class Perceptron:
    """
    Rosenblatt's Perceptron - Single-layer neural network with hard limiter.

    Key formulas:
        v = w^T x + b
        y = sgn(v) (activation)
        w(n+1) = w(n) + η [d(n) - y(n)] x(n) (updating weights)

    """

    def __init__(self, n_inputs: int, learning_rate: float = 0.1,
                 max_epochs: int = 100, use_bias: bool = True):
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.use_bias = use_bias

        # Weight vector includes bias as w[0] if use_bias=True
        self.n_weights = n_inputs + (1 if use_bias else 0)
        # Initialize with small random values
        self.weights = np.random.randn(self.n_weights) * 0.01

        # For storing training history
        self.epoch_errors_ = []

    def _add_bias(self, X: np.ndarray) -> np.ndarray:
        if self.use_bias:
            return np.c_[np.ones(X.shape[0]), X]
        return X

    def activation(self, v: np.ndarray) -> np.ndarray:
        return np.where(v >= 0, 1, -1)

    def predict(self, X: np.ndarray) -> np.ndarray:
        # Predict output for given inputs.

        X_with_bias = self._add_bias(X)
        v = np.dot(X_with_bias, self.weights)
        return self.activation(v)

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'Perceptron':
        X_with_bias = self._add_bias(X)

        for epoch in range(self.max_epochs):
            epoch_errors = 0

            # For each pattern
            for i in range(len(X)):
                # Forward pass
                v = np.dot(X_with_bias[i], self.weights)
                y_pred = self.activation(v)

                error = y[i] - y_pred

                # Update weights (when error != 0)
                if error != 0:
                    self.weights += self.learning_rate * error * X_with_bias[i]
                    epoch_errors += 1

            # Track errors per epoch
            self.epoch_errors_.append(epoch_errors)

            # stopping if all patterns correctly classified
            if epoch_errors == 0:
                print(f"Perceptron converged at epoch {epoch + 1}")
                break

        return self

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        predictions = self.predict(X)
        return np.mean(predictions == y) * 100


# ADALINE (LMS ALGORITHM)
class Adaline:
    """
    Adaptive Linear Neuron (Adaline) using LMS algorithm.

    Key formulas:
        y_linear = w^T x (linear output before activation)
        e(n) = d(n) - w^T(n)x(n) (error signal)
        w(n+1) = w(n) + η x(n) e(n) (LMS weight update)

    """

    def __init__(self, n_inputs: int, learning_rate: float = 0.01,
                 max_epochs: int = 100, tolerance: float = 1e-5,
                 use_bias: bool = True):
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.tolerance = tolerance
        self.use_bias = use_bias

        self.n_weights = n_inputs + (1 if use_bias else 0)
        # Initialize weights to small random values
        self.weights = np.random.randn(self.n_weights) * 0.01

        # Training history
        self.cost_ = []  # Mean squared error per epoch

    def _add_bias(self, X: np.ndarray) -> np.ndarray:
        if self.use_bias:
            return np.c_[np.ones(X.shape[0]), X]
        return X

    def net_input(self, X: np.ndarray) -> np.ndarray:
        X_with_bias = self._add_bias(X)
        return np.dot(X_with_bias, self.weights)

    def activation(self, v: np.ndarray) -> np.ndarray:
        return np.where(v >= 0, 1, -1)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.activation(self.net_input(X))

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'Adaline':
        X_with_bias = self._add_bias(X)

        for epoch in range(self.max_epochs):
            # Compute linear outputs and errors for all samples
            outputs_linear = np.dot(X_with_bias, self.weights)
            errors = y - outputs_linear

            # LMS weight update
            self.weights += self.learning_rate * np.dot(X_with_bias.T, errors)

            # Compute mean squared error
            mse = np.mean(errors ** 2) / 2
            self.cost_.append(mse)

            # Check for convergence
            if epoch > 0 and abs(self.cost_[-1] - self.cost_[-2]) < self.tolerance:
                print(f"Adaline converged at epoch {epoch + 1}")
                break

        return self

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        predictions = self.predict(X)
        return np.mean(predictions == y) * 100


# DATA GENERATION FOR AND & OR GATES

def generate_logic_data(gate_type: str) -> Tuple[np.ndarray, np.ndarray]:
    # 
    #     X: Input patterns (4 x 2) for all 4 binary combinations
    #     y: Target outputs (+1 for True, -1 for False)
    # 

    X = np.array([
        [-1, -1],  # (0, 0)
        [-1,  1],  # (0, 1)
        [ 1, -1],  # (1, 0)
        [ 1,  1]   # (1, 1)
    ])

    # Target values based on gate type
    if gate_type.upper() == 'AND':
        # AND gate: output +1 only when both inputs are +1
        y = np.array([-1, -1, -1, 1])
    elif gate_type.upper() == 'OR':
        # OR gate: output +1 when at least one input is +1
        y = np.array([-1, 1, 1, 1])
    else:
        raise ValueError("gate_type must be 'AND' or 'OR'")

    return X, y


# VISUALIZATIONS
def plot_decision_boundary(model, X: np.ndarray, y: np.ndarray,
                           title: str, model_name: str):
    plt.figure(figsize=(8, 6))

    # Create mesh grid for decision boundary
    x_min, x_max = -1.5, 1.5
    y_min, y_max = -1.5, 1.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                         np.linspace(y_min, y_max, 200))

    # Predict for each point in mesh
    X_mesh = np.c_[xx.ravel(), yy.ravel()]
    Z = model.predict(X_mesh)
    Z = Z.reshape(xx.shape)

    # Plot decision regions and boundary
    plt.contourf(xx, yy, Z, alpha=0.25, levels=[-1, 0, 1], colors=['lightcoral', 'lightblue'])
    plt.contour(xx, yy, Z, levels=[0], colors='black', linewidths=1.2)

    # Plot data points
    colors = ['red' if label == -1 else 'green' for label in y]
    plt.scatter(X[:, 0], X[:, 1], c=colors, s=120, edgecolors='black', linewidths=1.2)

    plt.xlabel('x1', fontsize=12)
    plt.ylabel('x2', fontsize=12)
    plt.title(f'{title} - {model_name} Decision Boundary', fontsize=14)
    plt.grid(True, alpha=0.3)

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='green', edgecolor='black', label='Class +1 (True)'),
        Patch(facecolor='red', edgecolor='black', label='Class -1 (False)'),
        Patch(facecolor='lightblue', edgecolor='black', label='Decision Region +1'),
        Patch(facecolor='lightcoral', edgecolor='black', label='Decision Region -1')
    ]
    plt.legend(handles=legend_elements, loc='upper left')

    plt.axis('equal')
    plt.tight_layout()
    plt.show()


def plot_training_history(perceptron: Perceptron, adaline: Adaline, gate: str):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Perceptron errors
    ax1.plot(perceptron.epoch_errors_, 'b-o', linewidth=1, markersize=6)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Number of Misclassifications', fontsize=12)
    ax1.set_title(f'Perceptron Training - {gate} Gate', fontsize=14)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(bottom=0)

    # Adaline MSE
    ax2.plot(adaline.cost_, 'r-', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Mean Squared Error (MSE)', fontsize=12)
    ax2.set_title(f'Adaline (LMS) Training - {gate} Gate', fontsize=14)
    ax2.grid(True, alpha=0.3)
    if len(adaline.cost_) > 0:
        ax2.set_yscale('log')

    plt.tight_layout()
    plt.show()


def main():

    print("=" * 60)
    print("Assignment 1: Perceptron and Adaline for AND & OR Gates")
    print("=" * 60)

    results = {}

    for gate in ['AND', 'OR']:
        print(f"\n-- {gate} Gate --")

        # Generate data
        X, y = generate_logic_data(gate)
        print(f"Inputs:\n{X}")
        print(f"\nTarget outputs: {y}")

        # 1. Perceptron
        print(f"\n(i) Perceptron\n")
        perceptron = Perceptron(n_inputs=2, learning_rate=0.1,
                                max_epochs=20, use_bias=True)
        perceptron.fit(X, y)

        # Predict and evaluate
        y_pred_perceptron = perceptron.predict(X)
        accuracy_perceptron = perceptron.score(X, y)

        print(f"Learned weights: {perceptron.weights}")
        print(f"Predictions: {y_pred_perceptron}")
        print(f"Accuracy: {accuracy_perceptron:.1f}%")
        print(f"Trained for {len(perceptron.epoch_errors_)} epochs")

        # 2. Adaline
        print(f"\n(ii) Adaline\n")
        adaline = Adaline(n_inputs=2, learning_rate=0.01,
                          max_epochs=100, tolerance=1e-6, use_bias=True)
        adaline.fit(X, y)

        # Predict and evaluate
        y_pred_adaline = adaline.predict(X)
        accuracy_adaline = adaline.score(X, y)

        print(f"Learned weights: {adaline.weights}")
        print(f"Predictions: {y_pred_adaline}")
        print(f"Accuracy: {accuracy_adaline:.1f}%")
        print(f"Final MSE: {adaline.cost_[-1]:.6f}" if adaline.cost_ else "Final MSE: N/A")

        # Store results
        results[gate] = {
            'perceptron': {'accuracy': accuracy_perceptron,
                           'weights': perceptron.weights,
                           'epoch_errors': perceptron.epoch_errors_},
            'adaline': {'accuracy': accuracy_adaline,
                        'weights': adaline.weights,
                        'mse': adaline.cost_}
        }

        # Plot decision boundaries
        plot_decision_boundary(perceptron, X, y, gate, "Perceptron")
        plot_decision_boundary(adaline, X, y, gate, "Adaline")

        # Plot training history
        plot_training_history(perceptron, adaline, gate)

    # final summary
    print("\n" + "-" * 60)
    print("SUMMARY OF RESULTS")
    print("-" * 60)
    print(f"{'Gate':<8} {'Model':<12} {'Accuracy':<12} {'Final Weights'}")
    print("-" * 60)
    for gate, gate_results in results.items():
        print(f"{gate:<8} {'Perceptron':<12} {gate_results['perceptron']['accuracy']:.1f}%"
              f"        {np.round(gate_results['perceptron']['weights'], 4)}")
        print(f"{gate:<8} {'Adaline':<12} {gate_results['adaline']['accuracy']:.1f}%"
              f"        {np.round(gate_results['adaline']['weights'], 4)}")
        print("-" * 60)


if __name__ == "__main__":
    main()