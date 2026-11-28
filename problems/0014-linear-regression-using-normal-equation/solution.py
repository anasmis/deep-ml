import numpy as np
def linear_regression_normal_equation(X: list[list[float]], y: list[float]) -> list[float]:
    # Convert to numpy arrays
    X = np.array(X, dtype=float)
    y = np.array(y, dtype=float)

    # Add intercept column (bias term)

    # Normal equation: theta = (X.T @ X)^-1 @ X.T @ y
    theta = np.linalg.pinv(X.T @ X) @ X.T @ y

    # Round coefficients
    return np.round(theta, 4).tolist()