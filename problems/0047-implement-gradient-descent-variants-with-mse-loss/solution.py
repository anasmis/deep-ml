import numpy as np

def gradient_descent(X, y, weights, learning_rate, n_epochs, batch_size=1, method='batch'):
    """
    Perform gradient descent optimization.
    
    Args:
        X: Feature matrix of shape (m, n)
        y: Target values of shape (m,)
        weights: Initial weights of shape (n,)
        learning_rate: Step size for gradient descent
        n_epochs: Number of complete passes through the dataset
        batch_size: Size of batches for mini-batch gradient descent (default: 1)
        method: Type of gradient descent ('batch', 'stochastic', or 'mini_batch')
    
    Returns:
        Optimized weights
    """
    # Your code here
    m = len(y)
    w = weights.copy().astype(float)
    match method:
        case "batch":
            for _ in range(n_epochs):
                pred = X @ w 
                errors = pred - y 
                grad = (2/m) * ( X.T @ errors)
                w -= learning_rate * grad
        case "stochastic":
            for _ in range(n_epochs):
                for i in range(m):
                    xi = X[i:i+1]
                    yi = y[i:i+1]
                    pred = xi @ w 
                    errors = pred - yi
                    grad = (2/len(yi)) * ( xi.T @ errors)
                    w -= learning_rate * grad
        case "mini_batch":
            for _ in range(n_epochs):
                for i in range(0, m, batch_size):
                    xi = X[i:i+batch_size]
                    yi = y[i:i+batch_size]
                    pred = xi @ w 
                    errors = pred - yi
                    grad = (2/len(yi)) * ( xi.T @ errors)
                    w -= learning_rate * grad
    return w
