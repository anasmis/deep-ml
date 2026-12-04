import numpy as np

def numerical_gradient_check(f, x, analytical_grad, epsilon=1e-7):
    """
    Perform numerical gradient checking using centered finite differences.
    
    Args:
        f: A function that takes a numpy array and returns a scalar
        x: numpy array, the point at which to check gradient
        analytical_grad: numpy array, the analytically computed gradient
        epsilon: float, small value for finite difference approximation
    
    Returns:
        tuple: (numerical_grad, relative_error)
    """
    x = x.astype(float)
    num_grad = np.zeros_like(x)
    
    # Iterate over every index in x (works for 1D, 2D, or N-D arrays)
    it = np.nditer(x, flags=['multi_index'], op_flags=['readwrite'])
    while not it.finished:
        idx = it.multi_index
        orig_val = x[idx]
        
        # Evaluate f(x + epsilon)
        x[idx] = orig_val + epsilon
        f_plus = f(x)
        
        # Evaluate f(x - epsilon)
        x[idx] = orig_val - epsilon
        f_minus = f(x)
        
        # Restore original value and compute centered difference
        x[idx] = orig_val
        num_grad[idx] = (f_plus - f_minus) / (2 * epsilon)
        
        it.iternext()
        
    # Compute relative error using L2 norms
    numerator = np.linalg.norm(num_grad - analytical_grad)
    denominator = np.linalg.norm(num_grad) + np.linalg.norm(analytical_grad)
    
    # Avoid division by zero if both gradients are 0
    relative_error = numerator / denominator if denominator != 0 else 0.0
    
    return (num_grad, relative_error)