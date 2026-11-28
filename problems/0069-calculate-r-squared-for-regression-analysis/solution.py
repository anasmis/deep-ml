
import numpy as np

def r_squared(y_true, y_pred):
    # Write your code here
    lazy = y_true.mean()
    res = np.sum( (y_true - y_pred)**2 )
    tot = np.sum( (y_true - lazy)**2 )
    
    return 1 - res/tot

