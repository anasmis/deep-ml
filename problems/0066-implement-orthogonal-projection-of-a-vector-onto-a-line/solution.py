
def orthogonal_projection(v, L):
    """
    Compute the orthogonal projection of vector v onto line L.

    :param v: The vector to be projected
    :param L: The line vector defining the direction of projection
    :return: List representing the projection of v onto L
    """
    import numpy as np

    vec = np.array(L)
    line = np.array(v)
    res = line.dot(vec) / vec.dot(vec) * vec
    return res