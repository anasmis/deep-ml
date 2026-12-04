def step(position, slope, step_size):
    # position: where you stand, a number on a line
    # slope: how steeply the ground rises to the right here
    # step_size: how bold your steps are
    # return where your next step should land
    import math
    return min(abs(position + slope * step_size), abs( position - step_size * slope))
