import math

def sample_var_std(x):
    count = len(x)
    total = 0.0
    for value in x:
        total += value
    mean = total / count

    squared_deviations = 0.0
    for value in x:
        squared_deviations += (value - mean) ** 2
    variance = squared_deviations / (count - 1)
    standard_deviation = math.sqrt(variance)
    return {"variance": variance, "standard_deviation": standard_deviation}
