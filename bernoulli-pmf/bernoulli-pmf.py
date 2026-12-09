import numpy as np

def bernoulli_pmf_and_moments(x: list, p: float) -> dict:
    """
    Returns a dictionary with pmf, mean, and variance.
    """
    return {"pmf":[1-p if not x[i] else p for i in range(len(x))], "mean":p, "variance": p*(1-p)}