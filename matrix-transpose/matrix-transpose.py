import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    # Write code here
    n,m = len(A), len(A[0])
    transposed = [[0]*n for _ in range(m)]
    for i in range(n):
        for j in range(m):
            transposed[j][i] = A[i][j]

    return transposed
