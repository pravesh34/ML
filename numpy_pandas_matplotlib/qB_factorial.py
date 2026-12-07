import numpy as np

def factorial(n):
    if n < 0:
        raise ValueError("Use a nonnegative integer")
    # dtype=object keeps exact Python integers (no overflow for large n).
    return int(np.prod(np.arange(1, n+1, dtype=object), initial=1))

n = int(input("Enter integer: "))
print(factorial(n))
