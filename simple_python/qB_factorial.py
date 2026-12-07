def factorial(n):
    if n < 0:
        raise ValueError("Use a nonnegative integer")
    result = 1
    for i in range(2, n + 1):
        result *= i
    return result

n = int(input("Enter integer: "))
print(factorial(n))
