def palindrome(n):
    if n < 0:
        return False
    original = n
    reverse = 0
    while n:
        reverse = reverse * 10 + n % 10
        n //= 10
    return original == reverse

n = int(input("Enter integer: "))
print(palindrome(n))
