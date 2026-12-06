# ==================== SHARED METRICS ====================
def metrics(Y, P):
    labels = sorted(set(Y + P))
    accuracy = sum(y == p for y, p in zip(Y, P))/len(Y)
    precision = recall = f1 = 0
    for cls in labels:
        TP = FP = FN = 0
        for y, p in zip(Y, P):
            if y == cls and p == cls:
                TP += 1
            elif y != cls and p == cls:
                FP += 1
            elif y == cls and p != cls:
                FN += 1
        pre = TP/(TP+FP) if TP+FP else 0
        rec = TP/(TP+FN) if TP+FN else 0
        precision += pre
        recall += rec
        f1 += 2*pre*rec/(pre+rec) if pre+rec else 0
    n = len(labels)
    return accuracy, precision/n, recall/n, f1/n

# ==================== METRICS CALL ====================
for name, P in results:
    print(name)
    print("Predictions:", P)
    actual = [y for y in Y_test if y is not None]
    predicted = [p for y, p in zip(Y_test, P) if y is not None]
    if actual:
        print("Accuracy, macro precision, recall, F1:", metrics(actual, predicted))
    else:
        print("No test labels; metrics cannot be calculated.")
