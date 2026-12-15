
def custom_permutations(data, r):
    if r == 0:
        return [[]]
    permutations = []
    for i, elem in enumerate(data):
        for p in custom_permutations(data[:i] + data[i+1:], r-1):
            permutations.append([elem] + p)

    return permutations

def custom_combinations(data, r):
    if r == 0:
        return [[]]
    if len(data) < r:
        return []
    combinations = []
    for i, elem in enumerate(data):
        for c in custom_combinations(data[i+1:], r-1):
            combinations.append([elem] + c)
    return combinations