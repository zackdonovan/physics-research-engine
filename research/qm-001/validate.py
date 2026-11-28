"""Independent enumeration and exact computational-basis matrix checks."""
from collections import Counter
from itertools import combinations, product

from certify import AXES, SQUARE, TRIANGLE, basis, canonical, commutator, incident_terms

# 65537 is prime and 256^2 = -1 mod 65537. All operations below use integers.
P = 65537
I = 256


def tensor_matrix(labels):
    """Construct the actual spin matrix from the four single-spin matrices."""
    matrices = (
        ((1, 0), (0, 1)),
        ((0, 1), (1, 0)),
        ((0, -I), (I, 0)),
        ((1, 0), (0, -1)),
    )
    matrix = [[1]]
    for label in labels:
        local = matrices[label]
        size = 2 * len(matrix)
        matrix = [[matrix[r//2][c//2] * local[r%2][c%2] % P
                   for c in range(size)] for r in range(size)]
    return matrix


def multiply(left, right):
    size = len(left)
    return [[sum(left[r][k] * right[k][c] for k in range(size)) % P
             for c in range(size)] for r in range(size)]


def spin_check(sites, directions, couplings):
    matrices = {}
    for labels in product(range(4), repeat=len(sites)):
        word = tuple((*site, a) for site, a in zip(sites, labels) if a)
        matrices[word] = tensor_matrix(labels)
    terms = [
        (((*u, a), (*v, a)), j)
        for u, v in combinations(sites, 2)
        if (v[0]-u[0], v[1]-u[1]) in directions
        for a, j in zip(AXES, couplings) if j
    ]
    size = 2**len(sites)
    h = [[sum(j * matrices[term][r][c] for term, j in terms) % P
          for c in range(size)] for r in range(size)]
    for word, q in matrices.items():
        left, right = multiply(h, q), multiply(q, h)
        image = commutator(word, terms, tuple)
        for r, c in product(range(size), repeat=2):
            predicted = sum(2*I*j*matrices[out][r][c] for out, j in image.items())
            assert (left[r][c]-right[r][c]-predicted) % P == 0, (word, r, c)
    print("matrix validation", len(sites), directions, couplings, len(matrices))


def brute_basis(radius, triangular):
    # The coordinate minima give a unique box anchor, even if the corner is absent.
    sites = tuple(product(range(radius+1), repeat=2))
    words = {()}
    for n in range(1, len(sites)+1):
        for support in combinations(sites, n):
            if min(x for x, _ in support) or min(y for _, y in support):
                continue
            diag = [x-y for x, y in support]
            if triangular and max(diag)-min(diag) > radius:
                continue
            for colors in product(AXES, repeat=n):
                words.add(canonical(tuple((*site, a) for site, a in zip(support, colors))))
    return words


def torus_check(couplings):
    """Compare orbit reduction with explicit translation and bond sums."""
    length = 5
    shifts = tuple(product(range(length), repeat=2))

    def translate(word, dx, dy):
        return tuple(sorted(((x+dx) % length, (y+dy) % length, a) for x, y, a in word))

    terms = [(translate(((0, 0, a), (*v, a)), x, y), j)
             for x, y in shifts for v in TRIANGLE
             for a, j in zip(AXES, couplings) if j]
    for word in basis(1, "triangular"):
        reference = Counter()
        for dx, dy in shifts:
            reference.update(commutator(translate(word, dx, dy), terms, tuple))
        image = commutator(word, incident_terms(word, TRIANGLE, couplings), canonical)
        lifted = Counter()
        for out, coefficient in image.items():
            for dx, dy in shifts:
                lifted[translate(out, dx, dy)] += coefficient
        assert {row: j for row, j in reference.items() if j} == dict(lifted)
    print("explicit periodic orbit validation", length, couplings, 85)


if __name__ == "__main__":
    for metric in ("square", "triangular"):
        for radius in range(3):
            reference = brute_basis(radius, metric == "triangular")
            actual = list(basis(radius, metric))
            assert len(actual) == len(reference) and set(actual) == reference
            print("basis validation", metric, radius, len(actual))
    for couplings in ((2, 3, 0), (1, 1, 0), (2, 3, 5)):
        spin_check(((0, 0), (0, 1), (1, 1)), TRIANGLE, couplings)
        spin_check(((0, 0), (0, 1), (1, 0), (1, 1)), TRIANGLE, couplings)
        spin_check(((0, 0), (0, 1), (1, 0), (1, 1)), SQUARE, couplings)
    torus_check((2, 3, 0))
    torus_check((2, 3, 5))
