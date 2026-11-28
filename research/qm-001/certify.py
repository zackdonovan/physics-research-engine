"""Exact finite-range commutator certificates. Python 3.10+, standard library."""
from collections import Counter, defaultdict, deque
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, product

AXES = (1, 2, 3)  # X, Y, Z
SQUARE = ((1, 0), (0, 1))
TRIANGLE = (*SQUARE, (1, 1))
PRIME = 65521


def add(u, v):
    return u[0] + v[0], u[1] + v[1]


def diameter(u, v, metric):
    x, y = u[0] - v[0], u[1] - v[1]
    return max(abs(x), abs(y), abs(x-y) if metric == "triangular" else 0)


def canonical(word):
    if not word:
        return ()
    x, y, _ = min(word)
    return tuple(sorted((a-x, b-y, axis) for a, b, axis in word))


def basis(radius, metric, weight=None):
    """Enumerate diameter-bounded supports, including disconnected ones."""
    origin = (0, 0)
    candidates = tuple(
        (x, y) for x, y in product(range(radius+1), range(-radius, radius+1))
        if (x, y) > origin and diameter(origin, (x, y), metric) <= radius
    )

    def supports(prefix, remaining):
        yield prefix
        if len(prefix) == weight:
            return
        for i, site in enumerate(remaining):
            eligible = tuple(v for v in remaining[i+1:]
                             if diameter(site, v, metric) <= radius)
            yield from supports((*prefix, site), eligible)

    yield ()
    for sites in supports((origin,), candidates):
        for labels in product(AXES, repeat=len(sites)):
            yield tuple((*site, label) for site, label in zip(sites, labels))


def bracket(term, word):
    """Return the phase divided by i and the product for anticommuting words."""
    labels = {(x, y): a for x, y, a in word}
    phase = 0
    for x, y, a in term:
        b = labels.get((x, y), 0)
        if a == b:
            del labels[x, y]
        else:
            labels[x, y] = a ^ b
            if b:
                phase += 1 if (a, b) in ((1, 2), (2, 3), (3, 1)) else -1
    phase %= 4
    if phase % 2:
        return 2-phase, tuple(sorted((*site, a) for site, a in labels.items()))
    return 0, ()


def commutator(word, terms, normalize):
    result = Counter()
    for term, coefficient in terms:
        sign, output = bracket(term, word)
        if sign:
            result[normalize(output)] += sign * coefficient
    return {row: a for row, a in result.items() if a}


def incident_terms(word, directions, couplings):
    edges = set()
    for x, y, _ in word:
        u = (x, y)
        for dx, dy in directions:
            edges.add((u, add(u, (dx, dy))))
            edges.add((add(u, (-dx, -dy)), u))
    for u, v in sorted(edges):
        for a, j in zip(AXES, couplings):
            if j:
                yield ((*u, a), (*v, a)), j


def expected(directions, couplings, radius):
    yield {(): 1}
    for a, b, c in ((1, 2, 3), (2, 3, 1), (3, 1, 2)):
        if couplings[b-1] == couplings[c-1]:
            yield {((0, 0, a),): 1}
    if radius:
        yield {canonical(((0, 0, a), (*v, a))): j
               for v in directions for a, j in zip(AXES, couplings) if j}


def verify_null_vectors(columns, vectors):
    for vector in vectors:
        image = Counter()
        for word, coefficient in vector.items():
            for row, value in columns[word].items():
                image[row] += coefficient * value
        assert not any(image.values()), vector
    # These vectors have nonempty, pairwise disjoint basis support.
    assert sum(map(len, vectors)) == len(set().union(*vectors))


def minor(columns, prime):
    """Column elimination. Ordered original pivot rows/columns specify a minor."""
    pivots = {}
    determinant = 1
    digest = sha256()
    for word, column in columns.items():
        residual = {row: value % prime for row, value in column.items() if value % prime}
        while residual:
            row = min(residual)
            value = residual[row]
            if row not in pivots:
                determinant = determinant * value % prime
                inverse = pow(value, -1, prime)
                pivots[row] = {r: a * inverse % prime for r, a in residual.items()}
                digest.update(repr((row, word)).encode() + b"\n")
                break
            for r, a in pivots[row].items():
                entry = (residual.get(r, 0) - value * a) % prime
                if entry:
                    residual[r] = entry
                else:
                    residual.pop(r, None)
    return len(pivots), determinant, digest.hexdigest()


def word_diameter(word, metric):
    return max((diameter(u, v, metric)
                for u, v in combinations([item[:2] for item in word], 2)), default=0)


def xy_candidate(couplings):
    """Same-axis endpoints at distance two, with Z at a shared neighbor."""
    neighbors = sorted((*TRIANGLE, *((-x, -y) for x, y in TRIANGLE)))
    return {
        canonical(((*u, a), (0, 0, 3), (*v, a))): couplings[a-1]
        for u, v in combinations(neighbors, 2)
        if diameter(u, v, "triangular") == 2
        for a in (1, 2)
    }


def projected_components(projected):
    """Prune singleton rows, then test the surviving two-term equations."""
    rows = defaultdict(dict)
    for word, column in projected.items():
        for row, value in column.items():
            rows[row][word] = value
    active = set(projected)
    queue = deque(row for row, terms in rows.items() if len(terms) == 1)
    while queue:
        row = queue.popleft()
        if len(rows[row]) != 1:
            continue
        word = next(iter(rows[row]))
        active.remove(word)
        for out in projected[word]:
            del rows[out][word]
            if len(rows[out]) == 1:
                queue.append(out)
    surviving_rows = sum(bool(terms) for terms in rows.values())
    assert all(len(terms) in (0, 2) for terms in rows.values())
    components = []
    while active:
        seed = min(active)
        values = {seed: Fraction(1)}
        pending = [seed]
        consistent = True
        for word in pending:
            for row in projected[word]:
                terms = rows[row]
                other = next(key for key in terms if key != word)
                value = -values[word] * Fraction(terms[word], terms[other])
                if other in values:
                    consistent &= values[other] == value
                else:
                    values[other] = value
                    pending.append(other)
        active.difference_update(values)
        components.append((len(values), consistent))
    assert surviving_rows == 84 and sorted(components) == [(18, False), (18, True)]
    print("  after singleton elimination", surviving_rows, "rows; components", components)



def check_xy_obstruction(columns, projected, couplings):
    candidate = xy_candidate(couplings)
    assert len(candidate) == 18
    verify_null_vectors(projected, [candidate])
    witness = ((0, 0, 1), (0, 1, 1), (0, 2, 1), (1, 1, 2))
    amplitude = sum(c * columns[w].get(witness, 0) for w, c in candidate.items())
    assert amplitude == couplings[0] * couplings[1]
    assert all(witness not in columns[w] for w in basis(1, "triangular"))
    print("  XY growth kernel vector verified over Z; obstruction coefficient", amplitude)



def run(metric, directions, radius, couplings, weight=None):
    columns = {word: commutator(word, incident_terms(word, directions, couplings), canonical)
               for word in basis(radius, metric, weight)}
    vectors = list(expected(directions, couplings, radius))
    verify_null_vectors(columns, vectors)
    rank, det, digest = minor(columns, PRIME)
    assert rank + len(vectors) == len(columns)
    rows = set().union(*(set(column) for column in columns.values()))
    print(metric, radius, weight, couplings, len(columns), len(rows),
          rank, len(vectors), det, digest, flush=True)
    if radius and weight is None:
        top = {word: {row: value for row, value in column.items()
                      if word_diameter(row, metric) > radius}
               for word, column in columns.items() if word_diameter(word, metric) == radius}
        degrees = Counter(row for col in top.values() for row in col)
        projected_rank, _, _ = minor(top, PRIME)
        print("  outside-range block", len(top), len(top)-projected_rank,
              "maximum nullity over Q", dict(sorted(Counter(degrees.values()).items())),
              "row degrees", flush=True)
        if metric == "triangular" and radius == 2 and not couplings[2]:
            assert len(top) - projected_rank == 1
            check_xy_obstruction(columns, top, couplings)
            if couplings == (2, 3, 0):
                projected_components(top)


def main():
    print("metric range weight-cap couplings columns rows rank nullity det-mod-65521 pivot-sha256")
    cases = ((2, 3, 0), (1, 1, 0), (2, 3, 5), (2, 2, 5), (1, 1, 1), (2, -2, 0))
    for radius in range(3):
        for couplings in cases[:3]:
            run("square", SQUARE, radius, couplings, weight=3 if radius == 2 else None)
        for couplings in cases:
            run("triangular", TRIANGLE, radius, couplings)
    for couplings in cases[:3]:
        run("triangular", TRIANGLE, 3, couplings, weight=3)


if __name__ == "__main__":
    main()
