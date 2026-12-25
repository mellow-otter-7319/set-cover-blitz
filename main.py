import os
import sys

sys.setrecursionlimit(10000)


def solve_instance(universe_size, subsets):
    """Exact minimum set cover for one instance.

    Essential-element reduction and dominated-subset removal first, then
    iterative-deepening DFS branching on the uncovered element with the
    fewest covering subsets. Pruning: a packing lower bound (elements no
    single subset covers two of each need their own subset), the largest
    subset size, and a memo of failed remaining-masks. Elements are
    relabelled by covering count so the lowest set bit is always a good
    branch/packing choice.
    """
    full_universe = (1 << universe_size) - 1
    covered_by_any = 0
    for subset in subsets:
        covered_by_any |= subset
    if covered_by_any != full_universe:
        return -1

    masks = sorted(set(s for s in subsets if s), key=lambda m: -m.bit_count())
    kept = []
    for mask in masks:
        if not any(mask & ~other == 0 for other in kept):
            kept.append(mask)
    masks = kept
    if masks[0] == full_universe:
        return 1

    # Elements covered by exactly one subset force that subset in.
    forced = 0
    remaining = full_universe
    while True:
        counts = {}
        cover_of = {}
        for mask in masks:
            rest = mask & remaining
            while rest:
                bit = rest & -rest
                element = bit.bit_length() - 1
                counts[element] = counts.get(element, 0) + 1
                cover_of[element] = mask
                rest ^= bit
        essential = [e for e, c in counts.items() if c == 1]
        if not essential:
            break
        for mask in {cover_of[e] for e in essential}:
            forced += 1
            remaining &= ~mask
        if remaining == 0:
            return forced
        masks = sorted(
            {m & remaining for m in masks if m & remaining},
            key=lambda m: -m.bit_count(),
        )
        kept = []
        for mask in masks:
            if not any(mask & ~other == 0 for other in kept):
                kept.append(mask)
        masks = kept

    # Compactly relabel the remaining elements by covering count.
    elements = []
    rest = remaining
    while rest:
        bit = rest & -rest
        elements.append(bit.bit_length() - 1)
        rest ^= bit
    counts = {e: 0 for e in elements}
    for mask in masks:
        for element in elements:
            if mask >> element & 1:
                counts[element] += 1
    elements.sort(key=lambda e: counts[e])
    position_of = {e: i for i, e in enumerate(elements)}
    size = len(elements)
    full = (1 << size) - 1
    masks = [
        sum(1 << position_of[e] for e in elements if mask >> e & 1)
        for mask in masks
    ]
    masks.sort(key=lambda m: -m.bit_count())

    covering = [[] for _ in range(size)]
    conflict = [0] * size
    for mask in masks:
        rest = mask
        while rest:
            bit = rest & -rest
            element = bit.bit_length() - 1
            covering[element].append(mask)
            conflict[element] |= mask
            rest ^= bit

    # Greedy cover: upper bound.
    uncovered = full
    upper = 0
    while uncovered:
        best = None
        best_gain = -1
        for mask in masks:
            gain = (mask & uncovered).bit_count()
            if gain > best_gain:
                best_gain = gain
                best = mask
        uncovered &= ~best
        upper += 1

    def packing_bound(rem):
        bound = 0
        while rem:
            element = (rem & -rem).bit_length() - 1
            bound += 1
            rem &= ~conflict[element]
        return bound

    max_size = masks[0].bit_count()
    lower = max(packing_bound(full), -(-size // max_size))
    if lower >= upper:
        return forced + upper

    failed = {}

    def can_cover(rem, depth):
        if rem == 0:
            return True
        if depth == 0:
            return False
        known = failed.get(rem)
        if known is not None and known >= depth:
            return False
        if rem.bit_count() > depth * max_size:
            failed[rem] = depth
            return False
        if depth > 1 and packing_bound(rem) > depth:
            failed[rem] = depth
            return False
        element = (rem & -rem).bit_length() - 1
        for mask in covering[element]:
            if can_cover(rem & ~mask, depth - 1):
                return True
        if known is None or depth > known:
            failed[rem] = depth
        return False

    for depth in range(lower, upper):
        if can_cover(full, depth):
            return forced + depth
    return forced + upper


def main():
    input_directory = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_directory = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    file_name = os.listdir(input_directory)[0]
    with open(os.path.join(input_directory, file_name), "rb") as handle:
        numbers = list(map(int, handle.read().split()))
    position = 1
    answers = []
    for _ in range(numbers[0]):
        universe_size = numbers[position]
        subset_count = numbers[position + 1]
        position += 2
        subsets = []
        for _ in range(subset_count):
            subset_size = numbers[position]
            position += 1
            mask = 0
            for element in numbers[position:position + subset_size]:
                mask |= 1 << element
            position += subset_size
            subsets.append(mask)
        answers.append(str(solve_instance(universe_size, subsets)))
    output_name = (
        file_name[:-3] + ".out" if file_name.endswith(".in") else file_name + ".out"
    )
    with open(os.path.join(output_directory, output_name), "w") as handle:
        handle.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
