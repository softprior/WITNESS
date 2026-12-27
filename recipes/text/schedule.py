"""Use the same examples and budgets for independent and paired training."""

import random


def build_schedule(n_pairs: int, args) -> list[list[int]] | list[list[tuple[int, bool]]]:
    size, micro = args.pairs_per_step, args.micro_batch_pairs
    if size <= 0 or micro <= 0 or args.epochs <= 0 or args.max_steps < 0:
        raise ValueError("Expected positive batch sizes and epochs, and nonnegative max_steps")
    if size % micro:
        raise ValueError("pairs_per_step must be divisible by micro_batch_pairs")
    if n_pairs < size:
        raise ValueError("At least one complete optimizer step is required")
    rng = random.Random(args.seed)
    schedule = []
    if args.arm == "native-sft":
        for _ in range(args.epochs):
            rows = [(i, neg) for i in range(n_pairs) for neg in (False, True)]
            rng.shuffle(rows)
            views = 2 * size
            schedule.extend(rows[s : s + views] for s in range(0, len(rows) - views + 1, views))
        return schedule
    for _ in range(args.epochs):
        order = list(range(n_pairs))
        rng.shuffle(order)
        schedule.extend(order[s : s + size] for s in range(0, n_pairs - size + 1, size))
    return schedule[: args.max_steps] if args.max_steps else schedule
