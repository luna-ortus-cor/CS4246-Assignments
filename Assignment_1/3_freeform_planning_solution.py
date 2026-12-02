"""Assignment 1 - Problem 3 bonus free-form planning template.

* Group Member 1:
    - Name:Chan Ming Jun
    - Matric number:A0216465A

* Group Member 2:
    - Name:Jin Yiting
    - Matric number:A0170611U

* Group Member 3:
    - Name:Russell Ng
    - Matric number:A0213913M

* Group Member 4:
    - Name:Cheong Rui Feng
    - Matric number:A0273140R

Problem 3 uses exactly the same passenger schema, batching protocol, timing
model, and utility objective as Problem 2. Only the implementation method is
free: no HTN representation is required. The Python standard library, NumPy,
SciPy, OR-Tools, and PuLP are available in the grading environment. LLM tools
may assist development, but the submitted policy should not call a live LLM
API during grading.
"""

from __future__ import annotations

from itertools import islice
from numbers import Integral
from typing import Any, Sequence


REQUEST_KEYS = {"start", "goal", "deadline", "base_utility", "late_penalty"}


def validate_config(config: dict[str, Any]) -> None:
    """Validate the shared Problem 2/3 configuration schema."""
    required = {"num_levels", "elevator_start", "capacity", "requests"}
    if not isinstance(config, dict) or set(config) != required:
        raise ValueError(f"config must contain exactly these keys: {sorted(required)}")
    num_levels = config["num_levels"]
    elevator_start = config["elevator_start"]
    capacity = config["capacity"]
    requests = config["requests"]
    if not isinstance(num_levels, int) or isinstance(num_levels, bool) or num_levels < 1:
        raise ValueError("num_levels must be a positive integer")
    if (
        not isinstance(elevator_start, int)
        or isinstance(elevator_start, bool)
        or not 0 <= elevator_start < num_levels
    ):
        raise ValueError("elevator_start must name an existing floor")
    if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity < 1:
        raise ValueError("capacity must be a positive integer")
    if not isinstance(requests, (list, tuple)):
        raise ValueError("requests must be a list or tuple")
    for request in requests:
        if not isinstance(request, dict) or set(request) != REQUEST_KEYS:
            raise ValueError(
                "each request must contain exactly: start, goal, deadline, "
                "base_utility, late_penalty"
            )
        for key in REQUEST_KEYS:
            value = request[key]
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"request {key} must be an integer")
        if not 0 <= request["start"] < num_levels:
            raise ValueError("request start must name an existing floor")
        if not 0 <= request["goal"] < num_levels:
            raise ValueError("request goal must name an existing floor")
        if request["deadline"] < 0:
            raise ValueError("deadline must be non-negative")
        if request["base_utility"] <= 0:
            raise ValueError("base_utility must be positive")
        if request["late_penalty"] <= 0:
            raise ValueError("late_penalty must be positive")


def validate_order(config: dict[str, Any], order: Sequence[int]) -> list[int]:
    """Return a normalized permutation of every passenger index."""
    count = len(config["requests"])
    try:
        values = list(islice(iter(order), count + 1))
    except TypeError as error:
        raise ValueError("order must be an iterable of passenger indices") from error
    if (
        len(values) != count
        or any(not isinstance(x, Integral) or isinstance(x, bool) for x in values)
        or sorted(int(x) for x in values) != list(range(count))
    ):
        raise ValueError("order must contain every passenger index exactly once")
    return [int(x) for x in values]


def service_batches(
    config: dict[str, Any], order: Sequence[int]
) -> list[list[int]]:
    """Filter initially reached passengers and form deterministic batches."""
    order = validate_order(config, order)
    active = [
        index
        for index in order
        if config["requests"][index]["start"]
        != config["requests"][index]["goal"]
    ]
    capacity = config["capacity"]
    return [
        active[start : start + capacity]
        for start in range(0, len(active), capacity)
    ]


def evaluate_service_order(
    config: dict[str, Any], order: Sequence[int]
) -> dict[str, Any]:
    """Evaluate an order using the grader-owned Problem 2 timing rules."""
    validate_config(config)
    order = validate_order(config, order)
    batches = service_batches(config, order)
    floor = config["elevator_start"]
    elapsed = 0
    travel = 0
    completion = [0] * len(config["requests"])
    for batch in batches:
        for index in batch:
            target = config["requests"][index]["start"]
            distance = abs(floor - target)
            travel += distance
            elapsed += distance + 3
            floor = target
        for index in batch:
            target = config["requests"][index]["goal"]
            distance = abs(floor - target)
            travel += distance
            elapsed += distance + 2
            completion[index] = elapsed
            elapsed += 1
            floor = target
    utilities = [
        max(
            0,
            request["base_utility"]
            - request["late_penalty"]
            * max(0, time - request["deadline"]),
        )
        for request, time in zip(config["requests"], completion)
    ]
    return {
        "order": order,
        "batches": batches,
        "completion_times": completion,
        "utilities": utilities,
        "total_utility": sum(utilities),
        "sum_completion_time": sum(completion),
        "total_travel": travel,
        "finish_time": elapsed,
    }


# COPY-FLAG-1-START

import random as _random
import time as _time

_TIME_BUDGET = 1.35


def _prepare(config):
    """Split active/inactive passengers and flatten their fields into lists."""
    reqs = config["requests"]
    active, inactive = [], []
    for i, r in enumerate(reqs):
        (inactive if r["start"] == r["goal"] else active).append(i)
    S = [reqs[i]["start"] for i in active]
    G = [reqs[i]["goal"] for i in active]
    D = [reqs[i]["deadline"] for i in active]
    B = [reqs[i]["base_utility"] for i in active]
    P = [reqs[i]["late_penalty"] for i in active]
    return active, inactive, S, G, D, B, P


def _make_scorer(S, G, D, B, P, start_floor, cap):
    """Return a function giving total utility of a permutation of active indices.

    Mirrors the grader timing model: per batch, all pickups in order
    (distance + 3 each), then all dropoffs in order (distance + 2, stamp
    completion, then + 1).
    """
    m = len(S)

    def score(perm):
        floor = start_floor
        t = 0
        u = 0
        for b in range(0, m, cap):
            batch = perm[b:b + cap]
            for i in batch:
                t += abs(floor - S[i]) + 3
                floor = S[i]
            for i in batch:
                t += abs(floor - G[i]) + 2
                floor = G[i]
                late = t - D[i]
                if late > 0:
                    v = B[i] - P[i] * late
                    if v > 0:
                        u += v
                else:
                    u += B[i]
                t += 1
        return u

    return score


def _climb(perm, score, stop_at, best_u=None):
    """Swap + relocate hill climbing until a local optimum or the deadline."""
    m = len(perm)
    if best_u is None:
        best_u = score(perm)
    improved = True
    while improved:
        improved = False
        for a in range(m - 1):
            if _time.perf_counter() > stop_at:
                return perm, best_u
            for b in range(a + 1, m):
                perm[a], perm[b] = perm[b], perm[a]
                u = score(perm)
                if u > best_u:
                    best_u = u
                    improved = True
                else:
                    perm[a], perm[b] = perm[b], perm[a]
        for a in range(m):
            if _time.perf_counter() > stop_at:
                return perm, best_u
            item = perm[a]
            rest = perm[:a] + perm[a + 1:]
            for b in range(m):
                if b == a:
                    continue
                cand = rest[:b] + [item] + rest[b:]
                u = score(cand)
                if u > best_u:
                    best_u = u
                    perm = cand
                    improved = True
                    break
    return perm, best_u


def _seeds(S, D, B, P, start_floor):
    """Greedy starting orders from several urgency heuristics."""
    idx = list(range(len(S)))
    return [
        sorted(idx, key=lambda i: D[i]),
        sorted(idx, key=lambda i: (D[i], -P[i])),
        sorted(idx, key=lambda i: D[i] - abs(start_floor - S[i])),
        sorted(idx, key=lambda i: -P[i]),
        sorted(idx, key=lambda i: -B[i] / max(1, D[i])),
        sorted(idx, key=lambda i: (abs(start_floor - S[i]), D[i])),
    ]


def choose_service_order(config: dict[str, Any]) -> list[int]:
    """Return a service order maximising total utility.

    Inactive requests (start == goal) always complete at time 0 and collect
    full base utility, so they are a constant and are appended at the end.
    The active passengers are optimised by multi-start hill climbing with
    perturbation restarts, evaluated against an exact copy of the grader's
    timing and utility model.
    """
    stop_at = _time.perf_counter() + _TIME_BUDGET
    validate_config(config)

    active, inactive, S, G, D, B, P = _prepare(config)
    m = len(S)
    if m == 0:
        return list(range(len(config["requests"])))

    cap = config["capacity"]
    start_floor = config["elevator_start"]
    score = _make_scorer(S, G, D, B, P, start_floor, cap)

    best, best_u = None, -1
    for seed in _seeds(S, D, B, P, start_floor):
        perm, u = _climb(list(seed), score, stop_at)
        if u > best_u:
            best, best_u = perm, u
        if _time.perf_counter() > stop_at:
            break

    rng = _random.Random(20260915)
    while _time.perf_counter() < stop_at and m > 2:
        perm = list(best)
        for _ in range(rng.randint(2, max(2, m // 2))):
            a, b = rng.randrange(m), rng.randrange(m)
            perm[a], perm[b] = perm[b], perm[a]
        perm, u = _climb(perm, score, stop_at)
        if u > best_u:
            best, best_u = perm, u

    return [active[i] for i in best] + inactive

# COPY-FLAG-1-END


def main() -> None:
    config = {
        "num_levels": 5,
        "elevator_start": 2,
        "capacity": 2,
        "requests": [
            {"start": 0, "goal": 4, "deadline": 16,
             "base_utility": 100, "late_penalty": 8},
            {"start": 3, "goal": 1, "deadline": 12,
             "base_utility": 80, "late_penalty": 12},
        ],
    }
    order = choose_service_order(config)
    print("Service order:", order)
    print("Evaluation:", evaluate_service_order(config, order))


if __name__ == "__main__":
    main()
