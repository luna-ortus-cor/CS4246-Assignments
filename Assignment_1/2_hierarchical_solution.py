"""Assignment 1 - Problem 2 hierarchical-planning submission template.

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
"""

from __future__ import annotations

from itertools import islice
from numbers import Integral
from typing import Any, Sequence

from unified_planning.model.htn import HierarchicalProblem, Method
from unified_planning.shortcuts import (
    BoolType,
    Equals,
    Fluent,
    InstantaneousAction,
    Not,
    Object,
    OneshotPlanner,
    UserType,
)


# The representation below is fixed. Hidden tests change values, not the schema.
# Each request is a dictionary with exactly these five keys.
REQUEST_KEYS = {"start", "goal", "deadline", "base_utility", "late_penalty"}


def validate_config(config: dict[str, Any]) -> None:
    """Validate the public Problem 2 configuration schema."""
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
    """Return a normalized passenger permutation, safely rejecting bad iterables."""
    passenger_count = len(config["requests"])
    try:
        values = list(islice(iter(order), passenger_count + 1))
    except TypeError as error:
        raise ValueError("order must be an iterable of passenger indices") from error
    if (
        len(values) != passenger_count
        or any(
            not isinstance(index, Integral) or isinstance(index, bool)
            for index in values
        )
        or sorted(int(index) for index in values) != list(range(passenger_count))
    ):
        raise ValueError("order must contain every passenger index exactly once")
    return [int(index) for index in values]


def service_batches(config: dict[str, Any], order: Sequence[int]) -> list[list[int]]:
    """Split active passengers into consecutive capacity-sized batches."""
    order = validate_order(config, order)
    active = [
        index
        for index in order
        if config["requests"][index]["start"]
        != config["requests"][index]["goal"]
    ]
    capacity = config["capacity"]
    return [active[start : start + capacity] for start in range(0, len(active), capacity)]


def evaluate_service_order(config: dict[str, Any], order: Sequence[int]) -> dict[str, Any]:
    """Replay deterministic capacity batches using the external time model.

    Moving from floor ``a`` to floor ``b`` takes ``abs(a - b)`` time units.
    For each batch, all passengers board in order before anyone exits; they then
    exit in the same order. Opening, closing, loading, and unloading each take
    one time unit. Completion is measured immediately after unloading.
    """
    validate_config(config)
    order = validate_order(config, order)
    batches = service_batches(config, order)
    passenger_count = len(config["requests"])

    current_floor = config["elevator_start"]
    current_time = 0
    total_travel = 0
    completion_times = [0] * passenger_count

    for batch in batches:
        for index in batch:
            start = config["requests"][index]["start"]
            distance = abs(current_floor - start)
            total_travel += distance
            current_time += distance + 3  # move; open, load, close
            current_floor = start

        for index in batch:
            goal = config["requests"][index]["goal"]
            distance = abs(current_floor - goal)
            total_travel += distance
            current_time += distance + 2  # move; open, unload
            completion_times[index] = current_time
            current_time += 1  # close before the next task
            current_floor = goal

    utilities = []
    for request, completion_time in zip(config["requests"], completion_times):
        lateness = max(0, completion_time - request["deadline"])
        utilities.append(
            max(0, request["base_utility"] - request["late_penalty"] * lateness)
        )

    return {
        "order": order,
        "batches": batches,
        "completion_times": completion_times,
        "utilities": utilities,
        "total_utility": sum(utilities),
        "sum_completion_time": sum(completion_times),
        "max_completion_time": max(completion_times, default=0),
        "total_travel": total_travel,
        "finish_time": current_time,
    }


# COPY-FLAG-1-START
import random
import time

def total_utility(plan, order):
    """Short version of evaluate_service_order defined above, but we only want the total utility"""
    start, goal = plan["start"], plan["goal"]
    deadline, base, penalty = plan["deadline"], plan["base"], plan["penalty"]
    capacity = plan["capacity"]
    floor, clock, earned = plan["home"], 0, 0

    # Service requests in batches
    for cut in range(0, len(order), capacity):
        batch = order[cut:cut + capacity]

        # Load people
        for person in batch:
            clock += abs(floor - start[person]) + 3
            floor = start[person]

        # UnLoad people
        for person in batch:
            clock += abs(floor - goal[person]) + 2
            floor = goal[person]
            late = clock - deadline[person]

            # Add point for reaching goals
            if late > 0:
                value = base[person] - penalty[person] * late
                if value > 0:
                    earned += value
            else:
                earned += base[person]
            clock += 1
    return earned


def choose_service_order(config: dict[str, Any], time_budget = 10.0) -> list[int]:
    """Iterated local search: seed greedily, then reorder until the clock runs out.

    Swap, relocate and reverse are cheap. When a sweep stops improving, a double-bridge kick displaces
    a slice of the order rather than restarting, which keeps the good prefix.

    Turns out this works really well because this problem is smooth gradient relative to the change of a small request reorders. 
    If swapping one user does not improve the utility, the likelyhood improving utlity by taking multiple alteration of the order is unlikely. 
    So its smooth and we can most of the time find the local minimal by swapping one at a time.

    Local search is used in preference to an exact method because the exact one
    only reaches about a dozen passengers; beyond that its state space is
    subsets. Reordering moves restructure a long order globally, which is what
    actually earns utility at scale.
    """
    validate_config(config)

    requests = config["requests"]
    plan = {
        "start": [r["start"] for r in requests],
        "goal": [r["goal"] for r in requests],
        "deadline": [r["deadline"] for r in requests],
        "base": [r["base_utility"] for r in requests],
        "penalty": [r["late_penalty"] for r in requests],
        "capacity": config["capacity"],
        "home": config["elevator_start"],
    }
    plan["ride"] = [abs(a - b) for a, b in zip(plan["start"], plan["goal"])]
    # start == goal: dropped before batching, completes at t=0, always earns full base
    plan["active"] = [i for i in range(len(requests)) if plan["ride"][i]]
    plan["idle"] = [i for i in range(len(requests)) if not plan["ride"][i]]

    active = plan["active"]
    if not active:
        return list(range(len(config["requests"])))

    stop_at = time.perf_counter() + (time_budget - 0.5) # Possible overhead
    rng = random.Random(0xE1E7A)
    size = len(active)

    best_order, best_score = None, -1
    for seed in (sorted(active, key=lambda p: plan["deadline"][p]),
                sorted(active, key=lambda p: (plan["deadline"][p], -plan["penalty"][p])),
                sorted(active, key=lambda p: plan["deadline"][p] - plan["ride"][p]),
                sorted(active, key=lambda p: -plan["base"][p] / plan["ride"][p]),
                list(active)):
        score = total_utility(plan, seed)
        if score > best_score:
            best_order, best_score = list(seed), score

    order, score = list(best_order), best_score

    # full O(n^2) passes stay cheap only while n is small
    # Also prevent accidental taking longer than 10 seconds if the size too big and many iteration
    sweep_all = size <= 24  

    while time.perf_counter() < stop_at:
        improved = False

        if sweep_all:
            # Swap and test
            for left in range(size):
                for right in range(left + 1, size):
                    trial = order[:]
                    trial[left], trial[right] = trial[right], trial[left]
                    gained = total_utility(plan, trial)
                    if gained > score:
                        order, score, improved = trial, gained, True

            # Move one request (Equivalent to multiple swaps)
            for source in range(size):
                for target in range(size):
                    if source != target:
                        trial = order[:]
                        trial.insert(target, trial.pop(source))
                        gained = total_utility(plan, trial)
                        if gained > score:
                            order, score, improved = trial, gained, True

            # Reverses one section of the order
            for left in range(size - 1):
                for right in range(left + 2, size + 1):
                    trial = order[:left] + order[left:right][::-1] + order[right:]
                    gained = total_utility(plan, trial)
                    if gained > score:
                        order, score, improved = trial, gained, True
        else:
            # Too larget search space, just do cheaper change
            for _ in range(400):
                left, right = rng.randrange(size), rng.randrange(size)
                if left == right:
                    continue
                move = rng.random()
                trial = order[:]
                if move < 0.4:
                    trial[left], trial[right] = trial[right], trial[left]
                elif move < 0.8:
                    trial.insert(right, trial.pop(left))
                else:
                    low, high = (left, right) if left < right else (right, left)
                    trial[low:high] = trial[low:high][::-1]
                gained = total_utility(plan, trial)
                if gained > score:
                    order, score, improved = trial, gained, True
            if time.perf_counter() >= stop_at:
                break

        if score > best_score:
            best_order, best_score = list(order), score

        if not improved:
            if size < 4:
                order = list(best_order)
                rng.shuffle(order)
            else:
                first, second, third = sorted(rng.sample(range(1, size), 3))
                order = (best_order[:first] + best_order[second:third]
                        + best_order[first:second] + best_order[third:])
                for _ in range(rng.randint(1, 3)):
                    left, right = rng.randrange(size), rng.randrange(size)
                    order[left], order[right] = order[right], order[left]
            score = total_utility(plan, order)

    return best_order + plan["idle"]

# COPY-FLAG-1-END


def generate_hierarchical(config: dict[str, Any]) -> HierarchicalProblem:
    """Build the elevator HTN for ``config`` using ``choose_service_order``."""
    validate_config(config)
    order = choose_service_order(config)
    # Validate the policy before any UP objects are constructed.
    evaluate_service_order(config, order)

    problem = HierarchicalProblem("ElevatorHTNProblem")

    Loc = UserType("Loc")
    Floor = UserType("Floor", father=Loc)
    Elevator = UserType("Elevator", father=Loc)
    Person = UserType("Person")
    Count = UserType("Count")

    floors = [Object(f"floor{i}", Floor) for i in range(config["num_levels"])]
    people = [Object(f"person{i + 1}", Person) for i in range(len(config["requests"]))]
    elevator = Object("elevator", Elevator)
    counts = [Object(f"c{i}", Count) for i in range(config["capacity"] + 1)]
    problem.add_objects(floors + people + [elevator] + counts)

    at_person = Fluent("at_person", Loc, person=Person)
    at_elevator = Fluent("at_elevator", Floor, elevator=Elevator)
    elevator_door_open = Fluent("elevator_door_open", BoolType(), elevator=Elevator)
    destination = Fluent("destination", Floor, person=Person)
    reached = Fluent("reached", BoolType(), person=Person)
    lift_count = Fluent("lift_count", BoolType(), count=Count)
    next_count = Fluent("next_count", BoolType(), current=Count, next=Count)
    problem.add_fluent(at_person)
    problem.add_fluent(at_elevator)
    problem.add_fluent(elevator_door_open)
    problem.add_fluent(destination)
    problem.add_fluent(reached, default_initial_value=False)
    problem.add_fluent(lift_count, default_initial_value=False)
    problem.add_fluent(next_count, default_initial_value=False)

    for person, request in zip(people, config["requests"]):
        problem.set_initial_value(at_person(person), floors[request["start"]])
        problem.set_initial_value(destination(person), floors[request["goal"]])
        if request["start"] == request["goal"]:
            problem.set_initial_value(reached(person), True)
    problem.set_initial_value(at_elevator(elevator), floors[config["elevator_start"]])
    problem.set_initial_value(elevator_door_open(elevator), False)
    problem.set_initial_value(lift_count(counts[0]), True)
    for index in range(config["capacity"]):
        problem.set_initial_value(next_count(counts[index], counts[index + 1]), True)

    move_elevator = InstantaneousAction(
        "move_elevator", elevator=Elevator, start=Floor, end=Floor
    )
    load = InstantaneousAction(
        "load",
        elevator=Elevator,
        person=Person,
        floor=Floor,
        current=Count,
        next=Count,
    )
    unload = InstantaneousAction(
        "unload",
        elevator=Elevator,
        person=Person,
        floor=Floor,
        previous=Count,
        current=Count,
    )
    open_door = InstantaneousAction("open_door", elevator=Elevator)
    close_door = InstantaneousAction("close_door", elevator=Elevator)

    # COPY-FLAG-2-START

    # move_elevator: elevator at start, door closed -> elevator at end.
    elevator_param = move_elevator.parameter("elevator")
    start_param = move_elevator.parameter("start")
    end_param = move_elevator.parameter("end")
    move_elevator.add_precondition(Equals(at_elevator(elevator_param), start_param))
    move_elevator.add_precondition(Not(elevator_door_open(elevator_param)))
    move_elevator.add_effect(at_elevator(elevator_param), end_param)

    # load: board a waiting passenger, advancing one link up the count chain.
    elevator_param = load.parameter("elevator")
    person_param = load.parameter("person")
    floor_param = load.parameter("floor")
    current_param = load.parameter("current")
    next_param = load.parameter("next")
    load.add_precondition(Equals(at_elevator(elevator_param), floor_param))
    load.add_precondition(Equals(at_person(person_param), floor_param))
    load.add_precondition(elevator_door_open(elevator_param))
    load.add_precondition(lift_count(current_param))
    load.add_precondition(next_count(current_param, next_param))
    load.add_precondition(Not(reached(person_param)))
    load.add_effect(at_person(person_param), elevator_param)
    load.add_effect(lift_count(current_param), False)
    load.add_effect(lift_count(next_param), True)

    # unload: drop a passenger at their destination, reading the same count
    # link backwards so occupancy moves one step down the chain.
    elevator_param = unload.parameter("elevator")
    person_param = unload.parameter("person")
    floor_param = unload.parameter("floor")
    previous_param = unload.parameter("previous")
    current_param = unload.parameter("current")
    unload.add_precondition(Equals(at_elevator(elevator_param), floor_param))
    unload.add_precondition(Equals(at_person(person_param), elevator_param))
    unload.add_precondition(elevator_door_open(elevator_param))
    unload.add_precondition(Equals(destination(person_param), floor_param))
    unload.add_precondition(lift_count(current_param))
    unload.add_precondition(next_count(previous_param, current_param))
    unload.add_effect(at_person(person_param), floor_param)
    unload.add_effect(reached(person_param), True)
    unload.add_effect(lift_count(current_param), False)
    unload.add_effect(lift_count(previous_param), True)

    # open_door / close_door
    elevator_param = open_door.parameter("elevator")
    open_door.add_precondition(Not(elevator_door_open(elevator_param)))
    open_door.add_effect(elevator_door_open(elevator_param), True)

    elevator_param = close_door.parameter("elevator")
    close_door.add_precondition(elevator_door_open(elevator_param))
    close_door.add_effect(elevator_door_open(elevator_param), False)

    # COPY-FLAG-2-END

    problem.add_actions(
        [move_elevator, load, unload, open_door, close_door]
    )

    pickup_person = problem.add_task(
        "pickup_person", person=Person, start_floor=Floor
    )
    deliver_person = problem.add_task(
        "deliver_person", person=Person, goal_floor=Floor
    )
    confirm_reached = problem.add_task(
        "confirm_reached", person=Person, goal_floor=Floor
    )

    # COPY-FLAG-3-START

    # Add the five methods using the exact signatures, preconditions, and
    # ordered decompositions listed in Task 3.
    

    # Pickup methods check the person's start, the elevator floor, a closed door, the applicable count link, and that the passenger is not reached. The `other_floor` method additionally checks that the two floors differ. Delivery methods analogously check that the person is in the elevator, the destination, elevator floor, closed door, and the decrementing count link; the `other_floor` method checks that the two floors differ. `method_confirm_reached` checks reached, location, and destination.


    # pickup_person, elevator elsewhere: move / open / load / close.
    method_pickup_from_other_floor = Method(
        "method_pickup_from_other_floor",
        elevator=Elevator,
        person=Person,
        elevator_floor=Floor,
        start_floor=Floor,
        current=Count,
        next=Count,
    )
    elevator_param = method_pickup_from_other_floor.parameter("elevator")
    person_param = method_pickup_from_other_floor.parameter("person")
    elevator_floor_param = method_pickup_from_other_floor.parameter("elevator_floor")
    start_floor_param = method_pickup_from_other_floor.parameter("start_floor")
    current_param = method_pickup_from_other_floor.parameter("current")
    next_param = method_pickup_from_other_floor.parameter("next")
    method_pickup_from_other_floor.set_task(pickup_person, person_param, start_floor_param)
    method_pickup_from_other_floor.add_precondition(
        Equals(at_person(person_param), start_floor_param)
    )
    method_pickup_from_other_floor.add_precondition(
        Equals(at_elevator(elevator_param), elevator_floor_param)
    )
    method_pickup_from_other_floor.add_precondition(
        Not(elevator_door_open(elevator_param))
    )
    method_pickup_from_other_floor.add_precondition(lift_count(current_param))
    method_pickup_from_other_floor.add_precondition(
        next_count(current_param, next_param)
    )
    method_pickup_from_other_floor.add_precondition(Not(reached(person_param)))
    method_pickup_from_other_floor.add_precondition(
        Not(Equals(elevator_floor_param, start_floor_param))
    )
    method_pickup_from_other_floor.set_ordered(
        method_pickup_from_other_floor.add_subtask(
            move_elevator, elevator_param, elevator_floor_param, start_floor_param
        ),
        method_pickup_from_other_floor.add_subtask(open_door, elevator_param),
        method_pickup_from_other_floor.add_subtask(
            load, elevator_param, person_param, start_floor_param, current_param, next_param
        ),
        method_pickup_from_other_floor.add_subtask(close_door, elevator_param),
    )
    problem.add_method(method_pickup_from_other_floor)

    # pickup_person, elevator already there: open / load / close.
    method_pickup_from_current_floor = Method(
        "method_pickup_from_current_floor",
        elevator=Elevator,
        person=Person,
        start_floor=Floor,
        current=Count,
        next=Count,
    )
    elevator_param = method_pickup_from_current_floor.parameter("elevator")
    person_param = method_pickup_from_current_floor.parameter("person")
    start_floor_param = method_pickup_from_current_floor.parameter("start_floor")
    current_param = method_pickup_from_current_floor.parameter("current")
    next_param = method_pickup_from_current_floor.parameter("next")
    method_pickup_from_current_floor.set_task(
        pickup_person, person_param, start_floor_param
    )
    method_pickup_from_current_floor.add_precondition(
        Equals(at_person(person_param), start_floor_param)
    )
    method_pickup_from_current_floor.add_precondition(
        Equals(at_elevator(elevator_param), start_floor_param)
    )
    method_pickup_from_current_floor.add_precondition(
        Not(elevator_door_open(elevator_param))
    )
    method_pickup_from_current_floor.add_precondition(lift_count(current_param))
    method_pickup_from_current_floor.add_precondition(
        next_count(current_param, next_param)
    )
    method_pickup_from_current_floor.add_precondition(Not(reached(person_param)))
    method_pickup_from_current_floor.set_ordered(
        method_pickup_from_current_floor.add_subtask(open_door, elevator_param),
        method_pickup_from_current_floor.add_subtask(
            load, elevator_param, person_param, start_floor_param, current_param, next_param
        ),
        method_pickup_from_current_floor.add_subtask(close_door, elevator_param),
    )
    problem.add_method(method_pickup_from_current_floor)

    # deliver_person, elevator elsewhere: move / open / unload / close.
    method_deliver_to_other_floor = Method(
        "method_deliver_to_other_floor",
        elevator=Elevator,
        person=Person,
        elevator_floor=Floor,
        goal_floor=Floor,
        previous=Count,
        current=Count,
    )
    elevator_param = method_deliver_to_other_floor.parameter("elevator")
    person_param = method_deliver_to_other_floor.parameter("person")
    elevator_floor_param = method_deliver_to_other_floor.parameter("elevator_floor")
    goal_floor_param = method_deliver_to_other_floor.parameter("goal_floor")
    previous_param = method_deliver_to_other_floor.parameter("previous")
    current_param = method_deliver_to_other_floor.parameter("current")
    method_deliver_to_other_floor.set_task(deliver_person, person_param, goal_floor_param)
    method_deliver_to_other_floor.add_precondition(
        Equals(at_person(person_param), elevator_param)
    )
    method_deliver_to_other_floor.add_precondition(
        Equals(destination(person_param), goal_floor_param)
    )
    method_deliver_to_other_floor.add_precondition(
        Equals(at_elevator(elevator_param), elevator_floor_param)
    )
    method_deliver_to_other_floor.add_precondition(
        Not(elevator_door_open(elevator_param))
    )
    method_deliver_to_other_floor.add_precondition(lift_count(current_param))
    method_deliver_to_other_floor.add_precondition(
        next_count(previous_param, current_param)
    )
    method_deliver_to_other_floor.add_precondition(
        Not(Equals(elevator_floor_param, goal_floor_param))
    )
    method_deliver_to_other_floor.set_ordered(
        method_deliver_to_other_floor.add_subtask(
            move_elevator, elevator_param, elevator_floor_param, goal_floor_param
        ),
        method_deliver_to_other_floor.add_subtask(open_door, elevator_param),
        method_deliver_to_other_floor.add_subtask(
            unload, elevator_param, person_param, goal_floor_param, previous_param, current_param
        ),
        method_deliver_to_other_floor.add_subtask(close_door, elevator_param),
    )
    problem.add_method(method_deliver_to_other_floor)

    # deliver_person, elevator already there: open / unload / close.
    method_deliver_at_current_floor = Method(
        "method_deliver_at_current_floor",
        elevator=Elevator,
        person=Person,
        goal_floor=Floor,
        previous=Count,
        current=Count,
    )
    elevator_param = method_deliver_at_current_floor.parameter("elevator")
    person_param = method_deliver_at_current_floor.parameter("person")
    goal_floor_param = method_deliver_at_current_floor.parameter("goal_floor")
    previous_param = method_deliver_at_current_floor.parameter("previous")
    current_param = method_deliver_at_current_floor.parameter("current")
    method_deliver_at_current_floor.set_task(
        deliver_person, person_param, goal_floor_param
    )
    method_deliver_at_current_floor.add_precondition(
        Equals(at_person(person_param), elevator_param)
    )
    method_deliver_at_current_floor.add_precondition(
        Equals(destination(person_param), goal_floor_param)
    )
    method_deliver_at_current_floor.add_precondition(
        Equals(at_elevator(elevator_param), goal_floor_param)
    )
    method_deliver_at_current_floor.add_precondition(
        Not(elevator_door_open(elevator_param))
    )
    method_deliver_at_current_floor.add_precondition(lift_count(current_param))
    method_deliver_at_current_floor.add_precondition(
        next_count(previous_param, current_param)
    )
    method_deliver_at_current_floor.set_ordered(
        method_deliver_at_current_floor.add_subtask(open_door, elevator_param),
        method_deliver_at_current_floor.add_subtask(
            unload, elevator_param, person_param, goal_floor_param, previous_param, current_param
        ),
        method_deliver_at_current_floor.add_subtask(close_door, elevator_param),
    )
    problem.add_method(method_deliver_at_current_floor)

    # confirm_reached: nothing to execute, the passenger already arrived.
    method_confirm_reached = Method(
        "method_confirm_reached", person=Person, goal_floor=Floor
    )
    person_param = method_confirm_reached.parameter("person")
    goal_floor_param = method_confirm_reached.parameter("goal_floor")
    method_confirm_reached.set_task(confirm_reached, person_param, goal_floor_param)
    method_confirm_reached.add_precondition(reached(person_param))
    method_confirm_reached.add_precondition(
        Equals(at_person(person_param), goal_floor_param)
    )
    method_confirm_reached.add_precondition(
        Equals(destination(person_param), goal_floor_param)
    )
    problem.add_method(method_confirm_reached)

    # COPY-FLAG-3-END

    # COPY-FLAG-4-START

    # Filter initially reached passengers, split the remaining order into
    # capacity-sized batches, add all pickups followed by all deliveries for
    # each batch, append confirm_reached tasks, and totally order the network.

    network = problem.task_network
    ordered_subtasks = []

    # service_batches already drops initially reached passengers and keeps the
    # policy order, so each batch is one pickup-all / deliver-all group.
    for batch in service_batches(config, order):
        for index in batch:
            ordered_subtasks.append(
                network.add_subtask(
                    pickup_person,
                    people[index],
                    floors[config["requests"][index]["start"]],
                )
            )
        for index in batch:
            ordered_subtasks.append(
                network.add_subtask(
                    deliver_person,
                    people[index],
                    floors[config["requests"][index]["goal"]],
                )
            )

    for index in order:
        request = config["requests"][index]
        if request["start"] == request["goal"]:
            ordered_subtasks.append(
                network.add_subtask(
                    confirm_reached, people[index], floors[request["goal"]]
                )
            )

    if ordered_subtasks:
        network.set_ordered(*ordered_subtasks)

    # COPY-FLAG-4-END

    return problem


def solve(problem: HierarchicalProblem, verbose: bool = False):
    """Solve and return the planner result (printing it for notebook use)."""
    with OneshotPlanner(problem_kind=problem.kind) as planner:
        result = planner.solve(problem, timeout=10)
    if result.plan is not None:
        print("Plan:", repr(result.plan) if verbose else str(result.plan))
    else:
        print(result.status)
    return result


def main() -> None:
    config = {
        "num_levels": 5,
        "elevator_start": 2,
        "capacity": 2,
        "requests": [
            {"start": 0, "goal": 4, "deadline": 16, "base_utility": 100, "late_penalty": 8},
            {"start": 3, "goal": 1, "deadline": 12, "base_utility": 80, "late_penalty": 12},
            {"start": 2, "goal": 2, "deadline": 0, "base_utility": 30, "late_penalty": 5},
        ],
    }
    order = choose_service_order(config)
    print("Service order:", order)
    print("External evaluation:", evaluate_service_order(config, order))
    solve(generate_hierarchical(config))


if __name__ == "__main__":
    main()
