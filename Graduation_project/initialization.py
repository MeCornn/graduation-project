import random
from evaluator import evaluate_route, evaluate_solution


def remove_empty_routes(solution):
    cleaned = []
    for route in solution:
        if len(route) > 2:
            cleaned.append(route)
    return cleaned


def insertion_cost(route, customer_id, insert_pos, distance_matrix):
    prev_node = route[insert_pos - 1]
    next_node = route[insert_pos]

    added = distance_matrix[prev_node][customer_id] + distance_matrix[customer_id][next_node]
    removed = distance_matrix[prev_node][next_node]

    return added - removed


def generate_seeded_fixed_route_solution_randomized(
    customers,
    distance_matrix,
    vehicle_capacity,
    num_routes,
    c_d=1.0,
    c_t=0.2,
    c_v=10.0,
    top_k=3
):
    customer_ids = [c["id"] for c in customers if c["id"] != 0]
    customer_ids = sorted(customer_ids, key=lambda cid: customers[cid]["due_time"])

    solution = [[0, 0] for _ in range(num_routes)]

    seeds = customer_ids[:num_routes]
    remaining = customer_ids[num_routes:]

    random.shuffle(seeds)

    for i, cust_id in enumerate(seeds):
        route = [0, cust_id, 0]
        result = evaluate_route(route, customers, distance_matrix, vehicle_capacity)
        if not result["feasible"]:
            return None
        solution[i] = route

    for cust_id in remaining:
        feasible_insertions = []

        for r_idx, route in enumerate(solution):
            for pos in range(1, len(route)):
                trial_route = route[:pos] + [cust_id] + route[pos:]
                result = evaluate_route(trial_route, customers, distance_matrix, vehicle_capacity)

                if result["feasible"]:
                    cost = insertion_cost(route, cust_id, pos, distance_matrix)
                    feasible_insertions.append((cost, r_idx, pos))

        if not feasible_insertions:
            return None

        feasible_insertions.sort(key=lambda x: x[0])
        chosen = random.choice(feasible_insertions[:min(top_k, len(feasible_insertions))])
        _, best_route_idx, best_position = chosen

        solution[best_route_idx] = (
            solution[best_route_idx][:best_position]
            + [cust_id]
            + solution[best_route_idx][best_position:]
        )

    solution = remove_empty_routes(solution)

    sol_eval = evaluate_solution(
        solution,
        customers,
        distance_matrix,
        vehicle_capacity,
        c_d=c_d,
        c_t=c_t,
        c_v=c_v
    )

    if sol_eval["feasible"] and len(solution) == num_routes:
        return solution

    return None


def solution_signature(solution):
    return tuple(tuple(route) for route in solution)


def generate_initial_population(
    pop_size,
    customers,
    distance_matrix,
    vehicle_capacity,
    num_routes,
    c_d=1.0,
    c_t=0.2,
    c_v=10.0,
    max_attempts=500
):
    population = []
    seen = set()
    attempts = 0

    while len(population) < pop_size and attempts < max_attempts:
        sol = generate_seeded_fixed_route_solution_randomized(
            customers,
            distance_matrix,
            vehicle_capacity,
            num_routes,
            c_d=c_d,
            c_t=c_t,
            c_v=c_v
        )

        attempts += 1

        if sol is not None:
            sig = solution_signature(sol)
            if sig not in seen:
                seen.add(sig)
                population.append(sol)

    return population