import random
from copy import deepcopy

from selection import get_fitness


def find_best_insertion(
    solution,
    customer_id,
    customers,
    distance_matrix,
    vehicle_capacity,
    objective="env",
    c_d=1.0,
    c_t=0.2,
    c_v=10.0,
    distance_limit=None,
    penalty_lambda=10.0
):
    best_route_idx = None
    best_position = None
    best_fitness = None

    for r_idx, route in enumerate(solution):
        for pos in range(1, len(route)):  # depot'tan sonra, sona kadar
            trial_solution = deepcopy(solution)
            trial_solution[r_idx] = route[:pos] + [customer_id] + route[pos:]

            trial_fitness = get_fitness(
                trial_solution,
                customers,
                distance_matrix,
                vehicle_capacity,
                objective=objective,
                c_d=c_d,
                c_t=c_t,
                c_v=c_v,
                distance_limit=distance_limit,
                penalty_lambda=penalty_lambda
            )

            if best_fitness is None:
                best_fitness = trial_fitness
                best_route_idx = r_idx
                best_position = pos
            else:
                if objective in ["env", "fin"]:
                    if trial_fitness < best_fitness:
                        best_fitness = trial_fitness
                        best_route_idx = r_idx
                        best_position = pos
                elif objective == "soc":
                    if trial_fitness > best_fitness:
                        best_fitness = trial_fitness
                        best_route_idx = r_idx
                        best_position = pos

    return best_route_idx, best_position


def mutate_solution(
    solution,
    customers,
    distance_matrix,
    vehicle_capacity,
    objective="env",
    num_remove=3,
    c_d=1.0,
    c_t=0.2,
    c_v=10.0,
    distance_limit=None,
    penalty_lambda=10.0
):
    mutated = deepcopy(solution)

    # 1) Rastgele müşterileri çıkar
    all_customers = [node for route in mutated for node in route if node != 0]
    if len(all_customers) == 0:
        return None

    remove_count = min(num_remove, len(all_customers))
    removed_customers = random.sample(all_customers, remove_count)

    for cust in removed_customers:
        for route in mutated:
            if cust in route:
                route.remove(cust)
                break

    # 2) Tekrar en iyi yerlere ekle
    for cust_id in removed_customers:
        best_route_idx, best_position = find_best_insertion(
            mutated,
            cust_id,
            customers,
            distance_matrix,
            vehicle_capacity,
            objective=objective,
            c_d=c_d,
            c_t=c_t,
            c_v=c_v,
            distance_limit=distance_limit,
            penalty_lambda=penalty_lambda
        )

        if best_route_idx is None:
            return None

        mutated[best_route_idx].insert(best_position, cust_id)

    return mutated