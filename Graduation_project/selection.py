import random

from evaluator import evaluate_solution
from objectives import (
    environmental_objective,
    social_objective,
    financial_objective,
)


def get_fitness(
    solution,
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
    result = evaluate_solution(
        solution,
        customers,
        distance_matrix,
        vehicle_capacity,
        c_d=c_d,
        c_t=c_t,
        c_v=c_v
    )

    if not result["feasible"]:
        return float("inf") if objective in ["env", "fin"] else float("-inf")

    if objective == "env":
        return environmental_objective(
            result,
            distance_limit=distance_limit,
            penalty_lambda=penalty_lambda
        )

    if objective == "soc":
        return social_objective(
            result,
            distance_limit=distance_limit,
            penalty_lambda=penalty_lambda
        )

    if objective == "fin":
        return financial_objective(
            result,
            distance_limit=distance_limit,
            penalty_lambda=penalty_lambda
        )

    raise ValueError("Unknown objective. Use 'env', 'soc', or 'fin'.")


def is_better(
    sol_a,
    sol_b,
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
    fit_a = get_fitness(
        sol_a,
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

    fit_b = get_fitness(
        sol_b,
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

    if objective in ["env", "fin"]:
        return fit_a < fit_b

    if objective == "soc":
        return fit_a > fit_b

    raise ValueError("Unknown objective. Use 'env', 'soc', or 'fin'.")


def get_best_solution(
    population,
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
    best = population[0]

    for sol in population[1:]:
        if is_better(
            sol,
            best,
            customers,
            distance_matrix,
            vehicle_capacity,
            objective=objective,
            c_d=c_d,
            c_t=c_t,
            c_v=c_v,
            distance_limit=distance_limit,
            penalty_lambda=penalty_lambda
        ):
            best = sol

    return best


def get_worst_solution_index(
    population,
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
    worst_idx = 0

    for i in range(1, len(population)):
        current = population[i]
        worst = population[worst_idx]

        current_fit = get_fitness(
            current,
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

        worst_fit = get_fitness(
            worst,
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

        if objective in ["env", "fin"]:
            if current_fit > worst_fit:
                worst_idx = i

        elif objective == "soc":
            if current_fit < worst_fit:
                worst_idx = i

    return worst_idx


def binary_tournament_selection(
    population,
    customers,
    distance_matrix,
    vehicle_capacity,
    objective="env",
    p_better=0.7,
    c_d=1.0,
    c_t=0.2,
    c_v=10.0,
    distance_limit=None,
    penalty_lambda=10.0
):
    i, j = random.sample(range(len(population)), 2)

    sol_i = population[i]
    sol_j = population[j]

    if is_better(
        sol_i,
        sol_j,
        customers,
        distance_matrix,
        vehicle_capacity,
        objective=objective,
        c_d=c_d,
        c_t=c_t,
        c_v=c_v,
        distance_limit=distance_limit,
        penalty_lambda=penalty_lambda
    ):
        better, worse = sol_i, sol_j
    else:
        better, worse = sol_j, sol_i

    if random.random() < p_better:
        return better

    return worse