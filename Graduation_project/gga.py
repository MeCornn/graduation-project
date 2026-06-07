from initialization import generate_initial_population
from selection import (
    get_best_solution,
    get_fitness,
    get_worst_solution_index,
    binary_tournament_selection,
)
from mutation import mutate_solution


def run_gga(
    customers,
    distance_matrix,
    vehicle_capacity,
    num_routes,
    pop_size=10,
    iterations=50,
    objective="env",
    c_d=1.0,
    c_t=0.2,
    c_v=10.0,
    distance_limit=None,
    penalty_lambda=10.0
):
    population = generate_initial_population(
        pop_size=pop_size,
        customers=customers,
        distance_matrix=distance_matrix,
        vehicle_capacity=vehicle_capacity,
        num_routes=num_routes,
        c_d=c_d,
        c_t=c_t,
        c_v=c_v
    )

    if len(population) == 0:
        print("Initial population oluşturulamadı.")
        return None, None, []

    best_solution = get_best_solution(
        population,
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

    best_fitness = get_fitness(
        best_solution,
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

    history = [best_fitness]

    for it in range(iterations):
        parent = binary_tournament_selection(
            population,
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

        mutant = mutate_solution(
            parent,
            customers,
            distance_matrix,
            vehicle_capacity,
            objective=objective,
            num_remove=3,
            c_d=c_d,
            c_t=c_t,
            c_v=c_v,
            distance_limit=distance_limit,
            penalty_lambda=penalty_lambda
        )

        if mutant is not None:
            mutant_fitness = get_fitness(
                mutant,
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

            worst_idx = get_worst_solution_index(
                population,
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

            worst_fitness = get_fitness(
                population[worst_idx],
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

            replace = False

            if objective in ["env", "fin"]:
                if mutant_fitness < worst_fitness:
                    replace = True

            elif objective == "soc":
                if mutant_fitness > worst_fitness:
                    replace = True

            if replace:
                population[worst_idx] = mutant

                if objective in ["env", "fin"]:
                    if mutant_fitness < best_fitness:
                        best_solution = mutant
                        best_fitness = mutant_fitness

                elif objective == "soc":
                    if mutant_fitness > best_fitness:
                        best_solution = mutant
                        best_fitness = mutant_fitness

        history.append(best_fitness)

        if (it + 1) % 10 == 0:
            print(f"Iteration {it + 1}: Best fitness = {round(best_fitness, 4)}")

    return best_solution, best_fitness, history