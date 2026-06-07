from config import DATA_PATH, VEHICLE_CAPACITY, C_D, C_T, C_V
from config import OBJECTIVE, NUM_ROUTES, POP_SIZE, RANDOM_SEED

from data_loader import load_solomon_csv, compute_distance_matrix
from evaluator import evaluate_route, evaluate_solution

from initialization import generate_initial_population
from selection import get_fitness, get_best_solution
from mutation import mutate_solution
from gga import run_gga

from data_sampling import build_experiment_dataset
from baseline_runner import run_all_environmental_baselines
from thresholds import generate_distance_thresholds

from experiment_runner import (
    run_full_experiment_grid,
    print_experiment_summary,
)

from results_exporter import export_results_to_csv

import random


def main():
    customers = load_solomon_csv(DATA_PATH)
    distance_matrix = compute_distance_matrix(customers)

    print("Customer sayısı:", len(customers))
    print("Distance matrix shape:", distance_matrix.shape)

    # --------------------------------------------------
    # Basic Route Test
    # --------------------------------------------------
    test_route = [0, 1, 2, 0]
    route_result = evaluate_route(
        test_route,
        customers,
        distance_matrix,
        VEHICLE_CAPACITY
    )

    print("\n--- Route Test ---")
    print("Route:", test_route)
    print("Feasible:", route_result["feasible"])
    print("Distance:", round(route_result["distance"], 4))
    print("Load:", route_result["load"])
    print("Finish Time:", round(route_result["finish_time"], 4))

    # --------------------------------------------------
    # Basic Solution Test
    # --------------------------------------------------
    test_solution = [[0, 1, 0], [0, 2, 0]]

    solution_result = evaluate_solution(
        test_solution,
        customers,
        distance_matrix,
        VEHICLE_CAPACITY,
        c_d=C_D,
        c_t=C_T,
        c_v=C_V,
    )

    print("\n--- Solution Test ---")
    print("Feasible:", solution_result["feasible"])
    print("Env Score:", round(solution_result["env_score"], 4))
    print("Soc Score:", round(solution_result["soc_score"], 4))
    print("Fin Score:", round(solution_result["fin_score"], 4))

    random.seed(RANDOM_SEED)

    # --------------------------------------------------
    # Population Test
    # --------------------------------------------------
    population = generate_initial_population(
        pop_size=POP_SIZE,
        customers=customers,
        distance_matrix=distance_matrix,
        vehicle_capacity=VEHICLE_CAPACITY,
        num_routes=NUM_ROUTES,
        c_d=C_D,
        c_t=C_T,
        c_v=C_V
    )

    print("\n--- Population Test ---")
    print("Population boyutu:", len(population))

    if len(population) > 0:
        best_sol = get_best_solution(
            population,
            customers,
            distance_matrix,
            VEHICLE_CAPACITY,
            objective=OBJECTIVE,
            c_d=C_D,
            c_t=C_T,
            c_v=C_V
        )

        best_fit = get_fitness(
            best_sol,
            customers,
            distance_matrix,
            VEHICLE_CAPACITY,
            objective=OBJECTIVE,
            c_d=C_D,
            c_t=C_T,
            c_v=C_V
        )

        print("Best fitness in population:", round(best_fit, 4))

        # --------------------------------------------------
        # Mutation Test
        # --------------------------------------------------
        print("\n--- Mutation Test ---")

        mutated = mutate_solution(
            best_sol,
            customers,
            distance_matrix,
            VEHICLE_CAPACITY,
            objective=OBJECTIVE,
            num_remove=3,
            c_d=C_D,
            c_t=C_T,
            c_v=C_V
        )

        print("Parent fitness:", round(best_fit, 4))

        if mutated is not None:
            mutated_fit = get_fitness(
                mutated,
                customers,
                distance_matrix,
                VEHICLE_CAPACITY,
                objective=OBJECTIVE,
                c_d=C_D,
                c_t=C_T,
                c_v=C_V
            )
            print("Mutated fitness:", round(mutated_fit, 4))

    # --------------------------------------------------
    # Unconstrained GGA Run
    # --------------------------------------------------
    print("\n--- GGA Run ---")

    best_solution, best_fitness, history = run_gga(
        customers=customers,
        distance_matrix=distance_matrix,
        vehicle_capacity=VEHICLE_CAPACITY,
        num_routes=NUM_ROUTES,
        pop_size=POP_SIZE,
        iterations=50,
        objective=OBJECTIVE,
        c_d=C_D,
        c_t=C_T,
        c_v=C_V
    )

    print("\nFinal Best Fitness:", round(best_fitness, 4))

    # --------------------------------------------------
    # Environmental Baselines
    # --------------------------------------------------
    print("\n--- All Environmental Baselines ---")

    sample_sizes = [5, 10, 20, 50, 100]

    baseline_results = run_all_environmental_baselines(
        all_customers=customers,
        sample_sizes=sample_sizes,
        vehicle_capacity=VEHICLE_CAPACITY,
        pop_size=POP_SIZE,
        iterations=50,
        seed=RANDOM_SEED,
        c_d=C_D,
        c_t=C_T,
        c_v=C_V
    )

    print("\n--- Baseline Summary Table ---")
    print("Sample Size | Routes | D_base | Soc Score | Fin Score")
    print("-" * 60)

    for res in baseline_results:
        if res["env_score"] is None:
            print(
                f"{res['sample_size']:>11} | "
                f"{res['num_routes']:>6} | "
                f"{'FAILED':>8} | "
                f"{'-':>9} | "
                f"{'-':>9}"
            )
        else:
            print(
                f"{res['sample_size']:>11} | "
                f"{res['num_routes']:>6} | "
                f"{res['env_score']:.4f} | "
                f"{res['soc_score']:.4f} | "
                f"{res['fin_score']:.4f}"
            )

    # --------------------------------------------------
    # Distance Thresholds
    # --------------------------------------------------
    print("\n--- Distance Threshold Table ---")

    threshold_results = generate_distance_thresholds(baseline_results)

    print("Sample Size | Routes | Level | Multiplier | D_base | Distance Limit")
    print("-" * 80)

    for th in threshold_results:
        print(
            f"{th['sample_size']:>11} | "
            f"{th['num_routes']:>6} | "
            f"{th['level']:<8} | "
            f"{th['multiplier']:>10.2f} | "
            f"{th['d_base']:>8.4f} | "
            f"{th['distance_limit']:>14.4f}"
        )

    # --------------------------------------------------
    # Penalty Fitness Test
    # --------------------------------------------------
    print("\n--- Penalty Fitness Test (Single Run) ---")

    exp_5_for_penalty = build_experiment_dataset(
        customers,
        sample_size=5,
        seed=RANDOM_SEED
    )

    customers_5 = exp_5_for_penalty["customers"]
    distance_matrix_5 = compute_distance_matrix(customers_5)

    test_solution = baseline_results[0]["best_solution"]
    tight_limit_5 = threshold_results[0]["distance_limit"]

    test_fit_no_limit = get_fitness(
        test_solution,
        customers=customers_5,
        distance_matrix=distance_matrix_5,
        vehicle_capacity=VEHICLE_CAPACITY,
        objective="env",
        c_d=C_D,
        c_t=C_T,
        c_v=C_V
    )

    test_fit_with_limit = get_fitness(
        test_solution,
        customers=customers_5,
        distance_matrix=distance_matrix_5,
        vehicle_capacity=VEHICLE_CAPACITY,
        objective="env",
        c_d=C_D,
        c_t=C_T,
        c_v=C_V,
        distance_limit=tight_limit_5,
        penalty_lambda=10.0
    )

    print("Fitness without limit:", round(test_fit_no_limit, 4))
    print("Fitness with tight limit:", round(test_fit_with_limit, 4))
    print("Tight limit 5:", round(tight_limit_5, 4))

    # --------------------------------------------------
    # Constrained Test
    # --------------------------------------------------
    print("\n--- Constrained Test (5 customers - TIGHT - ENV) ---")

    exp_5 = build_experiment_dataset(customers, sample_size=5, seed=RANDOM_SEED)
    customers_5 = exp_5["customers"]
    num_routes_5 = exp_5["num_routes"]
    distance_matrix_5 = compute_distance_matrix(customers_5)

    tight_limit_5 = threshold_results[0]["distance_limit"]

    print("Distance Limit:", round(tight_limit_5, 4))

    best_sol_c, best_fit_c, history_c = run_gga(
        customers=customers_5,
        distance_matrix=distance_matrix_5,
        vehicle_capacity=VEHICLE_CAPACITY,
        num_routes=num_routes_5,
        pop_size=POP_SIZE,
        iterations=50,
        objective="env",
        c_d=C_D,
        c_t=C_T,
        c_v=C_V,
        distance_limit=tight_limit_5,
        penalty_lambda=10.0
    )

    print("Constrained Best Fitness:", round(best_fit_c, 4))

    eval_c = evaluate_solution(
        best_sol_c,
        customers_5,
        distance_matrix_5,
        VEHICLE_CAPACITY,
        c_d=C_D,
        c_t=C_T,
        c_v=C_V
    )

    print("Env Score:", round(eval_c["env_score"], 4))
    print("Limit:", round(tight_limit_5, 4))

    # --------------------------------------------------
    # Pilot Experiment Grid
    # --------------------------------------------------
    print("\n--- Pilot Experiment Grid ---")

    pilot_thresholds = threshold_results

    pilot_results = run_full_experiment_grid(
        all_customers=customers,
        threshold_results=pilot_thresholds,
        vehicle_capacity=VEHICLE_CAPACITY,
        pop_size=POP_SIZE,
        iterations=50,
        seed=RANDOM_SEED,
        c_d=C_D,
        c_t=C_T,
        c_v=C_V,
        penalty_lambda=10.0,
        objectives=["env", "soc", "fin"]
    )

    print_experiment_summary(pilot_results)

    export_results_to_csv(
        pilot_results,
        file_path="full_experiment_results.csv"
    )


if __name__ == "__main__":
    main()