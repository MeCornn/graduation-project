from data_loader import compute_distance_matrix
from data_sampling import build_experiment_dataset
from evaluator import evaluate_solution
from gga import run_gga


def run_single_constrained_experiment(
    all_customers,
    sample_size,
    num_routes,
    distance_limit,
    objective,
    vehicle_capacity,
    pop_size,
    iterations,
    seed=42,
    c_d=1.0,
    c_t=0.2,
    c_v=10.0,
    penalty_lambda=10.0
):
    exp_data = build_experiment_dataset(
        customers=all_customers,
        sample_size=sample_size,
        seed=seed
    )

    subset_customers = exp_data["customers"]
    subset_distance_matrix = compute_distance_matrix(subset_customers)

    best_solution, best_fitness, history = run_gga(
        customers=subset_customers,
        distance_matrix=subset_distance_matrix,
        vehicle_capacity=vehicle_capacity,
        num_routes=num_routes,
        pop_size=pop_size,
        iterations=iterations,
        objective=objective,
        c_d=c_d,
        c_t=c_t,
        c_v=c_v,
        distance_limit=distance_limit,
        penalty_lambda=penalty_lambda
    )

    if best_solution is None:
        return {
            "sample_size": sample_size,
            "num_routes": num_routes,
            "distance_limit": distance_limit,
            "objective": objective,
            "best_fitness": None,
            "env_score": None,
            "soc_score": None,
            "fin_score": None,
            "distance_violation": None,
            "feasible": False,
        }

    eval_result = evaluate_solution(
        best_solution,
        subset_customers,
        subset_distance_matrix,
        vehicle_capacity,
        c_d=c_d,
        c_t=c_t,
        c_v=c_v
    )

    distance_violation = max(0.0, eval_result["env_score"] - distance_limit)

    return {
        "sample_size": sample_size,
        "num_routes": num_routes,
        "distance_limit": distance_limit,
        "objective": objective,
        "best_fitness": best_fitness,
        "env_score": eval_result["env_score"],
        "soc_score": eval_result["soc_score"],
        "fin_score": eval_result["fin_score"],
        "distance_violation": distance_violation,
        "feasible": eval_result["feasible"],
    }


def run_full_experiment_grid(
    all_customers,
    threshold_results,
    vehicle_capacity,
    pop_size,
    iterations,
    seed=42,
    c_d=1.0,
    c_t=0.2,
    c_v=10.0,
    penalty_lambda=10.0,
    objectives=None
):
    if objectives is None:
        objectives = ["env", "soc", "fin"]

    all_results = []

    for th in threshold_results:
        for objective in objectives:
            print(
                f"\nRunning experiment | "
                f"N={th['sample_size']} | "
                f"Level={th['level']} | "
                f"Objective={objective}"
            )

            result = run_single_constrained_experiment(
                all_customers=all_customers,
                sample_size=th["sample_size"],
                num_routes=th["num_routes"],
                distance_limit=th["distance_limit"],
                objective=objective,
                vehicle_capacity=vehicle_capacity,
                pop_size=pop_size,
                iterations=iterations,
                seed=seed,
                c_d=c_d,
                c_t=c_t,
                c_v=c_v,
                penalty_lambda=penalty_lambda
            )

            result["level"] = th["level"]
            result["multiplier"] = th["multiplier"]
            result["d_base"] = th["d_base"]

            all_results.append(result)

    return all_results


def print_experiment_summary(results):
    print("\n--- Full Experiment Summary ---")
    print(
        "N | Level | Obj | Limit | Distance | Violation | QoS | Cost | Fitness"
    )
    print("-" * 95)

    for r in results:
        if r["best_fitness"] is None:
            print(
                f"{r['sample_size']:>3} | "
                f"{r['level']:<8} | "
                f"{r['objective']:<3} | FAILED"
            )
        else:
            print(
                f"{r['sample_size']:>3} | "
                f"{r['level']:<8} | "
                f"{r['objective']:<3} | "
                f"{r['distance_limit']:>8.2f} | "
                f"{r['env_score']:>8.2f} | "
                f"{r['distance_violation']:>9.2f} | "
                f"{r['soc_score']:>5.4f} | "
                f"{r['fin_score']:>8.2f} | "
                f"{r['best_fitness']:>8.2f}"
            )