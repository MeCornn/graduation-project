from data_loader import compute_distance_matrix
from data_sampling import build_experiment_dataset
from gga import run_gga
from evaluator import evaluate_solution


def run_environmental_baseline(
    all_customers,
    sample_size,
    vehicle_capacity,
    pop_size,
    iterations,
    seed=42,
    c_d=1.0,
    c_t=0.2,
    c_v=10.0
):
    exp_data = build_experiment_dataset(
        customers=all_customers,
        sample_size=sample_size,
        seed=seed
    )

    subset_customers = exp_data["customers"]
    num_routes = exp_data["num_routes"]

    subset_distance_matrix = compute_distance_matrix(subset_customers)

    best_solution, best_fitness, history = run_gga(
        customers=subset_customers,
        distance_matrix=subset_distance_matrix,
        vehicle_capacity=vehicle_capacity,
        num_routes=num_routes,
        pop_size=pop_size,
        iterations=iterations,
        objective="env",
        c_d=c_d,
        c_t=c_t,
        c_v=c_v
    )

    if best_solution is None:
        return {
            "sample_size": sample_size,
            "num_routes": num_routes,
            "best_solution": None,
            "best_fitness": None,
            "env_score": None,
            "soc_score": None,
            "fin_score": None,
            "history": history,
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

    return {
        "sample_size": sample_size,
        "num_routes": num_routes,
        "best_solution": best_solution,
        "best_fitness": best_fitness,
        "env_score": eval_result["env_score"],
        "soc_score": eval_result["soc_score"],
        "fin_score": eval_result["fin_score"],
        "history": history,
    }

def run_all_environmental_baselines(
    all_customers,
    sample_sizes,
    vehicle_capacity,
    pop_size,
    iterations,
    seed=42,
    c_d=1.0,
    c_t=0.2,
    c_v=10.0
):
    results = []

    for sample_size in sample_sizes:
        print(f"\nRunning environmental baseline for {sample_size} customers...")

        result = run_environmental_baseline(
            all_customers=all_customers,
            sample_size=sample_size,
            vehicle_capacity=vehicle_capacity,
            pop_size=pop_size,
            iterations=iterations,
            seed=seed,
            c_d=c_d,
            c_t=c_t,
            c_v=c_v
        )

        results.append(result)

    return results