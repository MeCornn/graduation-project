import pandas as pd


def main():
    file_path = "full_experiment_results.csv"

    df = pd.read_csv(file_path)

    print("\n--- Dataset Info ---")
    print(df.info())

    print("\n--- First Rows ---")
    print(df.head())

    print("\n--- Basic Summary ---")
    print(df[[
        "sample_size",
        "distance_limit",
        "objective",
        "env_score",
        "soc_score",
        "fin_score",
        "distance_violation",
        "feasible"
    ]].describe())

    print("\n--- Feasibility / Violation Summary by Sample Size ---")
    violation_summary = df.groupby("sample_size").agg(
        avg_distance=("env_score", "mean"),
        avg_qos=("soc_score", "mean"),
        avg_cost=("fin_score", "mean"),
        avg_violation=("distance_violation", "mean"),
        max_violation=("distance_violation", "max"),
        feasible_rate=("feasible", "mean")
    ).reset_index()

    print(violation_summary)

    print("\n--- Summary by Constraint Level ---")
    level_summary = df.groupby("level").agg(
        avg_distance=("env_score", "mean"),
        avg_qos=("soc_score", "mean"),
        avg_cost=("fin_score", "mean"),
        avg_violation=("distance_violation", "mean"),
        max_violation=("distance_violation", "max"),
        feasible_rate=("feasible", "mean")
    ).reset_index()

    print(level_summary)

    print("\n--- Summary by Objective ---")
    objective_summary = df.groupby("objective").agg(
        avg_distance=("env_score", "mean"),
        avg_qos=("soc_score", "mean"),
        avg_cost=("fin_score", "mean"),
        avg_violation=("distance_violation", "mean"),
        max_violation=("distance_violation", "max"),
        feasible_rate=("feasible", "mean")
    ).reset_index()

    print(objective_summary)

    print("\n--- Detailed Scenario Table ---")
    scenario_table = df[[
        "sample_size",
        "level",
        "objective",
        "distance_limit",
        "env_score",
        "distance_violation",
        "soc_score",
        "fin_score",
        "best_fitness"
    ]].sort_values(
        by=["sample_size", "level", "objective"]
    )

    print(scenario_table.to_string(index=False))

    violation_summary.to_csv("summary_by_sample_size.csv", index=False)
    level_summary.to_csv("summary_by_constraint_level.csv", index=False)
    objective_summary.to_csv("summary_by_objective.csv", index=False)
    scenario_table.to_csv("detailed_scenario_table.csv", index=False)

    print("\nSummary CSV files created:")
    print("- summary_by_sample_size.csv")
    print("- summary_by_constraint_level.csv")
    print("- summary_by_objective.csv")
    print("- detailed_scenario_table.csv")


if __name__ == "__main__":
    main()