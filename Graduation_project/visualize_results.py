import pandas as pd
import matplotlib.pyplot as plt


def plot_distance_vs_customer_size(df):
    grouped = df.groupby(
        ["sample_size", "objective"]
    )["env_score"].mean().reset_index()

    plt.figure(figsize=(10, 6))

    for obj in grouped["objective"].unique():
        subset = grouped[grouped["objective"] == obj]

        plt.plot(
            subset["sample_size"],
            subset["env_score"],
            marker="o",
            label=obj
        )

    plt.title("Routing Distance vs Customer Size")
    plt.xlabel("Customer Size")
    plt.ylabel("Average Routing Distance")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("distance_vs_customer_size.png")
    plt.show()


def plot_qos_vs_cost(df):
    plt.figure(figsize=(10, 6))

    for obj in df["objective"].unique():
        subset = df[df["objective"] == obj]

        plt.scatter(
            subset["fin_score"],
            subset["soc_score"],
            label=obj,
            s=80,
            alpha=0.8
        )

    plt.title("QoS vs Operational Cost")
    plt.xlabel("Operational Cost")
    plt.ylabel("QoS Score")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("qos_vs_cost.png")
    plt.show()


def main():
    df = pd.read_csv("full_experiment_results.csv")

    print("\nLoaded results:")
    print(df.head())

    plot_distance_vs_customer_size(df)
    plot_qos_vs_cost(df)


if __name__ == "__main__":
    main()