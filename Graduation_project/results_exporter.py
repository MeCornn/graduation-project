import csv


def export_results_to_csv(results, file_path="experiment_results.csv"):
    if not results:
        print("Export edilecek sonuç bulunamadı.")
        return

    fieldnames = [
        "sample_size",
        "num_routes",
        "level",
        "multiplier",
        "d_base",
        "distance_limit",
        "objective",
        "best_fitness",
        "env_score",
        "soc_score",
        "fin_score",
        "distance_violation",
        "feasible",
    ]

    with open(file_path, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for row in results:
            clean_row = {field: row.get(field, None) for field in fieldnames}
            writer.writerow(clean_row)

    print(f"Sonuçlar CSV olarak kaydedildi: {file_path}")