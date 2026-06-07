def generate_distance_thresholds(baseline_results, multipliers=None):
    """
    Baseline sonuçlarından distance threshold tablosu üretir.
    """

    if multipliers is None:
        multipliers = {
            "tight": 1.00,
            "moderate": 1.10,
            "relaxed": 1.25,
        }

    threshold_results = []

    for res in baseline_results:
        if res["env_score"] is None:
            continue

        d_base = res["env_score"]

        for level_name, multiplier in multipliers.items():
            threshold_results.append({
                "sample_size": res["sample_size"],
                "num_routes": res["num_routes"],
                "level": level_name,
                "multiplier": multiplier,
                "d_base": d_base,
                "distance_limit": d_base * multiplier,
            })

    return threshold_results