import random


def get_route_count(sample_size: int) -> int:
    route_map = {
        5: 2,
        10: 3,
        20: 6,
        50: 8,
        100: 12,
    }

    if sample_size not in route_map:
        raise ValueError(f"Unsupported sample size: {sample_size}")

    return route_map[sample_size]


def build_nested_customer_order(customers: list[dict], seed: int = 42) -> list[int]:
    """
    Depot hariç müşteri id'lerini alır, sabit seed ile bir kez karıştırır.
    Geriye tek bir sabit müşteri sırası döner.
    """
    customer_ids = [c["id"] for c in customers if c["id"] != 0]

    rng = random.Random(seed)
    rng.shuffle(customer_ids)

    return customer_ids


def build_customer_subset(
    customers: list[dict],
    ordered_customer_ids: list[int],
    sample_size: int
) -> list[dict]:
    """
    İç içe geçmiş müşteri alt kümesini üretir.
    Depot her zaman dahil edilir.

    Önemli:
    Alt kümede customer id'leri yeniden 0,1,2,... şeklinde indexlenir.
    Orijinal id bilgisi original_id alanında saklanır.
    """

    selected_original_ids = set(ordered_customer_ids[:sample_size])

    selected_customers = [
        c for c in customers
        if c["id"] == 0 or c["id"] in selected_original_ids
    ]

    selected_customers = sorted(selected_customers, key=lambda x: x["id"])

    reindexed_customers = []

    for new_id, customer in enumerate(selected_customers):
        new_customer = customer.copy()
        new_customer["original_id"] = customer["id"]
        new_customer["id"] = new_id
        reindexed_customers.append(new_customer)

    return reindexed_customers


def build_experiment_dataset(
    customers: list[dict],
    sample_size: int,
    seed: int = 42
) -> dict:
    """
    Tek bir deney dataset'i döndürür:
    - subset customers
    - route count
    - ordered ids
    """
    ordered_customer_ids = build_nested_customer_order(customers, seed=seed)
    subset_customers = build_customer_subset(customers, ordered_customer_ids, sample_size)
    num_routes = get_route_count(sample_size)

    return {
        "sample_size": sample_size,
        "seed": seed,
        "ordered_customer_ids": ordered_customer_ids,
        "customers": subset_customers,
        "num_routes": num_routes,
    }