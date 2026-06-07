import math
import numpy as np
import pandas as pd


def load_solomon_csv(file_path: str) -> list[dict]:
    df = pd.read_csv(file_path)

    customers = []
    for _, row in df.iterrows():
        customer = {
            "id": int(row["CUST NO."]) - 1,
            "x": float(row["XCOORD."]),
            "y": float(row["YCOORD."]),
            "demand": int(row["DEMAND"]),
            "ready_time": float(row["READY TIME"]),
            "due_time": float(row["DUE DATE"]),
            "service_time": float(row["SERVICE TIME"]),
        }
        customers.append(customer)

    return customers


def compute_distance_matrix(customers: list[dict]) -> np.ndarray:
    n = len(customers)
    dist = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            xi, yi = customers[i]["x"], customers[i]["y"]
            xj, yj = customers[j]["x"], customers[j]["y"]
            dist[i][j] = math.sqrt((xi - xj) ** 2 + (yi - yj) ** 2)

    return dist