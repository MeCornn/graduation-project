def evaluate_route(route, customers, distance_matrix, vehicle_capacity):
    """
    route örneği: [0, 5, 7, 12, 0]
    """
    load = 0
    total_distance = 0.0
    arrival_times = []
    service_start_times = []

    current_time = 0.0

    for idx in range(1, len(route)):
        prev_node = route[idx - 1]
        curr_node = route[idx]

        travel_time = distance_matrix[prev_node][curr_node]
        total_distance += travel_time

        arrival_time = current_time + travel_time
        arrival_times.append(arrival_time)

        ready_time = customers[curr_node]["ready_time"]
        due_time = customers[curr_node]["due_time"]
        service_time = customers[curr_node]["service_time"]

        service_start = max(arrival_time, ready_time)
        service_start_times.append(service_start)

        if service_start > due_time:
            return {
                "feasible": False,
                "load": load,
                "distance": total_distance,
                "arrival_times": arrival_times,
                "service_start_times": service_start_times,
                "finish_time": service_start,
            }

        if curr_node != 0:
            load += customers[curr_node]["demand"]
            if load > vehicle_capacity:
                return {
                    "feasible": False,
                    "load": load,
                    "distance": total_distance,
                    "arrival_times": arrival_times,
                    "service_start_times": service_start_times,
                    "finish_time": service_start,
                }

        current_time = service_start + service_time

    return {
        "feasible": True,
        "load": load,
        "distance": total_distance,
        "arrival_times": arrival_times,
        "service_start_times": service_start_times,
        "finish_time": current_time,
    }


def evaluate_solution(
    solution,
    customers,
    distance_matrix,
    vehicle_capacity,
    c_d=1.0,
    c_t=0.2,
    c_v=10.0,
):
    total_distance = 0.0
    total_load = 0
    feasible = True

    total_qos = 0.0
    served_customers = 0

    total_route_time = 0.0
    number_of_routes = len(solution)

    for route in solution:
        route_result = evaluate_route(route, customers, distance_matrix, vehicle_capacity)

        if not route_result["feasible"]:
            feasible = False

        total_distance += route_result["distance"]
        total_load += route_result["load"]
        total_route_time += route_result["finish_time"]

        customer_nodes = [node for node in route[1:-1] if node != 0]

        for idx, node in enumerate(customer_nodes):
            if idx < len(route_result["service_start_times"]):
                t_i = route_result["service_start_times"][idx]
                e_i = customers[node]["ready_time"]
                l_i = customers[node]["due_time"]

                window_width = l_i - e_i

                if window_width > 0:
                    q_i = 1 - ((t_i - e_i) / window_width)
                    q_i = max(0.0, min(1.0, q_i))
                else:
                    q_i = 1.0

                total_qos += q_i
                served_customers += 1

    env_score = total_distance
    soc_score = total_qos / served_customers if served_customers > 0 else 0.0
    fin_score = (c_d * total_distance) + (c_t * total_route_time) + (c_v * number_of_routes)

    return {
        "feasible": feasible,
        "total_distance": total_distance,
        "total_load": total_load,
        "total_route_time": total_route_time,
        "number_of_routes": number_of_routes,
        "env_score": env_score,
        "soc_score": soc_score,
        "fin_score": fin_score,
    }