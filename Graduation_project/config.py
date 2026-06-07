VEHICLE_CAPACITY = 200
NUM_ROUTES = 12

# env | soc | fin
OBJECTIVE = "env"

# Financial objective coefficients
C_D = 1.0   # distance cost
C_T = 0.2   # time cost
C_V = 10.0  # fixed vehicle cost per route

POP_SIZE = 10
ITERATIONS = 50
RANDOM_SEED = 42

DATA_PATH = r"C:\Users\PC\Downloads\C101.csv"