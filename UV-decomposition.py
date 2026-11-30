# EE412 Movie Recommendation Challenge
import sys
import numpy as np
import math
import time
import os

LAMBDA = 10  # L2 regularization strength

start = time.time()
def get_datapoints(file_path):
    lines = []
    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            fields = line.split(',')
            lines.append([int(fields[0]), int(fields[1]), float(fields[2]), int(fields[3])])

    users = sorted(set(line[0] for line in lines))
    movies = sorted(set(line[1] for line in lines))

    return lines, users, movies


def get_util_matrix(lines, users, movies):
    # Missing ratings are stored as inf; `known` marks the real ratings.
    user_idx = {u: i for i, u in enumerate(users)}
    movie_idx = {m: j for j, m in enumerate(movies)}
    matrix = np.full([len(users), len(movies)], np.inf)
    for line in lines:
        matrix[user_idx[line[0]], movie_idx[line[1]]] = line[2]

    known = np.isfinite(matrix)
    norm_matrix = np.copy(matrix)
    diff = np.zeros(norm_matrix.shape)

    # Subtract each user's mean, then each movie's mean, over known ratings only.
    for i in range(norm_matrix.shape[0]):
        mean = np.mean(norm_matrix[i, known[i]])
        norm_matrix[i, known[i]] -= mean
        diff[i, :] += mean

    for j in range(norm_matrix.shape[1]):
        mean = np.mean(norm_matrix[known[:, j], j])
        norm_matrix[known[:, j], j] -= mean
        diff[:, j] += mean

    return matrix, norm_matrix, diff

def initialize(u, m, d):
    # Small random values: starting from zeros makes the first update divide by zero.
    rng = np.random.default_rng(0)
    U = rng.normal(0, 0.5, [u, d])
    V = rng.normal(0, 0.5, [d, m])
    return U, V


def rmse(UV, norm_matrix):
    known = np.isfinite(norm_matrix)
    return math.sqrt(np.mean((norm_matrix[known] - UV[known]) ** 2))


def update_U_column(M, known, U, V, s):
    # Optimal u_rs for every user r at once (each row's update is independent):
    # u_rs = sum_j v_sj (m_rj - sum_{k!=s} u_rk v_kj) / (sum_j v_sj^2 + LAMBDA), over known m_rj
    R = M - U @ V + np.outer(U[:, s], V[s, :])
    x = (R * known) @ V[s, :]
    y = known @ (V[s, :] ** 2) + LAMBDA
    U[:, s] = np.divide(x, y, out=U[:, s].copy(), where=y != 0)


def update_V_row(M, known, U, V, r):
    # Optimal v_rs for every movie s at once (each column's update is independent).
    R = M - U @ V + np.outer(U[:, r], V[r, :])
    x = U[:, r] @ (R * known)
    y = (U[:, r] ** 2) @ known + LAMBDA
    V[r, :] = np.divide(x, y, out=V[r, :].copy(), where=y != 0)


def train(norm_matrix, U, V):
    known = np.isfinite(norm_matrix)
    M = np.where(known, norm_matrix, 0.0)
    rmse_collection = []
    for i in range(30):
        for s in range(U.shape[1]):
            update_U_column(M, known, U, V, s)
        for r in range(V.shape[0]):
            update_V_row(M, known, U, V, r)
        UV = U @ V
        RMSE = rmse(UV, norm_matrix)
        # print(RMSE)
        rmse_collection.append((RMSE, UV))
    UV = min(rmse_collection, key=lambda x: x[0])[1]
    return UV

def find_avrg(matrix):
    return np.mean(matrix[np.isfinite(matrix)])

def predict(UV, userList, movieList, filePath):
    testFile = open(filePath, 'r')
    dir = os.getcwd()
    folder_path = os.path.join(dir, "output.txt")
    saveFile = open(folder_path, 'w')
    avg = find_avrg(UV)
    user_idx = {u: i for i, u in enumerate(userList)}
    movie_idx = {m: j for j, m in enumerate(movieList)}

    for lines in testFile:
        if not lines.strip():
            continue
        l = lines.strip().split(",")
        user = int(l[0])
        movie = int(l[1])
        timeStamp = l[3]
        if user in user_idx and movie in movie_idx:
            pred = UV[user_idx[user], movie_idx[movie]]
        else:
            pred = avg
        saveFile.write(str(user) + "," + str(movie) + "," + str(pred) + "," + timeStamp + "\n")
    testFile.close()
    saveFile.close()


if len(sys.argv) != 3:
    print("Usage: python3 UV-decomposition.py <ratings_file> <test_file>", file=sys.stderr)
    sys.exit(1)
file_path = sys.argv[1]
test_path = sys.argv[2]
lines, users, movies = get_datapoints(file_path)
matrix, norm_matrix, diff = get_util_matrix(lines, users, movies)
U, V = initialize(int(norm_matrix.shape[0]), int(norm_matrix.shape[1]), 5)
UV = train(norm_matrix, U, V)
UV += diff
UV = np.clip(UV, 0.5, 5.0)
predict(UV, users, movies, test_path)
end = time.time()
