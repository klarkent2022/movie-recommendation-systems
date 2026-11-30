import sys
import numpy as np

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
    # Rows follow the sorted user IDs, columns the sorted movie IDs; 0 = not rated.
    user_idx = {u: i for i, u in enumerate(users)}
    movie_idx = {m: j for j, m in enumerate(movies)}
    matrix = np.zeros([len(users), len(movies)])
    for line in lines:
        matrix[user_idx[line[0]], movie_idx[line[1]]] = line[2]

    # Subtract each user's mean rating from the ratings they gave.
    norm_matrix = np.copy(matrix)
    for i in range(len(norm_matrix)):
        rated = norm_matrix[i] != 0
        norm_matrix[i][rated] -= np.mean(norm_matrix[i][rated])

    return matrix, norm_matrix, user_idx

def cosine_to(vectors, target):
    # Cosine similarity between each row of `vectors` and `target`.
    # Vectors with zero length (e.g. a user who gave every movie the same
    # rating) get -inf so they are never chosen as "similar".
    norms = np.linalg.norm(vectors, axis=1) * np.linalg.norm(target)
    sims = np.full(len(vectors), -np.inf)
    ok = norms != 0
    sims[ok] = (vectors[ok] @ target) / norms[ok]
    return sims

def top_n(scores, n):
    # Indices of the n highest scores; ties keep the lower index (stable).
    return np.argsort(-scores, kind='stable')[:n]

def similarUsers(norm_matrix, userRow):
    similarities = cosine_to(norm_matrix, norm_matrix[userRow])
    similarities[userRow] = -np.inf
    return top_n(similarities, 10)

def average_known(values):
    rated = values[values != 0]
    return float(np.mean(rated)) if len(rated) else 0.0

def recommend(predicted_ratings):
    # Highest predicted rating first; ties broken by the lower movie ID.
    return sorted(predicted_ratings, key=lambda x: (-x[1], x[0]))[0:5]

def recommendUserBased(matrix, userRow, sim_users, movies, candidates):
    predicted_ratings = []
    for j in candidates:
        predicted_ratings.append((movies[j], average_known(matrix[sim_users, j])))
    return recommend(predicted_ratings)

def recommendItemBased(matrix, norm_matrix, userRow, movies, candidates):
    # Similar movies are searched among movies with ID > 1000.
    pool = np.array([j for j, m in enumerate(movies) if m > 1000])
    pool_vectors = norm_matrix[:, pool].T
    predicted_ratings = []
    for j in candidates:
        similarities = cosine_to(pool_vectors, norm_matrix[:, j])
        sim_movies = pool[top_n(similarities, 10)]
        predicted_ratings.append((movies[j], average_known(matrix[userRow, sim_movies])))
    return recommend(predicted_ratings)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python3 "collaborative filtering.py" <ratings_file> [user_id]', file=sys.stderr)
        sys.exit(1)

    file_path = sys.argv[1]
    userID = int(sys.argv[2]) if len(sys.argv) > 2 else 600

    lines, users, movies = get_datapoints(file_path)
    matrix, norm_matrix, user_idx = get_util_matrix(lines, users, movies)
    if userID not in user_idx:
        print("User %d does not appear in %s" % (userID, file_path), file=sys.stderr)
        sys.exit(1)
    userRow = user_idx[userID]

    # Recommend movies with ID <= 1000 that the user has not rated yet.
    candidates = [j for j, m in enumerate(movies) if m <= 1000 and matrix[userRow, j] == 0]

    sim_users = similarUsers(norm_matrix, userRow)
    recommendationsUserBased = recommendUserBased(matrix, userRow, sim_users, movies, candidates)
    for (movieID, rating) in recommendationsUserBased:
        print(str(movieID) + "\t" + str(rating))

    recommendationsItemBased = recommendItemBased(matrix, norm_matrix, userRow, movies, candidates)
    for (movieID, rating) in recommendationsItemBased:
        print(str(movieID) + "\t" + str(rating))
