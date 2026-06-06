"""TSP utility functions: city generation, distance matrix, route cost."""

import numpy as np
import random

# Romanian cities with approximate coordinates (lat, lon scaled to canvas)
ROMANIAN_CITIES = {
    "Bucuresti":  (44.43, 26.10),
    "Cluj":       (46.77, 23.59),
    "Timisoara":  (45.75, 21.23),
    "Iasi":       (47.16, 27.59),
    "Brasov":     (45.65, 25.61),
    "Constanta":  (44.18, 28.65),
    "Craiova":    (44.32, 23.80),
    "Galati":     (45.43, 28.05),
    "Oradea":     (47.07, 21.92),
    "Ploiesti":   (44.94, 26.02),
    "Sibiu":      (45.79, 24.15),
    "Bacau":      (46.57, 26.91),
    "Targu Mures":(46.54, 24.56),
    "Baia Mare":  (47.66, 23.58),
    "Arad":       (46.17, 21.32),
    "Pitesti":    (44.86, 24.87),
    "Ramnicu":    (45.10, 24.37),
    "Suceava":    (47.63, 26.25),
    "Deva":       (45.88, 22.91),
    "Alba Iulia": (46.07, 23.57),
}


def generate_random_cities(n: int, seed: int = 42, canvas_size: float = 100.0):
    """Generate n random cities as (x, y) coordinates.

    Args:
        n: Number of cities.
        seed: Random seed for reproducibility.
        canvas_size: Coordinate range [0, canvas_size].

    Returns:
        List of (x, y) tuples.
    """
    rng = np.random.default_rng(seed)
    return [(float(rng.uniform(5, canvas_size - 5)),
             float(rng.uniform(5, canvas_size - 5))) for _ in range(n)]


def get_romanian_cities(n: int = 20):
    """Return the first n Romanian cities as (x, y) on a normalised canvas.

    Args:
        n: Number of cities (max 20).

    Returns:
        Tuple of (city_names, city_coords) where coords are scaled to [0,100].
    """
    items = list(ROMANIAN_CITIES.items())[:n]
    names = [c[0] for c in items]
    lats = [c[1][0] for c in items]
    lons = [c[1][1] for c in items]

    lat_min, lat_max = min(lats), max(lats)
    lon_min, lon_max = min(lons), max(lons)

    coords = [
        (
            10 + 80 * (lon - lon_min) / (lon_max - lon_min),
            10 + 80 * (lat - lat_min) / (lat_max - lat_min),
        )
        for lat, lon in zip(lats, lons)
    ]
    return names, coords


def euclidean_distance(a, b):
    """Euclidean distance between two (x, y) points."""
    return np.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def build_distance_matrix(cities):
    """Build full NxN distance matrix from city coordinates.

    Args:
        cities: List of (x, y) tuples.

    Returns:
        2D numpy array of distances.
    """
    n = len(cities)
    matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                matrix[i][j] = euclidean_distance(cities[i], cities[j])
    return matrix


def route_cost(route, matrix):
    """Total cost of a TSP route (includes return to start).

    Args:
        route: List/tuple of city indices.
        matrix: Distance matrix.

    Returns:
        Float total cost.
    """
    n = len(route)
    return sum(matrix[route[i]][route[(i + 1) % n]] for i in range(n))


def generate_int_matrix(n: int, seed: int = 42, low: int = 1, high: int = 100):
    """Generate a random symmetric integer distance matrix (for BKT benchmarks).

    Args:
        n: Matrix size.
        seed: Random seed.
        low: Minimum distance.
        high: Maximum distance.

    Returns:
        2D numpy array.
    """
    rng = np.random.default_rng(seed)
    m = rng.integers(low, high + 1, size=(n, n))
    m = (m + m.T) // 2
    np.fill_diagonal(m, 0)
    return m.astype(float)
