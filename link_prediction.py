"""
Link Prediction in Undirected Networks
=====================================
Lab Examination 3 Project — Link Prediction using Adjacency Lists

Implements:
  Part 1: Reads an undirected edge list (ignoring edge weights) and stores
          the graph G(V, E) using adjacency lists without any graph libraries.
  Part 2: Ranks all nonexistent edges (U - E) using:
            1. Jaccard's Coefficient (JC)
            2. Katz's Score (KS_beta) for path lengths l = 2..6 using BFS
          Prints the top-K ranked edges and saves them to Jaccard.txt and Katz.txt.
"""

import argparse
from collections import defaultdict, deque
import os
import sys
import time
from typing import Dict, List, Optional, Set, Tuple


# Default parameters from the project specification
DEFAULT_BETA = 0.1
DEFAULT_MAX_PATH_LENGTH = 6
DEFAULT_TOP_K = 10
PRIMARY_DATASET = "contact-high-school-proj-graph.txt"
FALLBACK_DATASET = "sample_graph.txt"


def load_graph_adjacency_list(filepath: str) -> Tuple[List[int], Dict[int, List[int]]]:
    """
    Part 1: Load an undirected, unweighted graph G(V, E) from an edge list file
    and represent it using adjacency lists.

    Each non-comment line is expected in the format: `i j w` (or `i j`).
    Per the specification:
      - Edge weight `w` is ignored (treated as 1).
      - Self-edges (i == j) and duplicate edges are ignored.

    Returns:
      vertices: Sorted list of all vertex IDs in V.
      adj_list: Dictionary mapping each vertex v to a sorted list of its neighbors.
    """
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Input graph file not found: {filepath}")

    neighbor_sets: Dict[int, Set[int]] = defaultdict(set)

    with open(filepath, "r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.split()
            if len(parts) < 2:
                raise ValueError(
                    f"Invalid edge format at line {line_num}: '{raw_line.strip()}'"
                )

            u = int(parts[0])
            v = int(parts[1])

            # Ensure isolated vertices (if any) are still registered, skip self-edges
            if u == v:
                neighbor_sets[u]
                continue

            # Undirected edge: add both directions (sets prevent multiple edges)
            neighbor_sets[u].add(v)
            neighbor_sets[v].add(u)

    vertices = sorted(neighbor_sets.keys())
    # Convert neighbor sets into sorted adjacency lists
    adj_list: Dict[int, List[int]] = {
        v: sorted(neighbor_sets[v]) for v in vertices
    }
    return vertices, adj_list


def count_edges(adj_list: Dict[int, List[int]]) -> int:
    """Return |E| for an undirected graph stored as adjacency lists."""
    return sum(len(neighbors) for neighbors in adj_list.values()) // 2


def compute_jaccard_scores(
    vertices: List[int],
    adj_list: Dict[int, List[int]],
) -> List[Tuple[int, int, float]]:
    """
    Compute Jaccard's Coefficient (JC) for every nonexistent edge e = <v1, v2> in U - E.

        JC(e) = |Gamma(v1) intersect Gamma(v2)| / |Gamma(v1) union Gamma(v2)|

    where Gamma(v) is the neighbor set of vertex v obtained from the adjacency list.
    Returns all pairs in U - E sorted by non-increasing JC score (tie-broken by v1, v2).
    """
    # Build O(1) lookup sets from the adjacency lists
    neighbor_sets: Dict[int, Set[int]] = {
        v: set(adj_list[v]) for v in vertices
    }

    scored_edges: List[Tuple[int, int, float]] = []
    num_vertices = len(vertices)

    for idx_i in range(num_vertices):
        u = vertices[idx_i]
        neighbors_u = neighbor_sets[u]
        deg_u = len(neighbors_u)

        for idx_j in range(idx_i + 1, num_vertices):
            v = vertices[idx_j]

            # Skip pairs that already share an edge in E
            if v in neighbors_u:
                continue

            neighbors_v = neighbor_sets[v]
            deg_v = len(neighbors_v)

            if deg_u == 0 and deg_v == 0:
                jc = 0.0
            else:
                # Iterate over the smaller neighbor set for fast intersection
                if deg_u <= deg_v:
                    common = sum(1 for nbr in neighbors_u if nbr in neighbors_v)
                else:
                    common = sum(1 for nbr in neighbors_v if nbr in neighbors_u)

                union_size = deg_u + deg_v - common
                jc = common / union_size if union_size > 0 else 0.0

            scored_edges.append((u, v, jc))

    # Sort by non-increasing JC score, then ascending vertex IDs for determinism
    scored_edges.sort(key=lambda item: (-item[2], item[0], item[1]))
    return scored_edges


def bfs_path_counts_from_source(
    source: int,
    adj_list: Dict[int, List[int]],
    max_length: int = DEFAULT_MAX_PATH_LENGTH,
) -> Dict[int, Dict[int, int]]:
    """
    Use level-by-level Breadth-First Search (BFS) starting from `source` to count
    the number of paths of exact length l (for 1 <= l <= max_length) to every
    reachable vertex.

    Returns:
      counts_by_length[l][target] = |paths^l_{source, target}|
    """
    counts_by_length: Dict[int, Dict[int, int]] = {}

    # Queue holds vertices at the current BFS depth along with their path count
    # at that depth. Using a frontier dictionary aggregates equal-depth arrivals
    # cleanly in O(|E|) per level.
    current_level: Dict[int, int] = {source: 1}

    for length in range(1, max_length + 1):
        queue = deque(current_level.keys())
        next_level: Dict[int, int] = defaultdict(int)

        while queue:
            u = queue.popleft()
            ways_to_u = current_level[u]
            for nbr in adj_list[u]:
                next_level[nbr] += ways_to_u

        counts_by_length[length] = dict(next_level)
        current_level = next_level
        if not current_level:
            break

    return counts_by_length


def compute_katz_scores(
    vertices: List[int],
    adj_list: Dict[int, List[int]],
    beta: float = DEFAULT_BETA,
    max_length: int = DEFAULT_MAX_PATH_LENGTH,
) -> List[Tuple[int, int, float]]:
    """
    Compute Katz's Score (KS_beta) for every nonexistent edge e = <v1, v2> in U - E:

        KS_beta(e) = sum_{l=2}^{max_length} (beta^l * |paths^l_{v1, v2}|)

    Uses BFS from each vertex to accumulate exact path counts of length l = 2..6.
    Returns all pairs in U - E sorted by non-increasing KS_beta score.
    """
    neighbor_sets: Dict[int, Set[int]] = {
        v: set(adj_list[v]) for v in vertices
    }
    beta_powers = {l: beta ** l for l in range(2, max_length + 1)}

    # Accumulate scores for unordered pairs (u, v) with u < v
    pair_scores: Dict[Tuple[int, int], float] = {}
    num_vertices = len(vertices)

    for idx_i in range(num_vertices):
        u = vertices[idx_i]
        neighbors_u = neighbor_sets[u]
        for idx_j in range(idx_i + 1, num_vertices):
            v = vertices[idx_j]
            if v not in neighbors_u:
                pair_scores[(u, v)] = 0.0

    for u in vertices:
        neighbors_u = neighbor_sets[u]
        counts_by_length = bfs_path_counts_from_source(
            u, adj_list, max_length=max_length
        )

        for length in range(2, max_length + 1):
            level_counts = counts_by_length.get(length)
            if not level_counts:
                continue
            weight = beta_powers[length]

            for v, path_count in level_counts.items():
                # Only count each unordered nonexistent pair once (u < v)
                if v > u and v not in neighbors_u:
                    pair_scores[(u, v)] += weight * path_count

    scored_edges = [(u, v, score) for (u, v), score in pair_scores.items()]
    scored_edges.sort(key=lambda item: (-item[2], item[0], item[1]))
    return scored_edges


def write_results_file(
    output_path: str,
    metric_name: str,
    ranked_edges: List[Tuple[int, int, float]],
    k: int,
) -> None:
    """Write the top-K ranked nonexistent edges and their scores to a text file."""
    top_k = ranked_edges[:k]
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"# Top {len(top_k)} Predicted Nonexistent Edges ({metric_name})\n")
        f.write("# Rank\tv1\tv2\tScore\n")
        for rank, (u, v, score) in enumerate(top_k, start=1):
            f.write(f"{rank}\t{u}\t{v}\t{score:.10f}\n")


def print_top_k(
    title: str,
    ranked_edges: List[Tuple[int, int, float]],
    k: int,
) -> None:
    """Print the top-K ranked edges cleanly to standard output."""
    top_k = ranked_edges[:k]
    print(f"\n=== {title} (Top {len(top_k)}) ===")
    print(f"{'Rank':<6} {'Edge <v1, v2>':<18} {'Score':<16}")
    print("-" * 42)
    for rank, (u, v, score) in enumerate(top_k, start=1):
        edge_label = f"<{u}, {v}>"
        print(f"{rank:<6} {edge_label:<18} {score:.10f}")


def resolve_dataset_path(user_path: Optional[str]) -> str:
    """
    Locate the graph input file automatically so running from VS Code or terminal
    works without extra configuration.
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))

    if user_path:
        if os.path.isabs(user_path) and os.path.isfile(user_path):
            return user_path
        rel_candidate = os.path.join(script_dir, user_path)
        if os.path.isfile(rel_candidate):
            return rel_candidate
        if os.path.isfile(user_path):
            return user_path
        raise FileNotFoundError(f"Specified input file does not exist: {user_path}")

    # Search common locations for the official dataset first
    candidates = [
        os.path.join(script_dir, PRIMARY_DATASET),
        os.path.join(script_dir, "contact-high-school-proj-graph", PRIMARY_DATASET),
        os.path.join(script_dir, "data", PRIMARY_DATASET),
        os.path.join(script_dir, FALLBACK_DATASET),
    ]

    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate

    raise FileNotFoundError(
        f"Could not find '{PRIMARY_DATASET}' or '{FALLBACK_DATASET}' in {script_dir}."
    )


def prompt_k_if_needed(cli_k: Optional[int], max_candidates: int) -> int:
    """Return K from CLI arguments, or prompt interactively (defaulting to 10)."""
    if cli_k is not None:
        if cli_k < 1:
            raise ValueError("K must be a positive integer.")
        return min(cli_k, max_candidates)

    if not sys.stdin.isatty():
        return min(DEFAULT_TOP_K, max_candidates)

    try:
        raw = input(
            f"Enter K (number of top nonexistent edges to predict) [default={DEFAULT_TOP_K}]: "
        ).strip()
        if not raw:
            return min(DEFAULT_TOP_K, max_candidates)
        k_val = int(raw)
        if k_val < 1:
            print(f"K must be >= 1. Using default K={DEFAULT_TOP_K}.")
            return min(DEFAULT_TOP_K, max_candidates)
        return min(k_val, max_candidates)
    except (ValueError, EOFError):
        print(f"Invalid input. Using default K={DEFAULT_TOP_K}.")
        return min(DEFAULT_TOP_K, max_candidates)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Link Prediction on Undirected Graphs (Jaccard & Katz)"
    )
    parser.add_argument(
        "-i",
        "--input",
        type=str,
        default=None,
        help="Path to edge list file (defaults to contact-high-school-proj-graph.txt if present)",
    )
    parser.add_argument(
        "-k",
        type=int,
        default=None,
        help="Number of top-ranked nonexistent edges to output (default prompts or uses 10)",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=DEFAULT_BETA,
        help="Damping factor beta for Katz score (default: 0.1)",
    )
    parser.add_argument(
        "--max-len",
        type=int,
        default=DEFAULT_MAX_PATH_LENGTH,
        help="Maximum path length l for Katz score (default: 6)",
    )
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_path = resolve_dataset_path(args.input)

    if os.path.basename(input_path) == FALLBACK_DATASET:
        print(
            f"Note: '{PRIMARY_DATASET}' was not found in the folder.\n"
            f"Running with included sample dataset '{FALLBACK_DATASET}'."
        )

    t0 = time.perf_counter()
    vertices, adj_list = load_graph_adjacency_list(input_path)
    num_v = len(vertices)
    num_e = count_edges(adj_list)
    total_possible = (num_v * (num_v - 1)) // 2
    num_nonexistent = total_possible - num_e

    print(f"Loaded graph from: {os.path.basename(input_path)}")
    print(f"|V| = {num_v}, |E| = {num_e}, |U - E| = {num_nonexistent}")

    k = prompt_k_if_needed(args.k, num_nonexistent)

    # Part 2.1: Jaccard's Coefficient
    t_jc_start = time.perf_counter()
    jaccard_ranked = compute_jaccard_scores(vertices, adj_list)
    t_jc_end = time.perf_counter()

    # Part 2.2: Katz's Score via BFS
    t_ks_start = time.perf_counter()
    katz_ranked = compute_katz_scores(
        vertices, adj_list, beta=args.beta, max_length=args.max_len
    )
    t_ks_end = time.perf_counter()

    print_top_k("Jaccard's Coefficient (JC)", jaccard_ranked, k)
    print_top_k(f"Katz's Score (KS_beta, beta={args.beta})", katz_ranked, k)

    jaccard_out = os.path.join(script_dir, "Jaccard.txt")
    katz_out = os.path.join(script_dir, "Katz.txt")

    write_results_file(jaccard_out, "Jaccard Coefficient", jaccard_ranked, k)
    write_results_file(katz_out, f"Katz Score (beta={args.beta})", katz_ranked, k)

    total_time = time.perf_counter() - t0
    print(f"\nSaved '{os.path.basename(jaccard_out)}' and '{os.path.basename(katz_out)}' in {script_dir}")
    print(
        f"Timing — Jaccard: {t_jc_end - t_jc_start:.3f}s | "
        f"Katz (BFS): {t_ks_end - t_ks_start:.3f}s | Total: {total_time:.3f}s"
    )


if __name__ == "__main__":
    main()
