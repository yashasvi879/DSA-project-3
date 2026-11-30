# Design Explanation — Link Prediction in Undirected Networks

## 1. Problem Overview
Given an undirected, unweighted graph $G(V, E)$ with no self-edges or multiple edges, let $U$ denote the universal set of all $\frac{|V|(|V|-1)}{2}$ possible vertex pairs. The set $U - E$ contains all nonexistent edges. The goal is to predict the top $K$ most likely missing links in $U - E$ using two structural similarity metrics: **Jaccard's Coefficient ($JC$)** and **Katz's Score ($KS_\beta$)**.

---

## 2. Part 1 — Graph Representation (Adjacency Lists)
- **Input Parsing (`load_graph_adjacency_list`)**: Reads lines formatted as `i j w`, ignores the weight `w` (treating every edge as unweighted with weight `1`), ignores self-edges (`i == j`), and deduplicates undirected edges.
- **Data Structure**:
  - During loading, a dictionary of sets (`dict[int, set[int]]`) ensures duplicate edges in either direction (`i j` and `j i`) are stored only once.
  - Once parsed, the graph is finalized as sorted adjacency lists `adj_list: dict[int, list[int]]` alongside a sorted vertex list `vertices: list[int]`.
- **Space Complexity**: $O(|V| + |E|)$, requiring minimal memory compared to a $|V| \times |V|$ adjacency matrix.

---

## 3. Part 2 — Scoring Functions

### A. Jaccard's Coefficient (`compute_jaccard_scores`)
For every nonexistent edge $e = \langle v^1, v^2 \rangle \in U - E$:
$$JC(e) = \frac{|\Gamma(v^1) \cap \Gamma(v^2)|}{|\Gamma(v^1) \cup \Gamma(v^2)|}$$
- $\Gamma(v)$ is obtained directly from the adjacency list of $v$.
- To compute intersection size quickly, we iterate over the smaller of the two neighbor sets and count membership in the larger set, then compute union size via inclusion–exclusion: $|\Gamma(v^1)| + |\Gamma(v^2)| - |\Gamma(v^1) \cap \Gamma(v^2)|$.
- **Time Complexity**: $O(|V|^2 \cdot \bar{d})$, where $\bar{d}$ is the average vertex degree. For $|V|=327, |E|=5818$, all $47{,}483$ nonexistent pairs are scored in under $0.1$ seconds.

### B. Katz's Score via BFS (`compute_katz_scores`)
For every nonexistent edge $e = \langle v^1, v^2 \rangle \in U - E$ with $\beta = 0.1$:
$$KS_\beta(e) = \sum_{l=2}^{6} \beta^l \cdot |paths^l_{v^1, v^2}|$$
- **BFS Level-Propagation (`bfs_path_counts_from_source`)**: Starting from each vertex $s \in V$, Breadth-First Search advances layer by layer from depth $l = 1$ to $l = 6$.
  - At depth $0$, `current_level = {s: 1}`.
  - At each depth $l$, every vertex $u$ in the BFS queue passes its accumulated path count `current_level[u]` to each neighbor $nbr \in adj\_list[u]$ in `next_level`.
  - For depths $2 \le l \le 6$, any reached vertex $t > s$ that is not already adjacent to $s$ has $\beta^l \cdot \text{next\_level}[t]$ added to its Katz score.
- **Why Level-by-Level BFS**: Standard BFS level propagation computes exact length-$l$ path counts in $O(L \cdot |V| \cdot (|V| + |E|))$ time ($L = 6$), avoiding exponential backtracking while remaining completely free of external graph libraries.

---

## 4. Extensibility for Evaluation Modifications
Each stage is isolated into standalone functions:
- Adding a new similarity metric (e.g., Common Neighbors, Adamic-Adar, or Preferential Attachment) only requires adding one scoring function taking `(vertices, adj_list)` and calling `write_results_file`.
- Changing $\beta$, the path length bound $L$, or $K$ is exposed via both CLI flags (`--beta`, `--max-len`, `-k`) and module constants.
