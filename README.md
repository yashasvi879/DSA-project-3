# Link Prediction in Undirected Networks

Implementation of undirected graph link prediction using adjacency lists, **Jaccard's Coefficient**, and **Katz's Score** (computed with Breadth-First Search), paired with an interactive browser explorer for inspecting graphs, neighbor intersections, and path counts.

## Quick Start in VS Code

### Option 1: Run the Python Assignment (Zero Dependencies)
1. Open this folder in **VS Code**.
2. Place `contact-high-school-proj-graph.txt` in the root folder (if omitted, `sample_graph.txt` is used automatically for testing).
3. Press **`F5`** (or open the Run & Debug panel and select **Run Link Prediction (Python)**), **or** run in the terminal:
   ```bash
   python link_prediction.py -k 10
   ```
4. The top $K$ predictions are printed to the terminal and written to **`Jaccard.txt`** and **`Katz.txt`** in the same directory.

### Run Unit Tests
In VS Code Run & Debug, select **Run Unit Tests (Python)**, or run:
```bash
python -m unittest test_link_prediction.py -v
```

### Command-Line Options
```bash
python link_prediction.py --input contact-high-school-proj-graph.txt -k 15 --beta 0.1 --max-len 6
```

---

### Option 2: Run the Interactive Web Visualizer
Requires Node.js:
```bash
npm install
npm run dev
```
Then open `http://localhost:3000` in your browser. You can upload `contact-high-school-proj-graph.txt`, inspect adjacency lists, click any predicted edge to visualize shared neighbors and path contributions, and export `Jaccard.txt` and `Katz.txt`.

## Project Structure
- `link_prediction.py` — Pure Python implementation (standard library only, no graph packages).
- `test_link_prediction.py` — Unit tests covering adjacency lists, Jaccard, BFS Katz counts, and file output.
- `DESIGN.md` — Architecture, algorithm design, and complexity analysis.
- `sample_graph.txt` — Built-in sample network (`i j w` format) for quick verification.
- `.vscode/` — Preconfigured VS Code launch and task settings for one-click execution.
- `src/` — Interactive web interface for graph exploration and score inspection.
