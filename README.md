# Tic-Tac-Toe AI: minimax and alpha-beta pruning

A Tic-Tac-Toe game with an unbeatable computer player, built for the
Artificial Intelligence Lab practical project (Thebes Academy, Computer Science
Department, Level Four, first semester 2026-2027).

**Course topic:** game searching with minimax and alpha-beta pruning.

The project implements both searches from scratch, plays them against a human
through a Streamlit interface, and measures the cost of each one in game states
visited, so the pruning can be evaluated with numbers instead of adjectives.

## What is in the project

| File | Purpose |
| --- | --- |
| `game.py` | The rules: board, legal moves, win detection, terminal states. No AI code. |
| `agents.py` | The players: a random baseline, plain minimax, and minimax with alpha-beta pruning. Each search reports its chosen move, score, node count and time. |
| `app.py` | The Streamlit interface: play against the AI, choose the difficulty, watch the node count after every move. |
| `benchmark.py` | Runs both searches over a fixed set of positions, checks they agree, and writes `results/benchmark_results.csv` and `results/benchmark_chart.png`. |

## Requirements

- Python 3.9 or newer
- `streamlit`, `matplotlib`, `pandas` (installed from `requirements.txt`)

## Install

```bash
git clone https://github.com/eslam239857/ai-tic-tac-toe.git
cd ai-tic-tac-toe
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the game

```bash
streamlit run app.py
```

Then open <http://localhost:8501>.

The sidebar sets the AI difficulty, your mark and who starts. After every AI
move the right-hand panel shows which cell it played, how many game states it
visited, how long the search took, the position score, and how many branches
alpha-beta pruned. The table under the board keeps the whole game.

## Run the evaluation

```bash
python benchmark.py
```

This prints a table, rewrites `results/benchmark_results.csv` and redraws
`results/benchmark_chart.png`. It also asserts that both searches choose the
same move with the same score on every position, which is the correctness check
behind the comparison.

## How it works

### Board

The board is a tuple of nine cells (`X`, `O` or a space). `apply_move` returns a
new tuple, so the search never mutates or undoes state: no copying, no undo
stack, and the same position is always the same value.

### Minimax

The AI is the maximiser and the human is the minimiser. Terminal positions are
scored `10 - depth` for an AI win, `depth - 10` for a loss and `0` for a draw.
Subtracting the depth makes the AI prefer the fastest win and the slowest loss,
which is what stops it from wandering before delivering a win it can already
force. The recursion visits every reachable position and counts each visit, so
the node count is a direct measure of the work done.

### Alpha-beta pruning

The same recursion carries two bounds: `alpha`, the best score the maximiser
can already guarantee somewhere else in the tree, and `beta`, the best the
minimiser can guarantee. When `beta <= alpha`, the opponent would never allow
play to reach this branch, so the remaining moves are skipped and counted as
pruned. The move ordering (centre, then corners, then edges) is what makes the
pruning bite early: a strong move found first raises `alpha` sooner. Ordering
cannot change plain minimax's answer, because the whole tree is explored
either way, so the comparison stays fair.

### Interface

The interface is Streamlit. The board is a 3x3 grid of buttons; the game state
lives in `st.session_state`, and the AI answers inside the same click handler
that places the human's mark, so the page never shows a half-finished turn.

## Evaluation

Eleven fixed positions, from the empty board to a board with one empty cell,
each searched five times; the median time is reported. Node counts are
deterministic, so they are reported once.

| Position | Best move | Score | Minimax nodes | Alpha-beta nodes | Nodes saved | Minimax ms | Alpha-beta ms | Speed-up |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Empty board | 4 | 0 | 549,946 | 7,865 | 98.6% | 1392.3 | 22.5 | 61.9x |
| X on centre | 0 | 0 | 55,505 | 2,174 | 96.1% | 139.2 | 6.1 | 22.6x |
| Centre vs corner | 2 | 0 | 6,812 | 1,335 | 80.4% | 17.1 | 3.7 | 4.6x |
| Two marks each | 8 | 9 | 190 | 44 | 76.8% | 0.5 | 0.1 | 3.7x |
| X can win now | 2 | 9 | 157 | 38 | 75.8% | 0.4 | 0.1 | 3.5x |
| O must block | 2 | 0 | 935 | 54 | 94.2% | 2.4 | 0.2 | 14.9x |
| X must block | 8 | 9 | 146 | 38 | 74.0% | 0.4 | 0.1 | 3.3x |
| Mid-game, 5 marks | 7 | 9 | 38 | 20 | 47.4% | 0.1 | 0.1 | 1.7x |
| Mid-game, 7 marks | 7 | 9 | 4 | 4 | 0.0% | 0.0 | 0.0 | 0.9x |
| Trap position | 7 | 9 | 182 | 45 | 75.3% | 0.5 | 0.1 | 3.8x |
| Late game, 8 marks | 8 | 9 | 2 | 2 | 0.0% | 0.0 | 0.0 | 0.9x |
| **Total** | | | **613,917** | **11,619** | **98.1%** | **1552.9** | **33.1** | **46.9x** |

![Node counts per position and in total](results/benchmark_chart.png)

### What the numbers say

1. **The two searches never disagree.** On all eleven positions minimax and
   alpha-beta return the same move and the same score. That is the expected
   result: pruning only removes branches that cannot change the answer, so it
   cannot change the answer. Checking this is what makes the speed comparison
   meaningful.
2. **Pruning pays most where the tree is biggest.** The empty board is the worst
   case: 549,946 states collapse to 7,865, a 98.6% reduction and a 62x speed-up.
   Once the board is nearly full the tree is tiny, and alpha-beta saves nothing
   (0% on the last two positions), because there is almost nothing to skip.
3. **Node count is the honest measure, not milliseconds.** Time saved tracks
   nodes saved only loosely, because at these sizes most of the runtime is
   Python function-call overhead, not real work. The node count is
   deterministic and machine-independent; the timing column shows the practical
   effect.
4. **Perfect play is a draw.** From the empty board both searches return a score
   of 0, which is correct: Tic-Tac-Toe is a draw with perfect play from both
   sides. A score of 9 means a forced win found in one move.

## Limitations and next steps

- The search is exhaustive, which is fine for 3x3 but impossible for 4x4 or
  Connect Four. The natural next step is a depth limit with a heuristic
  evaluation function.
- No transposition table: the same position reached by different move orders is
  searched again. Memoising scores by board would cut the node count further.
- Only the two classic searches are compared. Monte-Carlo tree search or a
  genetic algorithm trained on board weights would make a second project.

## Author

Eslam Hesuien. Artificial Intelligence Lab practical project, 2026-2027.
