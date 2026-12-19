"""Benchmark plain minimax against alpha-beta pruning.

For a fixed set of board positions this script runs both searches, checks that
they agree on the best move and its score (a correctness check, not just a
speed test), and records the number of nodes visited, the number of branches
alpha-beta pruned, and the search time.

Outputs:
  * a table on stdout
  * results/benchmark_results.csv
  * results/benchmark_chart.png

Run:  python benchmark.py
"""

from __future__ import annotations

import csv
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (needs the Agg backend first)

from agents import AlphaBetaAgent, MinimaxAgent, SearchResult  # noqa: E402
from game import O, X, board_from_string, result  # noqa: E402

RESULTS_DIR = Path(__file__).parent / "results"

# How many times each search is timed.  Node counts are deterministic, so this
# only smooths the timing measurement; the median is reported.
REPEATS = 5


@dataclass(frozen=True)
class Position:
    label: str
    board: str      # nine characters: X, O, or a space / . / - / _ for empty
    to_move: str


# A fixed set covering the opening, the mid-game, forced wins, forced blocks
# and near-full boards.  Deeper positions matter because the tree below them
# is small; the empty board is the worst case.
POSITIONS: List[Position] = [
    Position("Empty board",        "         ", X),
    Position("X on centre",        "    X    ", O),
    Position("Centre vs corner",   "O   X    ", X),
    Position("Two marks each",     "XO OX    ", X),
    Position("X can win now",      "XX OO    ", X),
    Position("O must block",       "XX  O    ", O),
    Position("X must block",       "OOX  X   ", X),
    Position("Mid-game, 5 marks",  "XOXXO    ", O),
    Position("Mid-game, 7 marks",  "XOXXOO  X", O),
    Position("Trap position",      "OX  XO   ", X),
    Position("Late game, 8 marks", "XOXXXOOO ", X),
]


def validate(positions: List[Position]) -> None:
    """Reject positions that could not arise in a real game."""
    for position in positions:
        board = board_from_string(position.board)
        x_count = board.count(X)
        o_count = board.count(O)
        if not (x_count == o_count or x_count == o_count + 1):
            raise ValueError(
                f"{position.label}: impossible mark counts X={x_count} O={o_count}"
            )
        if result(board) is not None:
            raise ValueError(f"{position.label}: the game is already over")
        # X moves first, so when the counts are level it is X's turn and when
        # X is one mark ahead it is O's turn.
        expected = X if x_count == o_count else O
        if position.to_move != expected:
            raise ValueError(
                f"{position.label}: {position.to_move} to move, but counts imply {expected}"
            )


def time_search(agent, board: str, to_move: str) -> Tuple[SearchResult, float]:
    """Run a search REPEATS times; return the last result and the median time."""
    times = []
    search = None
    for _ in range(REPEATS):
        search = agent.choose_move(board, to_move)
        times.append(search.time_ms)
    return search, statistics.median(times)


def main() -> None:
    validate(POSITIONS)
    RESULTS_DIR.mkdir(exist_ok=True)

    minimax = MinimaxAgent()
    alphabeta = AlphaBetaAgent()

    rows = []
    for position in POSITIONS:
        board = board_from_string(position.board)
        mm_result, mm_ms = time_search(minimax, board, position.to_move)
        ab_result, ab_ms = time_search(alphabeta, board, position.to_move)

        if (mm_result.move, mm_result.score) != (ab_result.move, ab_result.score):
            raise AssertionError(
                f"{position.label}: algorithms disagree - "
                f"minimax {mm_result.move}/{mm_result.score} vs "
                f"alpha-beta {ab_result.move}/{ab_result.score}"
            )

        rows.append(
            {
                "position": position.label,
                "board": position.board,
                "to_move": position.to_move,
                "move": mm_result.move,
                "score": mm_result.score,
                "minimax_nodes": mm_result.nodes,
                "alphabeta_nodes": ab_result.nodes,
                "nodes_saved": mm_result.nodes - ab_result.nodes,
                "nodes_saved_pct": round(100.0 * (1 - ab_result.nodes / mm_result.nodes), 2),
                "alphabeta_pruned": ab_result.pruned,
                "minimax_ms": round(mm_ms, 3),
                "alphabeta_ms": round(ab_ms, 3),
                "speedup": round(mm_ms / ab_ms, 2) if ab_ms else 0.0,
            }
        )

    header = (
        f"{'position':22} {'move':>4} {'score':>5} {'minimax nodes':>13} "
        f"{'a-b nodes':>10} {'saved':>7} {'minimax ms':>10} {'a-b ms':>8} {'speedup':>8}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['position']:22} {row['move']:>4} {row['score']:>5} "
            f"{row['minimax_nodes']:>13,} {row['alphabeta_nodes']:>10,} "
            f"{row['nodes_saved_pct']:>6.1f}% {row['minimax_ms']:>10.1f} "
            f"{row['alphabeta_ms']:>8.1f} {row['speedup']:>7.1f}x"
        )

    total_mm = sum(row["minimax_nodes"] for row in rows)
    total_ab = sum(row["alphabeta_nodes"] for row in rows)
    total_mm_ms = sum(row["minimax_ms"] for row in rows)
    total_ab_ms = sum(row["alphabeta_ms"] for row in rows)
    saved_pct = 100.0 * (1 - total_ab / total_mm)
    print("-" * len(header))
    print(
        f"{'TOTAL':22} {'':>4} {'':>5} {total_mm:>13,} {total_ab:>10,} "
        f"{saved_pct:>6.1f}% {total_mm_ms:>10.1f} {total_ab_ms:>8.1f} "
        f"{total_mm_ms / total_ab_ms:>7.1f}x"
    )
    print(
        f"\nNodes reduced by alpha-beta: {total_mm:,} -> {total_ab:,} "
        f"({saved_pct:.1f}% fewer states visited)"
    )
    print(
        f"Total search time: {total_mm_ms:.1f} ms -> {total_ab_ms:.1f} ms "
        f"({total_mm_ms / total_ab_ms:.1f}x faster)"
    )

    csv_path = RESULTS_DIR / "benchmark_results.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow(
            {
                "position": "TOTAL",
                "board": "",
                "to_move": "",
                "move": "",
                "score": "",
                "minimax_nodes": total_mm,
                "alphabeta_nodes": total_ab,
                "nodes_saved": total_mm - total_ab,
                "nodes_saved_pct": round(saved_pct, 2),
                "alphabeta_pruned": sum(row["alphabeta_pruned"] for row in rows),
                "minimax_ms": round(total_mm_ms, 3),
                "alphabeta_ms": round(total_ab_ms, 3),
                "speedup": round(total_mm_ms / total_ab_ms, 2),
            }
        )
    print(f"\nWrote {csv_path}")

    chart_path = RESULTS_DIR / "benchmark_chart.png"
    plot(rows, total_mm, total_ab, saved_pct, chart_path)
    print(f"Wrote {chart_path}")


def plot(rows, total_mm: int, total_ab: int, saved_pct: float, path: Path) -> None:
    labels = [row["position"] for row in rows]
    mm_nodes = [row["minimax_nodes"] for row in rows]
    ab_nodes = [row["alphabeta_nodes"] for row in rows]

    fig, (left, right) = plt.subplots(
        1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [2.1, 1]}
    )

    positions = list(range(len(rows)))
    width = 0.4
    left.bar([p - width / 2 for p in positions], mm_nodes, width,
             label="Minimax", color="#d9534f")
    left.bar([p + width / 2 for p in positions], ab_nodes, width,
             label="Alpha-Beta", color="#2e7d32")
    left.set_yscale("log")
    left.set_ylabel("Nodes visited (log scale)")
    left.set_title("Search effort per position")
    left.set_xticks(positions)
    left.set_xticklabels(labels, rotation=35, ha="right", fontsize=9)
    left.legend()
    left.grid(axis="y", which="both", alpha=0.25)

    totals = [total_mm, total_ab]
    bars = right.bar(["Minimax", "Alpha-Beta"], totals, color=["#d9534f", "#2e7d32"])
    right.set_ylabel("Total nodes visited")
    right.set_title("Total over all positions")
    right.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, totals):
        right.text(bar.get_x() + bar.get_width() / 2, value, f"{value:,}",
                   ha="center", va="bottom", fontsize=10)
    right.text(
        0.5, 0.55,
        f"alpha-beta visits\n{saved_pct:.1f}% fewer nodes",
        transform=right.transAxes, ha="center", fontsize=11,
        bbox={"boxstyle": "round", "facecolor": "#e8f5e9", "edgecolor": "#2e7d32"},
    )

    fig.suptitle("Tic-Tac-Toe AI: minimax vs alpha-beta pruning", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
