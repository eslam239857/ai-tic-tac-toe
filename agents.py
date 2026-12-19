"""Tic-Tac-Toe players: random, plain minimax, and minimax with alpha-beta pruning.

Every search returns a :class:`SearchResult`, which carries the chosen move,
the score minimax gave it, how many game states the search visited, and how
long it took.  The node counter is what makes the two algorithms comparable in
the evaluation section of the project.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import List, Optional, Protocol, Tuple

from game import (
    Board,
    DRAW,
    EMPTY,
    available_moves,
    apply_move,
    is_terminal,
    other,
    result,
)

# Score bounds.  A win found closer to the root is worth more, so the search
# prefers to win in three moves rather than five, and to delay a loss.
WIN_SCORE = 10


@dataclass
class SearchResult:
    """What one search produced."""

    move: Optional[int]
    score: int
    nodes: int
    time_ms: float
    pruned: int = 0

    @property
    def seconds(self) -> float:
        return self.time_ms / 1000.0


class _Counter:
    """Mutable node counter passed down the recursion."""

    __slots__ = ("nodes",)

    def __init__(self) -> None:
        self.nodes = 0

    def visit(self) -> None:
        self.nodes += 1


def terminal_score(outcome: str, ai_player: str, depth: int) -> int:
    """Score a finished game from ``ai_player``'s point of view."""
    if outcome == DRAW:
        return 0
    if outcome == ai_player:
        return WIN_SCORE - depth   # winning sooner is better
    return depth - WIN_SCORE       # losing later is better


def ordered_moves(board: Board) -> List[int]:
    """Empty cells, tried centre first, then corners, then edges.

    Ordering never changes plain minimax's answer or its node count, because
    the full tree is explored either way.  It matters a lot for alpha-beta:
    a good move found early raises alpha sooner and prunes more of the tree.
    """

    preference = (4, 0, 2, 6, 8, 1, 3, 5, 7)
    return [cell for cell in preference if board[cell] == EMPTY]


class Player(Protocol):
    name: str

    def choose_move(self, board: Board, player: str) -> SearchResult:
        ...


class RandomAgent:
    """Baseline: picks a legal move at random.  Used as the easy difficulty."""

    name = "Random"

    def __init__(self, seed: Optional[int] = None) -> None:
        self._rng = random.Random(seed)

    def choose_move(self, board: Board, player: str) -> SearchResult:
        started = time.perf_counter()
        moves = available_moves(board)
        if not moves:
            return SearchResult(None, 0, 0, (time.perf_counter() - started) * 1000)
        move = self._rng.choice(moves)
        elapsed = (time.perf_counter() - started) * 1000
        return SearchResult(move, 0, 1, elapsed)


class MinimaxAgent:
    """Plain minimax: explores the whole game tree, no pruning."""

    name = "Minimax"

    def choose_move(self, board: Board, player: str) -> SearchResult:
        counter = _Counter()
        started = time.perf_counter()
        score, move = self._search(board, player, player, 0, counter)
        elapsed = (time.perf_counter() - started) * 1000
        return SearchResult(move, score, counter.nodes, elapsed)

    def _search(
        self,
        board: Board,
        to_move: str,
        ai_player: str,
        depth: int,
        counter: _Counter,
    ) -> Tuple[int, Optional[int]]:
        counter.visit()

        if is_terminal(board):
            return terminal_score(result(board), ai_player, depth), None

        maximizing = to_move == ai_player
        best_score = -WIN_SCORE * 2 if maximizing else WIN_SCORE * 2
        best_move: Optional[int] = None

        for move in ordered_moves(board):
            score, _ = self._search(
                apply_move(board, move, to_move), other(to_move), ai_player, depth + 1, counter
            )
            if maximizing:
                if score > best_score:
                    best_score, best_move = score, move
            else:
                if score < best_score:
                    best_score, best_move = score, move

        return best_score, best_move


class AlphaBetaAgent:
    """Minimax with alpha-beta pruning: skips branches that cannot matter."""

    name = "Alpha-Beta"

    def choose_move(self, board: Board, player: str) -> SearchResult:
        counter = _Counter()
        started = time.perf_counter()
        score, move, pruned = self._search(
            board, player, player, 0, counter, -WIN_SCORE * 2, WIN_SCORE * 2
        )
        elapsed = (time.perf_counter() - started) * 1000
        return SearchResult(move, score, counter.nodes, elapsed, pruned)

    def _search(
        self,
        board: Board,
        to_move: str,
        ai_player: str,
        depth: int,
        counter: _Counter,
        alpha: int,
        beta: int,
    ) -> Tuple[int, Optional[int], int]:
        counter.visit()

        if is_terminal(board):
            return terminal_score(result(board), ai_player, depth), None, 0

        maximizing = to_move == ai_player
        best_score = -WIN_SCORE * 2 if maximizing else WIN_SCORE * 2
        best_move: Optional[int] = None
        pruned = 0
        moves = ordered_moves(board)

        for position, move in enumerate(moves):
            score, _, child_pruned = self._search(
                apply_move(board, move, to_move),
                other(to_move),
                ai_player,
                depth + 1,
                counter,
                alpha,
                beta,
            )
            pruned += child_pruned

            if maximizing:
                if score > best_score:
                    best_score, best_move = score, move
                alpha = max(alpha, best_score)
            else:
                if score < best_score:
                    best_score, best_move = score, move
                beta = min(beta, best_score)

            if beta <= alpha:
                # The opponent would never let play reach this branch, so the
                # remaining moves here cannot change the answer.
                pruned += len(moves) - position - 1
                break

        return best_score, best_move, pruned


AGENTS = {
    "Random": RandomAgent,
    "Minimax": MinimaxAgent,
    "Alpha-Beta": AlphaBetaAgent,
}


def build_agent(name: str) -> Player:
    """Create a player by difficulty name."""
    return AGENTS[name]()
