"""Tic-Tac-Toe game rules.

The board is a tuple of nine cells read left-to-right, top-to-bottom.
Each cell is "X", "O" or " " (empty).  The board is immutable, so a search
algorithm can pass it down the recursion without copying or undoing moves.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

X = "X"
O = "O"
EMPTY = " "
DRAW = "Draw"

Board = Tuple[str, ...]

# Every straight line of three cells that wins the game.
WIN_LINES: Tuple[Tuple[int, int, int], ...] = (
    (0, 1, 2), (3, 4, 5), (6, 7, 8),          # rows
    (0, 3, 6), (1, 4, 7), (2, 5, 8),          # columns
    (0, 4, 8), (2, 4, 6),                     # diagonals
)


def new_board() -> Board:
    """Return an empty board."""
    return (EMPTY,) * 9


def other(player: str) -> str:
    """Return the opponent of ``player``."""
    return O if player == X else X


def available_moves(board: Board) -> List[int]:
    """Return the indices of all empty cells, in ascending order."""
    return [i for i, cell in enumerate(board) if cell == EMPTY]


def is_full(board: Board) -> bool:
    """True when no cell is empty."""
    return EMPTY not in board


def winning_line(board: Board, player: str) -> Optional[Tuple[int, int, int]]:
    """Return the winning line of ``player``, or None."""
    for line in WIN_LINES:
        a, b, c = line
        if board[a] == board[b] == board[c] == player:
            return line
    return None


def is_winner(board: Board, player: str) -> bool:
    """True when ``player`` has three in a row."""
    return winning_line(board, player) is not None


def is_terminal(board: Board) -> bool:
    """True when the game is over: someone won, or the board is full."""
    return is_winner(board, X) or is_winner(board, O) or is_full(board)


def result(board: Board) -> Optional[str]:
    """Return X, O, DRAW when the game is over, otherwise None."""
    if is_winner(board, X):
        return X
    if is_winner(board, O):
        return O
    if is_full(board):
        return DRAW
    return None


def apply_move(board: Board, index: int, player: str) -> Board:
    """Return a new board with ``player`` placed on ``index``."""
    if not 0 <= index < 9:
        raise ValueError(f"cell index out of range: {index}")
    if board[index] != EMPTY:
        raise ValueError(f"cell {index} is already taken")
    cells = list(board)
    cells[index] = player
    return tuple(cells)


def to_grid(board: Board) -> List[List[str]]:
    """Return the board as three rows, handy for printing and tests."""
    return [list(board[0:3]), list(board[3:6]), list(board[6:9])]


def board_from_string(text: str) -> Board:
    """Build a board from exactly nine characters such as "XOXXOOX  ".

    "X" and "O" are marks; " ", "-", "." and "_" all mean an empty cell.
    """
    if len(text) != 9:
        raise ValueError(f"expected 9 cells, got {len(text)}: {text!r}")
    board = []
    for char in text:
        if char in (X, O):
            board.append(char)
        elif char in " .-_":
            board.append(EMPTY)
        else:
            raise ValueError(f"unexpected character {char!r} in {text!r}")
    return tuple(board)


def render(board: Board) -> str:
    """Return a plain-text drawing of the board (used by the CLI demo)."""
    rows = []
    for r in range(3):
        row = board[r * 3: r * 3 + 3]
        rows.append(" " + " | ".join(cell if cell != EMPTY else "." for cell in row) + " ")
    return ("\n" + "-" * 11 + "\n").join(rows)
