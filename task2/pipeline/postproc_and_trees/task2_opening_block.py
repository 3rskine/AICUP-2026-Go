"""Opening conformity and response-context features for Task 2.

This module intentionally has no data-loading side effects. Callers must supply
SGFs from an allowed split and fit the dictionaries on that split only.
Coordinates are SGF coordinates (a=0..s=18); passes have no board coordinate.
"""
from __future__ import annotations

import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import math
import re
import hashlib
from typing import Iterable, Mapping, Sequence

import numpy as np

RANKS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
GLOBAL_OPENING_PLIES = 32
CORNER_SEQUENCE_CAP = 12
_TOKEN = re.compile(r"(;[BW]\[[a-s]{0,2}\]|AB(?:\[[a-s]{2}\])+|HD\[\d+\])")
_MOVE = re.compile(r";([BW])\[([a-s]{0,2})\]")
_AB = re.compile(r"AB\[([a-s]{2})\]")
_HD = re.compile(r"HD\[(\d+)\]")


def _first_variation_mainline(sgf: str) -> str:
    """Keep the SGF sequence and the first child variation at each branch."""
    stack: list[dict[str, bool]] = []
    kept: list[str] = []
    for char in sgf:
        if char == "(":
            if not stack:
                enabled = True
            else:
                parent = stack[-1]
                enabled = parent["enabled"] and not parent["child_seen"]
                parent["child_seen"] = True
            stack.append({"enabled": enabled, "child_seen": False})
            if enabled:
                kept.append(char)
        elif char == ")":
            if stack and stack[-1]["enabled"]:
                kept.append(char)
            if stack:
                stack.pop()
        elif not stack or stack[-1]["enabled"]:
            kept.append(char)
    return "".join(kept)


@dataclass(frozen=True)
class ParsedGame:
    moves: tuple[tuple[str, tuple[int, int] | None], ...]
    handicap_stones: tuple[tuple[int, int], ...]
    hd_value: int | None


def parse_sgf(sgf: str) -> ParsedGame:
    """Parse main-line B/W moves, root AB stones and HD without changing parity."""
    mainline = _first_variation_mainline(sgf)
    root = mainline.split(";", 2)[1] if ";" in mainline else mainline
    hd_match = _HD.search(root)
    handicap = tuple((ord(x[0]) - 97, ord(x[1]) - 97) for x in _AB.findall(root))
    moves = []
    for color, coord in _MOVE.findall(mainline):
        point = (ord(coord[0]) - 97, ord(coord[1]) - 97) if len(coord) == 2 else None
        moves.append((color, point))
    return ParsedGame(tuple(moves), handicap, int(hd_match.group(1)) if hd_match else None)


def _transform(point: tuple[int, int], symmetry: int) -> tuple[int, int]:
    x, y = point
    if symmetry >= 4:
        x = 18 - x
    for _ in range(symmetry % 4):
        x, y = 18 - y, x
    return x, y


def canonical_moves(moves: Sequence[tuple[str, tuple[int, int] | None]]) -> tuple[tuple[str, str], ...]:
    """Choose one global D4 orientation from the first eight board moves."""
    key_moves = [m for m in moves if m[1] is not None][:8]
    if not key_moves:
        return tuple((color, "pass" if point is None else f"{point[0]},{point[1]}") for color, point in moves)
    def key(symmetry: int):
        return tuple((c, *_transform(p, symmetry)) for c, p in key_moves if p is not None)
    orientation = min(range(8), key=key)
    return tuple((color, "pass" if point is None else ",".join(map(str, _transform(point, orientation)))) for color, point in moves)


def _corner_sequences(moves: Sequence[tuple[str, tuple[int, int] | None]]) -> dict[int, tuple[str, ...]]:
    """Return four corner-local, D4-normalized sequences of moves in each quadrant."""
    buckets: dict[int, list[tuple[str, tuple[int, int]]]] = {i: [] for i in range(4)}
    for color, point in moves:
        if point is None:
            continue
        x, y = point
        if x == 9 or y == 9:
            continue
        quadrant = (1 if x > 9 else 0) + (2 if y > 9 else 0)
        if len(buckets[quadrant]) >= CORNER_SEQUENCE_CAP:
            continue
        # Reflect coordinates to a common top-left corner; retain local distances.
        local = (x if x < 9 else 18 - x, y if y < 9 else 18 - y)
        buckets[quadrant].append((color, local))
    result = {}
    for quadrant, seq in buckets.items():
        encodings = []
        for symmetry in range(8):
            def local_transform(point: tuple[int, int]) -> tuple[int, int]:
                x, y = point
                if symmetry >= 4:
                    x = 8 - x
                for _ in range(symmetry % 4):
                    x, y = 8 - y, x
                return x, y
            encodings.append(tuple(f"{c}:{local_transform(p)[0]},{local_transform(p)[1]}" for c, p in seq))
        result[quadrant] = min(encodings) if encodings else ()
    return result


@dataclass
class TrieNode:
    count: int = 0
    rank_counts: Counter = field(default_factory=Counter)
    children: dict[str, "TrieNode"] = field(default_factory=dict)


class OpeningDictionaries:
    """Rank-conditioned global and corner move-prefix tries."""
    def __init__(self):
        self.global_root = TrieNode()
        self.corner_roots = {i: TrieNode() for i in range(4)}
        self.n_games = 0
        self._static_cache: dict[tuple[str, str], dict] = {}

    @staticmethod
    def _add(root: TrieNode, sequence: Iterable[str], rank: str) -> None:
        node = root
        node.count += 1
        node.rank_counts[rank] += 1
        for token in sequence:
            node = node.children.setdefault(token, TrieNode())
            node.count += 1
            node.rank_counts[rank] += 1

    def fit(self, rows: Iterable[tuple[str, str, str]]) -> "OpeningDictionaries":
        """Fit from (sgf, target_color, rank) rows; caller enforces fold boundary."""
        for sgf, target_color, rank in rows:
            if rank not in RANKS or target_color not in {"B", "W"}:
                continue
            parsed = parse_sgf(sgf)
            seq = canonical_moves(parsed.moves[:GLOBAL_OPENING_PLIES])
            self._add(self.global_root, (f"{c}:{p}" for c, p in seq), rank)
            for corner, corner_seq in _corner_sequences(parsed.moves[:80]).items():
                self._add(self.corner_roots[corner], corner_seq, rank)
            self.n_games += 1
        return self

    @staticmethod
    def _node(root: TrieNode, sequence: Sequence[str]) -> TrieNode | None:
        node = root
        for token in sequence:
            node = node.children.get(token)
            if node is None:
                return None
        return node

    def _static(self, sgf: str, target_color: str, cache_key: str | None = None) -> dict:
        if cache_key is None:
            cache_key = hashlib.sha256(sgf.encode("utf-8")).hexdigest()
        key = (cache_key, target_color)
        if key in self._static_cache:
            return self._static_cache[key]
        parsed = parse_sgf(sgf)
        canonical = canonical_moves(parsed.moves[:GLOBAL_OPENING_PLIES])
        tokens = [f"{c}:{p}" for c, p in canonical]
        prefix_nodes = [self.global_root]
        node = self.global_root
        for token in tokens:
            node = node.children.get(token) if node is not None else None
            prefix_nodes.append(node)
        # Condition on the full preceding game history, but score only target moves.
        target_plies = [i for i, (color, _) in enumerate(canonical) if color == target_color][: GLOBAL_OPENING_PLIES // 2]
        ll = []
        for rank in RANKS:
            score = 0.0
            for i in target_plies:
                prior, child = prefix_nodes[i], prefix_nodes[i + 1]
                if prior is None:
                    score += math.log(1e-9)
                    continue
                child_rank_count = child.rank_counts[rank] if child is not None else 0
                prior_rank_count = prior.rank_counts[rank]
                score += math.log(child_rank_count + 0.5) - math.log(prior_rank_count + 0.5 * max(1, len(prior.children)))
            ll.append(score / max(1, len(target_plies)))
        probs = np.exp(np.asarray(ll) - np.max(ll))
        probs /= probs.sum()
        corners = _corner_sequences(parsed.moves[:80])
        corner_paths, corner_complete = [], []
        for corner in range(4):
            seq, node = corners[corner], self.corner_roots[corner]
            path_nodes = [node]
            for token in seq:
                node = node.children.get(token) if node is not None else None
                path_nodes.append(node)
            corner_paths.append(path_nodes)
            corner_complete.append(bool(seq) and path_nodes[-1] is not None)
        static = {"tokens": tokens, "prefix_nodes": prefix_nodes, "ll": ll,
                  "argmax": int(np.argmax(ll)), "entropy": float(-np.sum(probs * np.log(probs + 1e-12))),
                  "corner_paths": corner_paths, "corner_complete": corner_complete}
        self._static_cache[key] = static
        return static

    def conformity(self, sgf: str, target_color: str, min_count: int = 3, cache_key: str | None = None,
                   alpha: float = 0.5, feature_set: str = "raw", apply_min_support: bool = False) -> dict[str, float]:
        static = self._static(sgf, target_color, cache_key)
        tokens, prefix_nodes = static["tokens"], static["prefix_nodes"]
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        if feature_set not in {"raw", "summary"}:
            raise ValueError(f"unknown feature_set: {feature_set}")
        target_plies = [i for i, (color, _) in enumerate(parse_sgf(sgf).moves[:GLOBAL_OPENING_PLIES])
                        if color == target_color][: GLOBAL_OPENING_PLIES // 2]
        ll = []
        for rank in RANKS:
            score = 0.0
            for i in target_plies:
                prior, child = prefix_nodes[i], prefix_nodes[i + 1]
                if prior is None:
                    score += math.log(1e-9)
                    continue
                prior_count = prior.rank_counts[rank]
                if apply_min_support and prior.count < min_count:
                    prior_count = 0
                child_count = child.rank_counts[rank] if child is not None else 0
                if child is None or (apply_min_support and child.count < min_count):
                    child_count = 0
                support = max(1, len(prior.children))
                score += math.log(child_count + alpha) - math.log(prior_count + alpha * support)
            ll.append(score / max(1, len(target_plies)))
        probs = np.exp(np.asarray(ll, dtype=np.float64) - np.max(ll))
        probs /= probs.sum()
        deviation = 0
        for i in range(1, len(tokens) + 1):
            node = prefix_nodes[i]
            if node is None or node.count < min_count:
                deviation = i
                break
        corner_devs = []
        for path_nodes in static["corner_paths"]:
            d = len(path_nodes) - 1
            for i, node in enumerate(path_nodes[1:], 1):
                if node is None or node.count < min_count:
                    d = i
                    break
            corner_devs.append(d)
        common = {
            "opening_deviation_ply": float(deviation or len(tokens) + 1),
            "rank_loglik_entropy": float(-np.sum(probs * np.log(probs + 1e-12))),
            "corner_completion_rate": float(sum(static["corner_complete"]) / 4),
            **{f"corner_deviation_{i}": float(v) for i, v in enumerate(corner_devs)},
        }
        if feature_set == "raw":
            return {**common, **{f"rank_loglik_{rank}": float(value) for rank, value in zip(RANKS, ll)},
                    "rank_loglik_argmax": float(np.argmax(ll))}
        return {**common, "rank_expected": float(np.dot(probs, np.arange(len(RANKS))))}


def response_context(sgf: str, target_color: str, distance_bins: Sequence[int] = (1, 2, 3, 5, 9, 19, 37)) -> dict[str, float]:
    """Local-answer/tenuki rates, distance distribution and phase-specific rates."""
    moves = parse_sgf(sgf).moves
    target_indices = [i for i, (c, _) in enumerate(moves) if c == target_color]
    distances = []
    for i in target_indices:
        prior = next((moves[j][1] for j in range(i - 1, -1, -1) if moves[j][0] != target_color and moves[j][1] is not None), None)
        here = moves[i][1]
        distances.append(None if prior is None or here is None else abs(prior[0] - here[0]) + abs(prior[1] - here[1]))
    valid = [d for d in distances if d is not None]
    result = {"response_valid_fraction": len(valid) / max(1, len(distances))}
    for threshold in (1, 2, 3, 5, 9):
        result[f"response_local_share_d{threshold}"] = sum(d <= threshold for d in valid) / max(1, len(valid))
    result["response_tenuki_share"] = sum(d > 9 for d in valid) / max(1, len(valid))
    hist, _ = np.histogram(valid, bins=[0, *distance_bins, 362])
    for i, value in enumerate(hist):
        result[f"response_distance_bin_{i}"] = float(value / max(1, len(valid)))
    for phase, lower, upper in (("opening", 0, 60), ("middle", 60, 180), ("end", 180, 10000)):
        phase_d = [d for i, d in zip(target_indices, distances) if lower <= i < upper and d is not None]
        result[f"response_{phase}_local_d3"] = sum(d <= 3 for d in phase_d) / max(1, len(phase_d))
        result[f"response_{phase}_tenuki"] = sum(d > 9 for d in phase_d) / max(1, len(phase_d))
    parsed = parse_sgf(sgf)
    result["has_HD"] = float(parsed.hd_value is not None)
    result["HD_value"] = float(parsed.hd_value or 0)
    result["handicap_AB_count"] = float(len(parsed.handicap_stones))
    result["target_is_white"] = float(target_color == "W")
    result["first_move_is_white"] = float(bool(moves) and moves[0][0] == "W")
    result["first_mover_target"] = float(bool(moves) and moves[0][0] == target_color)
    result["target_move_parity"] = float(next((i % 2 for i, (c, _) in enumerate(moves) if c == target_color), 0))
    return result


def expected_reward_decode(probabilities: Sequence[float]) -> int:
    """Index maximizing exact reward 1 and adjacent reward exp(-1)."""
    p = np.asarray(probabilities, dtype=np.float64)
    reward = np.zeros((10, 10), dtype=np.float64)
    for i in range(10):
        for j in range(10):
            reward[i, j] = 1.0 if i == j else math.exp(-1) if abs(i - j) == 1 else 0.0
    return int(np.argmax(p @ reward))


def pool_game_probabilities(game_probabilities: np.ndarray, mode: str = "mean") -> np.ndarray:
    """Question pooling by mean probabilities or normalized summed log probabilities."""
    p = np.asarray(game_probabilities, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 10:
        raise ValueError("expected [n_games,10] probabilities")
    if mode == "mean":
        pooled = p.mean(axis=0)
    elif mode == "sum_log":
        logp = np.log(np.clip(p, 1e-12, 1.0)).sum(axis=0)
        pooled = np.exp(logp - np.max(logp))
    else:
        raise ValueError(f"unknown pooling mode: {mode}")
    return pooled / pooled.sum()
