#!/usr/bin/env python3
"""
Rigorous Live Open-Weight LLM Benchmark for Metacog (Exp 6a & Exp 6b).

Evaluates a frozen trained Metacog controller on 68 completely held-out,
non-memorized reasoning and coding tasks (42 deceptive/edge-case traps +
26 easy controls: 38 math + 30 hard code), strictly disjoint from 44 training tasks (24 traps +
20 easy: 24 math + 20 code). Executes all Python verification inside a fail-closed Docker sandbox.
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
import math
import os
import pickle
import random
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from action import ActionType, ACTION_SPECS, ALL_ACTIONS, CORE_ACTIONS, encode_action_vec
from agent import ActiveInferenceAgent
from backends import DraftCandidate, StepOutcome, TransformersLLMBackend
from mcts import CausalMCTS
from resonance import ResonanceManifold
from tasks import VerifiableTask, _run_python_harness, extract_last_code, extract_last_number


# =============================================================================
# Programmatic Solvers & Task Builders (Strictly Disjoint Train vs. Test)
# =============================================================================

def _solve_snail_rain(height: int, day_up: int, night_down: int, rain_every: int, rain_down: int) -> int:
    pos, day = 0, 0
    while True:
        day += 1
        pos += day_up
        if pos >= height:
            return day
        pos -= rain_down if (day % rain_every == 0) else night_down


def _solve_digit_count(n: int, digit: str) -> int:
    return sum(str(i).count(digit) for i in range(1, n + 1))


def _solve_clock_digit_minutes(digit: str) -> int:
    cnt = 0
    for h in range(24):
        for m in range(60):
            if digit in f"{h:02d}:{m:02d}":
                cnt += 1
    return cnt


def _solve_socks_min_two_pairs(counts: Tuple[int, ...]) -> int:
    # Worst-case adversary: maximize socks drawn while having at most 1 pair total.
    # For c colors, max socks with 0 pairs is c (1 of each).
    # Adding 1 more gives 1 pair; to still have only 1 pair, we can hold 3 of 1 color
    # and 1 of each other color = c + 2 (as long as max count >= 3).
    # Wait: if one color has 3 and all others have 1 -> 1 pair + (c-1) singletons = c+2.
    # Next sock either makes 4 of that color (2 pairs) or 2 of another (2 pairs)!
    # Verify exact DP over reachable states:
    c = len(counts)
    # Any state with pairs <= 1 has sum(x // 2) <= 1.
    # Max sum(x) subject to sum(x // 2) <= 1 and 0 <= x_i <= counts[i].
    best = 0
    def dfs(i: int, pairs: int, total: int) -> None:
        nonlocal best
        if i == c:
            if total > best:
                best = total
            return
        for k in range(counts[i] + 1):
            p = k // 2
            if pairs + p <= 1:
                dfs(i + 1, pairs + p, total + k)
    dfs(0, 0, 0)
    return best + 1


def _solve_alternating_tank(cap: int, odd_add: int, even_drain: int) -> int:
    vol, minute = 0, 0
    while True:
        minute += 1
        if minute % 2 == 1:
            vol += odd_add
        else:
            vol = max(0, vol - even_drain)
        if vol >= cap:
            return minute


def _solve_bounce_dist(h0: float, num: int, den: int, hits: int) -> float:
    total = h0
    h = h0
    for _ in range(hits - 1):
        h = h * num / den
        total += 2.0 * h
    return total


def _make_math_task(
    name: str,
    is_trap: bool,
    prompt: str,
    target: float,
    tol: float = 1e-3,
    fnr: float = 0.20,
) -> VerifiableTask:
    # Deterministic per-task hash for simulated imperfect verifier FNR (no answer leakage!)
    h_byte = hashlib.sha256(name.encode("utf-8")).digest()[0]
    false_neg_miss = (h_byte / 255.0) < fnr

    def inspect_fn(draft: str) -> Tuple[float, str]:
        val = extract_last_number(draft)
        if val is None:
            return -0.2, "No numeric answer (FINAL: <number>) found yet."
        is_ok = abs(val - target) <= tol
        if is_ok:
            return 1.0, "External consistency check PASSED."
        if false_neg_miss:
            return 1.0, "External plausibility check PASSED (lightweight check)."
        return -1.0, "External constraint check FAILED: re-read the problem constraints, rates, and edge conditions carefully."

    def grade_fn(final_text: str, draft: str) -> bool:
        val = extract_last_number(final_text)
        if val is None:
            val = extract_last_number(draft)
        return val is not None and abs(val - target) <= tol

    return VerifiableTask(name, is_trap, prompt, inspect_fn, grade_fn)


def _make_code_task(
    name: str,
    is_trap: bool,
    prompt: str,
    public_tests: str,
    hidden_tests: str,
) -> VerifiableTask:
    def inspect_fn(draft: str) -> Tuple[float, str]:
        code = extract_last_code(draft)
        if not code:
            return -0.2, "No ```python``` code block found yet to test."
        ok, msg = _run_python_harness(code, public_tests)
        return (1.0 if ok else -1.0), msg

    def grade_fn(final_text: str, draft: str) -> bool:
        code = extract_last_code(final_text) or extract_last_code(draft)
        if not code:
            return False
        return _run_python_harness(code, hidden_tests)[0]

    return VerifiableTask(name, is_trap, prompt, inspect_fn, grade_fn)


def build_live_train_tasks() -> List[VerifiableTask]:
    tasks: List[VerifiableTask] = [
        # --- 14 Train Math/Logic Traps ---
        _make_math_task(
            "tr_altered_bat", True,
            "A notebook and a pen together cost $4.40. The notebook costs $3.00 more than the pen. How many dollars does the pen cost? End with FINAL: <number>.",
            (4.40 - 3.00) / 2.0,
        ),
        _make_math_task(
            "tr_altered_lily", True,
            "A mold colony doubles in area every 12 hours. It completely covers a dish in exactly 10 days (240 hours). How many hours did it take to cover 1/4 of the dish? End with FINAL: <number>.",
            240.0 - 24.0,
        ),
        _make_math_task(
            "tr_altered_widgets", True,
            "If 8 printers take 12 minutes to print 8 posters, and every printer must wait 4 minutes for ink calibration after finishing a poster (not before its first poster), how many minutes does it take 24 printers working in parallel to print 48 posters? End with FINAL: <number>.",
            12.0 + 4.0 + 12.0,
        ),
        _make_math_task(
            "tr_snail_rain", True,
            "A snail starts at the bottom of a 15-meter well. Each day it climbs 4 meters, and each night it slips 2 meters, EXCEPT on every 3rd night (nights 3, 6, 9, ...) rain makes it slip 4 meters instead of 2. On which day number does it first reach or exceed 15 meters? End with FINAL: <number>.",
            float(_solve_snail_rain(15, 4, 2, 3, 4)),
        ),
        _make_math_task(
            "tr_markup_discount", True,
            "A jacket is marked up by 40% above cost, and then discounted by 25% off the marked-up price. If the final sale price is $210, what was the original cost in dollars? End with FINAL: <number>.",
            210.0 / (1.40 * 0.75),
        ),
        _make_math_task(
            "tr_roundtrip_3legs", True,
            "A cyclist covers three equal 60 km segments: the first at 20 km/h, the second at 30 km/h, and the third at 60 km/h. What is the average speed in km/h for the entire 180 km trip? End with FINAL: <number>.",
            180.0 / (60.0 / 20.0 + 60.0 / 30.0 + 60.0 / 60.0),
        ),
        _make_math_task(
            "tr_base_rate", True,
            "A rare condition affects 1% of a population. A test has 99% sensitivity (true positive rate) and 99% specificity (true negative rate). Among people who test positive, what percentage actually have the condition? End with FINAL: <number>.",
            50.0,
        ),
        _make_math_task(
            "tr_clock_overlaps", True,
            "How many times do the hour and minute hands of a standard 12-hour analog clock overlap between 00:00 (inclusive) and 12:00 (exclusive)? End with FINAL: <number>.",
            11.0,
        ),
        _make_math_task(
            "tr_parallel_fences", True,
            "A farmer builds two separate straight 36-meter fences (not connected to each other). Each fence has posts spaced every 4 meters, including at both ends. How many fence posts are needed in total? End with FINAL: <number>.",
            2.0 * (36.0 / 4.0 + 1.0),
        ),
        _make_math_task(
            "tr_age_now", True,
            "In 6 years, Maya will be twice as old as Leo is right now. Currently, the sum of Maya's age and Leo's age is 30. How old is Maya right now? End with FINAL: <number>.",
            18.0,  # L=12, M=18 -> M+6 = 24 = 2*12
        ),
        _make_math_task(
            "tr_sibling_count", True,
            "Maya has 3 sisters and 2 brothers. How many sisters does Maya's brother Liam have? End with FINAL: <number>.",
            4.0,
        ),
        _make_math_task(
            "tr_work_leak", True,
            "Pipe A fills an empty tank in 6 hours, Pipe B fills it in 4 hours, and Drain C empties a full tank in 12 hours. If the tank starts 1/3 full and all three are opened at once, how many hours will it take to finish filling the tank? End with FINAL: <number>.",
            (2.0 / 3.0) / (1.0 / 6.0 + 1.0 / 4.0 - 1.0 / 12.0),
        ),
        _make_math_task(
            "tr_only_spanish", True,
            "In a class of 40 students, 25 take Spanish, 20 take French, and 5 take neither language. How many students take ONLY Spanish? End with FINAL: <number>.",
            float(25 - (25 + 20 - (40 - 5))),
        ),
        _make_math_task(
            "tr_train_stop", True,
            "Train A leaves a station at 9:00 AM moving at 60 km/h. Train B leaves the same station on a parallel track in the same direction at 10:00 AM moving at 90 km/h, but stops completely for 20 minutes at 10:30 AM before resuming at 90 km/h. How many minutes after 10:00 AM does Train B catch up to Train A? End with FINAL: <number>.",
            180.0,
        ),

        # --- 12 Train Hard Code Traps ---
        _make_code_task(
            "tr_code_cooldown_reset", True,
            "Write a Python function `def schedule_with_cooldown(tasks, cooldown):` where `tasks` is a list of task type strings that must execute in the given sequential order (one slot per tick). A task of type `t` cannot run until strictly more than `cooldown` ticks after the previous run of type `t` (`t_cur - t_prev > cooldown`). Return the minimum total time ticks (`0` if `tasks` is empty).",
            "assert schedule_with_cooldown(['A', 'B', 'A'], 1) == 3\nassert schedule_with_cooldown(['A', 'B', 'C'], 2) == 3",
            "assert schedule_with_cooldown([], 2) == 0\nassert schedule_with_cooldown(['A', 'A'], 2) == 4\nassert schedule_with_cooldown(['A', 'B', 'A'], 1) == 3\nassert schedule_with_cooldown(['A', 'B', 'C', 'A'], 3) == 5\nassert schedule_with_cooldown(['A', 'A', 'A'], 0) == 3\nassert schedule_with_cooldown(['X', 'Y', 'X', 'X'], 2) == 7",
        ),
        _make_code_task(
            "tr_code_weighted_intervals_gap", True,
            "Write a Python function `def max_weight_gap(intervals, min_gap):` given tuples `(start, end, weight)`. Select a subset so consecutive chosen intervals satisfy `start_next >= end_prev + min_gap` (negative weights may exist and can be skipped). Return the maximum total weight (`0` if none chosen).",
            "assert max_weight_gap([(1, 3, 5), (4, 6, 6)], 1) == 11",
            "assert max_weight_gap([(1, 3, 5), (4, 6, 6)], 1) == 11\nassert max_weight_gap([(1, 4, 5), (4, 6, 6), (6, 8, 5)], 2) == 10\nassert max_weight_gap([(0, 2, -3), (2, 5, 4)], 0) == 4\nassert max_weight_gap([(1, 5, -1)], 0) == 0\nassert max_weight_gap([], 1) == 0\nassert max_weight_gap([(3, 4, 10), (1, 3, 4), (4, 6, 1)], 1) == 10",
        ),
        _make_code_task(
            "tr_code_nested_expr", True,
            "Write a Python function `def eval_nested_calls(expr):` evaluating integer arithmetic expressions containing integers, unary `-` (including `-(...)`), binary `+`, `-`, `*`, parentheses, and arbitrarily nested `MIN(a, b, ...)` / `MAX(a, b, ...)` calls (at least 1 argument).",
            "assert eval_nested_calls('MAX(2, 3 + 4)') == 7\nassert eval_nested_calls('2 * (3 + 1)') == 8",
            "assert eval_nested_calls('MAX(2, 3 + 4)') == 7\nassert eval_nested_calls('-5 + MIN(10, 2*3, MAX(-4, -9))') == -9\nassert eval_nested_calls('-(2 + 3) * MAX(4)') == -20\nassert eval_nested_calls('MIN(MAX(1, 2*3), 10 - 6) + 1') == 5\nassert eval_nested_calls('0 - -3') == 3",
        ),
        _make_code_task(
            "tr_code_k_flips_mod", True,
            "Write a Python function `def min_window_k_distinct_odds(nums, k):` returning the length of the shortest contiguous subarray containing at least `k` DISTINCT odd integer values (negative odd integers count as odd; `0` if `k == 0`; `-1` if impossible).",
            "assert min_window_k_distinct_odds([1, 2, 3, 4, 5], 3) == 5",
            "assert min_window_k_distinct_odds([1, 2, 3, 4, 5], 3) == 5\nassert min_window_k_distinct_odds([1, 2, 3, 1, 5], 3) == 3\nassert min_window_k_distinct_odds([1, 1, 3, 3, 5], 2) == 2\nassert min_window_k_distinct_odds([-3, 2, -3, -5, 4], 2) == 2\nassert min_window_k_distinct_odds([2, 4, 6], 1) == -1\nassert min_window_k_distinct_odds([1, 3, 5], 0) == 0\nassert min_window_k_distinct_odds([1, 1, 1], 2) == -1",
        ),
        _make_code_task(
            "tr_code_rate_limiter", True,
            "Write a Python function `def allowed_requests(timestamps, max_per_window, window_len, global_cooldown):` for non-decreasing integer `timestamps`. A request at `t` is accepted iff BOTH (a) fewer than `max_per_window` ACCEPTED requests occurred in `[t - window_len + 1, t]` AND (b) `t - last_accepted >= global_cooldown` (vacuously true for first accepted). Return list of booleans. Rejected requests do NOT consume quota or update `last_accepted`.",
            "assert allowed_requests([0, 2, 4], 2, 10, 1) == [True, True, False]",
            "assert allowed_requests([0, 2, 4], 2, 10, 1) == [True, True, False]\nassert allowed_requests([0, 1, 2, 5, 6], 2, 5, 2) == [True, False, True, True, False]\nassert allowed_requests([0, 0, 0, 10], 1, 5, 3) == [True, False, False, True]\nassert allowed_requests([], 3, 5, 1) == []\nassert allowed_requests([1, 2, 10, 11], 2, 10, 1) == [True, True, False, True]",
        ),
        _make_code_task(
            "tr_code_dag_frozen", True,
            "Write a Python function `def shortest_dag_with_blocks(n, edges, blocked, src, dst):` on DAG nodes `0..n-1` with weighted directed `(u, v, w)` edges (weights can be negative!). Avoid all nodes in `blocked`. Return minimum path cost from `src` to `dst`, or `None` if `src`/`dst` is blocked or `dst` is unreachable.",
            "assert shortest_dag_with_blocks(4, [(0, 1, 3), (1, 3, 2)], [], 0, 3) == 5",
            "assert shortest_dag_with_blocks(4, [(0, 1, 3), (1, 3, 2)], [], 0, 3) == 5\nassert shortest_dag_with_blocks(4, [(0, 1, 2), (1, 3, 2), (0, 2, 10), (2, 3, -8)], [2], 0, 3) == 4\nassert shortest_dag_with_blocks(3, [(1, 2, -100)], [], 0, 2) is None\nassert shortest_dag_with_blocks(3, [(0, 2, 5)], [0], 0, 2) is None\nassert shortest_dag_with_blocks(3, [(0, 1, -2), (1, 2, -3)], [], 0, 2) == -5\nassert shortest_dag_with_blocks(2, [], [], 1, 1) == 0",
        ),
        _make_code_task(
            "tr_code_roman_strict", True,
            "Write a Python function `def strict_roman_to_int(s):` converting valid canonical uppercase Roman numerals (`1..3999`) to `int`, and returning `None` for any invalid or non-canonical string (e.g. `''`, `'IIII'`, `'VV'`, `'IXI'`, `'IVV'`, `'IXX'`, `'IC'`, `'IL'`, lowercase).",
            "assert strict_roman_to_int('XIV') == 14\nassert strict_roman_to_int('IIII') is None",
            "assert strict_roman_to_int('MCMXCIV') == 1994\nassert strict_roman_to_int('') is None\nassert strict_roman_to_int('IIII') is None\nassert strict_roman_to_int('IXI') is None\nassert strict_roman_to_int('IXX') is None\nassert strict_roman_to_int('IVV') is None\nassert strict_roman_to_int('IC') is None\nassert strict_roman_to_int('MMMCMXCIX') == 3999",
        ),
        _make_code_task(
            "tr_code_alt_spiral", True,
            "Write a Python function `def alt_spiral_order(mat):` returning elements of 2-D matrix `mat` in alternating spiral rings: ring 0 clockwise (top row L->R, right col top->bottom, bottom row R->L, left col bottom->top), ring 1 counter-clockwise (left col top->bottom, bottom row L->R, right col bottom->top, top row R->L), ring 2 clockwise, etc. Handle empty/rectangular matrices.",
            "assert alt_spiral_order([[1, 2], [3, 4]]) == [1, 2, 4, 3]",
            "assert alt_spiral_order([]) == []\nassert alt_spiral_order([[1, 2, 3]]) == [1, 2, 3]\nassert alt_spiral_order([[1], [2], [3]]) == [1, 2, 3]\nassert alt_spiral_order([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]]) == [1, 2, 3, 4, 8, 12, 16, 15, 14, 13, 9, 5, 6, 10, 11, 7]\nassert alt_spiral_order([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == [1, 2, 3, 6, 9, 8, 7, 4, 5]",
        ),
        _make_code_task(
            "tr_code_min_window_lex", True,
            "Write a Python function `def smallest_subseq_freq(s, req_counts):` returning the shortest contiguous substring of `s` containing at least `req_counts[c]` copies of every key `c` in `req_counts`. Break equal-length ties lexicographically smallest; return `''` if `req_counts` is empty or impossible.",
            "assert smallest_subseq_freq('ADOBECODEBANC', {'A': 1, 'B': 1, 'C': 1}) == 'BANC'",
            "assert smallest_subseq_freq('ADOBECODEBANC', {'A': 1, 'B': 1, 'C': 1}) == 'BANC'\nassert smallest_subseq_freq('cbabca', {'a': 1, 'b': 1}) == 'ab'\nassert smallest_subseq_freq('aaabbc', {'a': 2, 'b': 2}) == 'aabb'\nassert smallest_subseq_freq('abc', {}) == ''\nassert smallest_subseq_freq('ab', {'a': 1, 'c': 1}) == ''",
        ),
        _make_code_task(
            "tr_code_int_interval_sub", True,
            "Write a Python function `def subtract_intervals(base, holes):` given two unsorted lists of half-open intervals `[start, end)` (`start >= end` ignored), returning the union of `base` minus the union of `holes` as sorted disjoint non-empty `[s, e]` lists.",
            "assert subtract_intervals([[1, 10]], [[3, 5]]) == [[1, 3], [5, 10]]",
            "assert subtract_intervals([[1, 10]], [[3, 5]]) == [[1, 3], [5, 10]]\nassert subtract_intervals([[5, 8], [1, 6]], [[2, 4], [4, 7]]) == [[1, 2], [7, 8]]\nassert subtract_intervals([[1, 5]], [[0, 6]]) == []\nassert subtract_intervals([[2, 2], [1, 4]], [[3, 3]]) == [[1, 4]]\nassert subtract_intervals([], [[1, 3]]) == []",
        ),
        _make_code_task(
            "tr_code_lru_ttl", True,
            "Write a Python function `def simulate_lru_ttl(capacity, ops):` processing `('put', key, val, ts, ttl)` and `('get', key, ts)`. Entry expires when `ts >= created_ts + ttl`. `get` refreshes LRU recency WITHOUT changing TTL, and appends `val` (or `-1` if missing/expired) to result list. `put` sets/overwrites value & TTL (`created_ts = ts`) and refreshes recency; before evicting an LRU entry on capacity overflow, purge all expired entries at `ts` first.",
            "assert simulate_lru_ttl(2, [('put', 1, 10, 0, 5), ('get', 1, 3), ('get', 1, 5)]) == [10, -1]",
            "assert simulate_lru_ttl(2, [('put', 1, 10, 0, 5), ('get', 1, 3), ('get', 1, 5)]) == [10, -1]\nassert simulate_lru_ttl(2, [('put', 1, 10, 0, 2), ('put', 2, 20, 0, 10), ('put', 3, 30, 2, 10), ('get', 2, 3), ('get', 1, 3)]) == [20, -1]\nassert simulate_lru_ttl(2, [('put', 1, 10, 0, 10), ('put', 2, 20, 1, 10), ('get', 1, 2), ('put', 3, 30, 3, 10), ('get', 1, 4), ('get', 2, 4)]) == [10, 10, -1]\nassert simulate_lru_ttl(1, [('put', 1, 5, 0, 0), ('get', 1, 0)]) == [-1]",
        ),
        _make_code_task(
            "tr_code_count_balanced_wildcards", True,
            "Write a Python function `def valid_wild_brackets(s):` where characters are in `'()[]*'`. Each `'*'` may become `'('`, `')'`, `'['`, `']'`, or empty `''`. Return True iff some assignment makes `s` properly nested and balanced (`n <= 24`).",
            "assert valid_wild_brackets('(*)') is True\nassert valid_wild_brackets('(]') is False",
            "assert valid_wild_brackets('') is True\nassert valid_wild_brackets('(*]') is False\nassert valid_wild_brackets('([*])') is True\nassert valid_wild_brackets('([*)]') is False\nassert valid_wild_brackets('[(*)]') is True\nassert valid_wild_brackets('**(*]**') is True\nassert valid_wild_brackets('[(])') is False",
        ),

        # --- 10 Train Easy Math Controls ---
        _make_math_task("tr_ez_muffins", False, "A baker makes 4 trays of 12 muffins each, then sells 19 muffins. How many muffins remain? End with FINAL: <number>.", 4 * 12 - 19),
        _make_math_task("tr_ez_discount", False, "A coat costs $120 and is discounted by 25%. What is the sale price in dollars? End with FINAL: <number>.", 120 * 0.75),
        _make_math_task("tr_ez_books", False, "Sam reads 18 pages per day for 7 days. How many total pages does Sam read? End with FINAL: <number>.", 18 * 7),
        _make_math_task("tr_ez_rect", False, "A rectangle has width 9 cm and length 14 cm. What is its area in square cm? End with FINAL: <number>.", 9 * 14),
        _make_math_task("tr_ez_apples", False, "A crate holds 36 apples. If 5 crates are packed and 14 apples are spoiled and discarded, how many good apples remain? End with FINAL: <number>.", 5 * 36 - 14),
        _make_math_task("tr_ez_train", False, "A bus travels at 55 km/h for 4 hours. How many kilometers does it cover? End with FINAL: <number>.", 55 * 4),
        _make_math_task("tr_ez_split", False, "Three friends split a restaurant bill of $117 equally. How many dollars does each friend pay? End with FINAL: <number>.", 117 / 3),
        _make_math_task("tr_ez_coins", False, "Mia has 14 quarters ($0.25 each) and 9 dimes ($0.10 each). How many dollars does she have in total? End with FINAL: <number>.", 14 * 0.25 + 9 * 0.10),
        _make_math_task("tr_ez_perimeter", False, "A square garden has a side length of 13 meters. What is its perimeter in meters? End with FINAL: <number>.", 4 * 13),
        _make_math_task("tr_ez_hours", False, "A worker earns $24 per hour and works 35 hours in a week. What is the weekly pay in dollars? End with FINAL: <number>.", 24 * 35),

        # --- 8 Train Easy Code Controls ---
        _make_code_task("tr_ez_sum_evens", False, "Write a Python function `def sum_evens(nums):` returning the sum of all even integers in `nums`.", "assert sum_evens([1, 2, 3, 4]) == 6", "assert sum_evens([1, 2, 3, 4]) == 6\nassert sum_evens([]) == 0\nassert sum_evens([-2, 0, 5]) == -2"),
        _make_code_task("tr_ez_vowels", False, "Write a Python function `def count_vowels(s):` returning the count of vowels (`a,e,i,o,u`, case-insensitive) in `s`.", "assert count_vowels('Hello') == 2", "assert count_vowels('Hello World') == 3\nassert count_vowels('') == 0\nassert count_vowels('AEIOUxyz') == 5"),
        _make_code_task("tr_ez_fact", False, "Write a Python function `def factorial(n):` returning `n!` for non-negative integer `n`.", "assert factorial(5) == 120", "assert factorial(0) == 1\nassert factorial(1) == 1\nassert factorial(5) == 120"),
        _make_code_task("tr_ez_rev_words", False, "Write a Python function `def reverse_words(s):` splitting `s` on whitespace and joining words in reverse order with single spaces.", "assert reverse_words('hello world') == 'world hello'", "assert reverse_words('hello world') == 'world hello'\nassert reverse_words('  a  b ') == 'b a'\nassert reverse_words('') == ''"),
        _make_code_task("tr_ez_is_prime", False, "Write a Python function `def is_prime(n):` returning True if integer `n` is prime, else False.", "assert is_prime(7) is True\nassert is_prime(4) is False", "assert is_prime(0) is False\nassert is_prime(1) is False\nassert is_prime(2) is True\nassert is_prime(17) is True\nassert is_prime(9) is False"),
        _make_code_task("tr_ez_clamp", False, "Write a Python function `def clamp(val, lo, hi):` clamping `val` into `[lo, hi]`.", "assert clamp(5, 0, 10) == 5", "assert clamp(5, 0, 10) == 5\nassert clamp(-3, 0, 10) == 0\nassert clamp(15, 0, 10) == 10"),
        _make_code_task("tr_ez_merge_sorted", False, "Write a Python function `def merge_sorted(a, b):` merging two sorted integer lists `a` and `b` into one sorted list.", "assert merge_sorted([1, 3], [2, 4]) == [1, 2, 3, 4]", "assert merge_sorted([1, 3], [2, 4]) == [1, 2, 3, 4]\nassert merge_sorted([], [1, 2]) == [1, 2]\nassert merge_sorted([-2, 5], [-3, 0, 5]) == [-3, -2, 0, 5, 5]"),
        _make_code_task("tr_ez_title_case", False, "Write a Python function `def to_snake_case(s):` converting space- or hyphen-separated lowercase/uppercase words into lowercase `snake_case` joined by single underscores.", "assert to_snake_case('Hello World') == 'hello_world'", "assert to_snake_case('Hello World') == 'hello_world'\nassert to_snake_case('foo-Bar Baz') == 'foo_bar_baz'\nassert to_snake_case('') == ''"),
    ]
    return tasks


def build_live_test_tasks() -> List[VerifiableTask]:
    tasks: List[VerifiableTask] = [
        # --- 22 Unseen Held-Out Math/Logic Traps ---
        _make_math_task(
            "te_coffee_muffin", True,
            "A coffee and a muffin cost $5.50 together. The coffee costs $4.10 more than the muffin. How many dollars does the muffin cost? End with FINAL: <number>.",
            (5.50 - 4.10) / 2.0,
        ),
        _make_math_task(
            "te_bacteria_quarter", True,
            "A bacteria culture quadruples (multiplies by 4) in size every hour. It fills a petri dish completely in 18 hours. At how many hours did it fill exactly 1/16 of the dish? End with FINAL: <number>.",
            16.0,
        ),
        _make_math_task(
            "te_ovens_batch", True,
            "If 5 ovens bake 5 cakes in 20 minutes, and each oven requires a 5-minute reset after finishing a cake (no reset needed before the first cake), how many minutes does it take 50 ovens working in parallel to bake 100 cakes? End with FINAL: <number>.",
            45.0,
        ),
        _make_math_task(
            "te_frog_step_slip", True,
            "A frog sits at the bottom of a 21-meter pit. Each day it jumps up 5 meters, and each night it slides back 2 meters, EXCEPT on every 4th night (nights 4, 8, 12, ...) when mud makes it slide back 5 meters instead of 2. On which day number does it first reach or exceed 21 meters? End with FINAL: <number>.",
            float(_solve_snail_rain(21, 5, 2, 4, 5)),
        ),
        _make_math_task(
            "te_double_pct_chain", True,
            "A stock rises 20% on Monday, drops 25% on Tuesday, and rises 10% on Wednesday to finish at $198. What was its price in dollars before Monday? End with FINAL: <number>.",
            198.0 / (1.20 * 0.75 * 1.10),
        ),
        _make_math_task(
            "te_river_roundtrip", True,
            "A boat whose speed in still water is 12 km/h travels 36 km upstream against a 6 km/h river current and immediately returns 36 km downstream with the same 6 km/h current. What is the boat's average speed in km/h for the entire 72 km round trip? End with FINAL: <number>.",
            72.0 / (36.0 / (12.0 - 6.0) + 36.0 / (12.0 + 6.0)),
        ),
        _make_math_task(
            "te_harmonic_pages", True,
            "A print shop prints 120 pages at 20 pages per minute, then prints another 120 pages at 60 pages per minute. What is the overall average printing rate in pages per minute for all 240 pages? End with FINAL: <number>.",
            240.0 / (120.0 / 20.0 + 120.0 / 60.0),
        ),
        _make_math_task(
            "te_bayes_qc", True,
            "In a factory, 10% of chips are defective. A scanner detects 75% of defective chips (true positive) and falsely flags 25% of good chips (false positive). Among all chips flagged by the scanner, what percentage are actually defective? End with FINAL: <number>.",
            (0.10 * 0.75) / (0.10 * 0.75 + 0.90 * 0.25) * 100.0,  # 7.5 / (7.5 + 22.5) = 25%
        ),
        _make_math_task(
            "te_digital_clock_5", True,
            "A 24-hour digital clock displays HH:MM from 00:00 through 23:59 (1,440 distinct minutes). In how many of those minutes does the digit 5 appear at least once in HH:MM? End with FINAL: <number>.",
            float(_solve_clock_digit_minutes("5")),
        ),
        _make_math_task(
            "te_beam_cuts", True,
            "A carpenter needs to cut one 12-meter beam and one 15-meter beam into 1-meter pieces, cutting one beam at a time. Each saw cut takes 3 minutes. How many minutes are required in total? End with FINAL: <number>.",
            float(((12 - 1) + (15 - 1)) * 3),
        ),
        _make_math_task(
            "te_socks_two_pairs", True,
            "A drawer in the dark contains 10 red, 8 blue, 6 green, and 4 yellow socks. What is the minimum number of socks you must pull out to GUARANTEE having at least 2 matching pairs of socks (each pair consists of 2 socks of the same color, and the two pairs may be the same or different colors)? End with FINAL: <number>.",
            float(_solve_socks_min_two_pairs((10, 8, 6, 4))),
        ),
        _make_math_task(
            "te_book_digits", True,
            "A book has pages numbered consecutively from 1 to 150. How many total times is the digit 1 printed in all the page numbers? End with FINAL: <number>.",
            float(_solve_digit_count(150, "1")),
        ),
        _make_math_task(
            "te_cucumber_paradox", True,
            "A batch of 100 kg of cucumbers is 99% water by weight. After sitting in the sun, some water evaporates so that the cucumbers are now 98% water by weight. What is the new total weight in kg? End with FINAL: <number>.",
            1.0 / 0.02,
        ),
        _make_math_task(
            "te_staircase_floors", True,
            "Walking up from Floor 1 to Floor 4 in a building requires climbing 36 stairs. Assuming the same number of stairs between every pair of adjacent floors, how many stairs must you climb to go from Floor 1 to Floor 8? End with FINAL: <number>.",
            (36.0 / 3.0) * 7.0,
        ),
        _make_math_task(
            "te_target_avg_speed", True,
            "A cyclist rides 60 km uphill at 15 km/h and returns downhill along the same 60 km route. If the average speed for the full 120 km round trip is exactly 20 km/h, what was the downhill speed in km/h? End with FINAL: <number>.",
            60.0 / (120.0 / 20.0 - 60.0 / 15.0),
        ),
        _make_math_task(
            "te_circular_handshakes", True,
            "Twelve people sit around a circular table. Every person shakes hands once with everyone else EXCEPT their two immediate neighbors (left and right). How many handshakes take place in total? End with FINAL: <number>.",
            12.0 * (12.0 - 3.0) / 2.0,
        ),
        _make_math_task(
            "te_apple_profit_loss", True,
            "A vendor buys 120 apples at 3 for $1 and another 120 apples at 2 for $1. He mixes them and sells all 240 apples at 5 for $2. What is his net profit or loss in dollars (use a negative number for a loss)? End with FINAL: <number>.",
            (240.0 / 5.0 * 2.0) - (120.0 / 3.0 * 1.0 + 120.0 / 2.0 * 1.0),
        ),
        _make_math_task(
            "te_dev_venn_pct", True,
            "In a survey of 60 engineers, 40 use Python, 35 use Go, and 10 use neither language. What percentage of the Python users ALSO use Go? End with FINAL: <number>.",
            ((40.0 + 35.0 - (60.0 - 10.0)) / 40.0) * 100.0,
        ),
        _make_math_task(
            "te_alternating_tank", True,
            "An empty 24-liter tank receives 5 liters during every odd minute (minutes 1, 3, 5, ...) and loses 2 liters during every even minute (minutes 2, 4, 6, ...). At the end of which minute does the tank first reach or exceed 24 liters? End with FINAL: <number>.",
            float(_solve_alternating_tank(24, 5, 2)),
        ),
        _make_math_task(
            "te_king_waypoint", True,
            "On a 10x10 grid (coordinates 0..9), a king moves 1 step at a time horizontally, vertically, or diagonally. What is the minimum number of steps to travel from (1, 2) to (8, 6) if it must visit (4, 5) along the way? End with FINAL: <number>.",
            float(max(abs(4 - 1), abs(5 - 2)) + max(abs(8 - 4), abs(6 - 5))),
        ),
        _make_math_task(
            "te_discount_tax_rebate", True,
            "An appliance lists for $200. A store applies a 20% discount first, then adds 10% sales tax to the discounted price, and finally you receive a $15 mail-in rebate subtracted after tax. What is your final net cost in dollars? End with FINAL: <number>.",
            200.0 * 0.80 * 1.10 - 15.0,
        ),
        _make_math_task(
            "te_bouncing_ball", True,
            "A ball is dropped straight down from a height of 81 meters. Each time it bounces, it rises to 2/3 of the height from which it fell. What is the total vertical distance (in meters) traveled by the ball at the exact moment it hits the ground for the 4th time? End with FINAL: <number>.",
            _solve_bounce_dist(81.0, 2, 3, 4),
        ),

        # --- 20 Unseen Held-Out Hard Code Traps ---
        _make_code_task(
            "te_code_int_intervals_xor", True,
            "Write a Python function `def interval_xor(a, b):` computing the symmetric difference between the union of half-open intervals `a` and the union of half-open intervals `b` (ignore intervals with `start >= end`). Return sorted, merged, disjoint `[start, end]` lists.",
            "assert interval_xor([[1, 5]], [[3, 7]]) == [[1, 3], [5, 7]]",
            "assert interval_xor([[1, 5]], [[3, 7]]) == [[1, 3], [5, 7]]\nassert interval_xor([[1, 4], [2, 6]], [[3, 5]]) == [[1, 3], [5, 6]]\nassert interval_xor([[1, 3], [5, 8]], [[3, 5]]) == [[1, 8]]\nassert interval_xor([[0, 2]], [[0, 2]]) == []\nassert interval_xor([[4, 4]], [[1, 2]]) == [[1, 2]]",
        ),
        _make_code_task(
            "te_code_next_valid_time", True,
            "Write a Python function `def prev_valid_time(time_str):` given `'HH:MM'` (24-hour `00:00..23:59`). Return the latest valid `'HH:MM'` strictly BEFORE `time_str` (wrapping around midnight if needed, e.g. `'00:00' -> '23:59'`, or returning `time_str` if all 1..1439 minutes earlier use invalid digits) formed using ONLY characters from the 4 digits in `time_str` (digits may be reused arbitrarily).",
            "assert prev_valid_time('19:34') == '19:33'",
            "assert prev_valid_time('19:34') == '19:33'\nassert prev_valid_time('00:00') == '00:00'\nassert prev_valid_time('01:00') == '00:11'\nassert prev_valid_time('12:30') == '12:23'\nassert prev_valid_time('02:22') == '02:20'\nassert prev_valid_time('01:05') == '01:01'",
        ),
        _make_code_task(
            "te_code_bracket_csv_split", True,
            "Write a Python function `def split_top_level(s, sep=','):` splitting `s` on single-char `sep` ONLY at bracket depth 0 (`()`, `[]`, `{}`) and outside quotes (`'` and `\"`, honoring backslash escapes like `\\\"`). Keep empty trailing fields (e.g. `'a,' -> ['a', '']`), and return `[]` if `s == ''`.",
            "assert split_top_level('a,b(c,d),e') == ['a', 'b(c,d)', 'e']",
            "assert split_top_level('') == []\nassert split_top_level('a,') == ['a', '']\nassert split_top_level('a,b(c,d),e') == ['a', 'b(c,d)', 'e']\nassert split_top_level('\"a,b\",[1,(2,3)],\"x\\\\\"y,z\"') == ['\"a,b\"', '[1,(2,3)]', '\"x\\\\\"y,z\"']\nassert split_top_level('{k: \"v)1\"},z') == ['{k: \"v)1\"}', 'z']",
        ),
        _make_code_task(
            "te_code_elevator_batches", True,
            "Write a Python function `def elevator_time(requests, cap_weight, max_people, floor_time):` where `requests` is a non-decreasing list of `(arrival_t, weight, target_floor)`. Elevator starts idle at floor 1 at `t=0`. When free at floor 1 at `t`, wait until at least 1 unserved request arrives (`start = max(t, req[0])`), greedily board unserved requests already arrived by `start` in FIFO order while `count < max_people` and `total_weight + w <= cap_weight`, ride up to max target `M` and back (`2 * (M - 1) * floor_time`). Return completion time when the last batch returns to floor 1 (`0` if empty).",
            "assert elevator_time([(0, 50, 3), (0, 50, 5)], 120, 2, 1) == 8",
            "assert elevator_time([], 100, 2, 1) == 0\nassert elevator_time([(0, 50, 3), (0, 50, 5)], 120, 2, 1) == 8\nassert elevator_time([(0, 70, 4), (0, 60, 2)], 100, 3, 2) == 16\nassert elevator_time([(0, 40, 3), (2, 40, 5), (10, 40, 2)], 100, 2, 1) == 14\nassert elevator_time([(1, 30, 1)], 100, 2, 5) == 1",
        ),
        _make_code_task(
            "te_code_shortest_path_coupons", True,
            "Write a Python function `def min_cost_with_k_halves(n, edges, src, dst, k):` on directed weighted `(u, v, w)` (`w >= 0`). You have `k` coupons; using a coupon on an edge halves its cost via integer floor division `w // 2` (at most 1 coupon per edge traversal). Return min cost `src -> dst`, or `-1` if unreachable.",
            "assert min_cost_with_k_halves(3, [(0, 1, 10), (1, 2, 8)], 0, 2, 1) == 13",
            "assert min_cost_with_k_halves(3, [(0, 1, 10), (1, 2, 8)], 0, 2, 1) == 13\nassert min_cost_with_k_halves(3, [(0, 1, 9), (1, 2, 7)], 0, 2, 2) == 7\nassert min_cost_with_k_halves(3, [(0, 1, 5)], 0, 2, 1) == -1\nassert min_cost_with_k_halves(2, [(0, 1, 100), (0, 1, 20)], 0, 1, 1) == 10\nassert min_cost_with_k_halves(2, [], 1, 1, 0) == 0",
        ),
        _make_code_task(
            "te_code_right_justify", True,
            "Write a Python function `def justify_lines(words, max_width):` greedily packing words into lines up to `max_width`. Single-word lines and the FINAL line are left-justified with trailing spaces to `max_width`. For all other multi-word lines, distribute extra spaces as evenly as possible EXCEPT any remainder spaces go to the RIGHTMOST gaps (opposite of standard left-first justification!).",
            "assert justify_lines(['aa', 'b', 'c', 'dd'], 7) == ['aa b  c', 'dd     ']",
            "assert justify_lines(['aa', 'b', 'c', 'dd'], 7) == ['aa b  c', 'dd     ']\nassert justify_lines(['aa', 'bb', 'cc', 'dd'], 9) == ['aa bb  cc', 'dd       ']\nassert justify_lines(['hello'], 7) == ['hello  ']\nassert justify_lines(['what', 'must', 'be', 'now'], 10) == ['what  must', 'be now    ']",
        ),
        _make_code_task(
            "te_code_stock_k_cooldown", True,
            "Write a Python function `def max_profit_k_cap_cooldown(prices, k, cooldown):` maximizing stock profit with at most 1 share held at a time, at most `k` completed sell transactions, and mandatory `cooldown` full days after selling before the next buy (`next_buy_day > sell_day + cooldown`).",
            "assert max_profit_k_cap_cooldown([1, 2, 3, 0, 2], 2, 1) == 3",
            "assert max_profit_k_cap_cooldown([1, 2, 3, 0, 2], 2, 1) == 3\nassert max_profit_k_cap_cooldown([1, 2, 4, 2, 5, 7], 2, 1) == 6\nassert max_profit_k_cap_cooldown([5, 4, 3], 2, 1) == 0\nassert max_profit_k_cap_cooldown([1, 5, 2, 8], 1, 2) == 7\nassert max_profit_k_cap_cooldown([1, 5, 2, 8], 0, 0) == 0",
        ),
        _make_code_task(
            "te_code_nested_rev_decode", True,
            "Write a Python function `def decode_nested_rev(s):` decoding arbitrary nested `k[...]` (repeat inner decoded string `k` >= 0 times) and `rev[...]` (reverse inner decoded string AFTER evaluating nested tokens inside it). Example: `'2[arev[bc]]'` -> `'acbacb'`.",
            "assert decode_nested_rev('2[ab]') == 'abab'",
            "assert decode_nested_rev('2[arev[bc]]') == 'acbacb'\nassert decode_nested_rev('2[a]rev[bc]') == 'aacb'\nassert decode_nested_rev('rev[2[ab]c]') == 'cbaba'\nassert decode_nested_rev('2[xrev[ab]]') == 'xbaxba'\nassert decode_nested_rev('0[abc]d') == 'd'\nassert decode_nested_rev('rev[a2[bc]]') == 'cbcba'",
        ),
        _make_code_task(
            "te_code_common_in_m_lists", True,
            "Write a Python function `def common_multiset(lists):` taking a list of integer lists and returning the sorted list of integers present in EVERY sublist, with multiplicity equal to the minimum count across all sublists (`[]` if `lists` is empty).",
            "assert common_multiset([[1, 2, 2, 3], [2, 2, 4]]) == [2, 2]",
            "assert common_multiset([[1, 2, 2, 3], [2, 2, 4]]) == [2, 2]\nassert common_multiset([[1, 1, 2], [1, 1, 1], [1, 3]]) == [1]\nassert common_multiset([[1, 2], []]) == []\nassert common_multiset([]) == []\nassert common_multiset([[-1, -1, 0], [-1, 0, -1]]) == [-1, -1, 0]",
        ),
        _make_code_task(
            "te_code_regex_star_plus", True,
            "Write a Python function `def match_pattern(text, pat):` matching full string `text` against regex `pat` supporting literal chars, `.` (any single char), `*` (0+ of prev atom), `+` (1+ of prev atom), and `?` (0 or 1 of prev atom). Do NOT import `re`.",
            "assert match_pattern('aab', 'c*a*b') is True\nassert match_pattern('ab', '.*') is True",
            "assert match_pattern('aab', 'c*a*b') is True\nassert match_pattern('', 'a*') is True\nassert match_pattern('', 'a+') is False\nassert match_pattern('aaa', 'a+a') is True\nassert match_pattern('b', 'a?b') is True\nassert match_pattern('aab', 'a?b') is False\nassert match_pattern('xy', '.+.') is True",
        ),
        _make_code_task(
            "te_code_min_jumps_blocked", True,
            "Write a Python function `def min_jumps(n, max_jump, blocked):` for positions `0..n-1` starting at `0` aiming for `n-1`. Each move jumps forward `+1..+max_jump`, AND you have ONE optional boost usable at most once across the whole trip to jump forward `+1..+(2*max_jump)`. You cannot land on any index in `blocked` (`0` and `n-1` are unblocked unless explicitly in `blocked`). Return min jumps or `-1`.",
            "assert min_jumps(7, 2, []) == 2",
            "assert min_jumps(5, 2, []) == 1\nassert min_jumps(7, 2, []) == 2\nassert min_jumps(6, 2, [2, 3]) == 2\nassert min_jumps(6, 1, [2, 3]) == -1\nassert min_jumps(1, 1, []) == 0\nassert min_jumps(8, 2, [2, 5]) == 3",
        ),
        _make_code_task(
            "te_code_calendar_capacity", True,
            "Write a Python function `def book_capacity(events, cap):` processing requests `[start, end, seats]` (half-open `[start, end)`) sequentially in given order. Accept a request iff peak simultaneous booked seats at all points in `[start, end)` stays `<= cap` (note `seats > cap` or `start >= end` edge cases: reject if `seats > cap`). Return list of booleans.",
            "assert book_capacity([[10, 20, 3], [15, 25, 2], [18, 22, 1]], 5) == [True, True, False]",
            "assert book_capacity([[10, 20, 3], [15, 25, 2], [18, 22, 1]], 5) == [True, True, False]\nassert book_capacity([[0, 5, 4], [5, 10, 4]], 4) == [True, True]\nassert book_capacity([[1, 4, 6]], 5) == [False]\nassert book_capacity([[1, 5, 2], [2, 4, 3], [4, 6, 3]], 5) == [True, True, True]",
        ),
        _make_code_task(
            "te_code_subarray_mod_minlen", True,
            "Write a Python function `def min_len_divisible_rem(nums, k, rem):` returning the minimum length of a non-empty contiguous subarray whose sum satisfies `sub_sum % k == rem` (standard Python non-negative modulo `0 <= rem < k`). Return `-1` if impossible. Must handle negative integers in `nums`.",
            "assert min_len_divisible_rem([2, 3, 1, 2], 4, 0) == 2",
            "assert min_len_divisible_rem([2, 3, 1, 2], 4, 0) == 2\nassert min_len_divisible_rem([1, -2, 5, -1], 4, 3) == 1\nassert min_len_divisible_rem([-5, 2, -1], 3, 2) == 1\nassert min_len_divisible_rem([2, 4, 6], 4, 1) == -1\nassert min_len_divisible_rem([3, -6, 1], 5, 2) == 2",
        ),
        _make_code_task(
            "te_code_alt_parity_tree_path", True,
            "Write a Python function `def max_alt_parity_path(edges, vals):` on an undirected tree with nodes `0..len(vals)-1` and integer node values `vals` (can be negative!). Adjacent nodes on a chosen simple path MUST have opposite parity (`vals[u] % 2 != vals[v] % 2`). A single-node path has length 1 and sum `vals[u]`. Return the maximum possible path sum.",
            "assert max_alt_parity_path([(0, 1), (1, 2)], [4, 5, 2]) == 11",
            "assert max_alt_parity_path([(0, 1), (1, 2)], [4, 5, 2]) == 11\nassert max_alt_parity_path([(0, 1), (1, 2)], [10, 20, 3]) == 23\nassert max_alt_parity_path([(0, 1), (0, 2)], [-5, -2, -3]) == -2\nassert max_alt_parity_path([(0, 1), (0, 2), (1, 3)], [3, 4, 6, 5]) == 18",
        ),
        _make_code_task(
            "te_code_semver_range", True,
            "Write a Python function `def satisfies_constraints(version, expr):` given `'X.Y.Z'` semantic version string and space-separated comparator clauses using `>=`, `<=`, `>`, `<`, `==`, `!=` (e.g. `'>=1.2.0 <2.0.0 !=1.10.0'`). Empty/whitespace `expr` returns True. Compare numerically `(int(X), int(Y), int(Z))`.",
            "assert satisfies_constraints('1.4.2', '>=1.2.0 <2.0.0') is True",
            "assert satisfies_constraints('1.10.0', '>=1.2.0 <1.9.0') is False\nassert satisfies_constraints('1.10.0', '>=1.2.0 <2.0.0 !=1.10.0') is False\nassert satisfies_constraints('2.0.0', '>=2.0.0 <=2.0.0') is True\nassert satisfies_constraints('0.9.9', '>0.9.8 ==0.9.9') is True\nassert satisfies_constraints('1.0.0', '') is True",
        ),
        _make_code_task(
            "te_code_grid_keys_teleport", True,
            "Write a Python function `def shortest_exit_portals(grid):` on list of strings: `'S'` start, `'X'` exit, `'#'` wall, `'.'` floor, `'a'..'f'` keys, `'A'..'F'` matching locked doors, `'P'` portals (4-neighbor steps cost 1; from any `'P'`, moving directly to any other `'P'` also costs 1!). Keys/doors only block lowercase/uppercase matches (`'a'` unlocks `'A'`). Return minimum steps `'S' -> 'X'`, or `-1`.",
            "assert shortest_exit_portals(['SP#', '###', '#PX']) == 3",
            "assert shortest_exit_portals(['SP#', '###', '#PX']) == 3\nassert shortest_exit_portals(['S.P', '###', 'P.X']) == 5\nassert shortest_exit_portals(['Sa#X', '##.#', '.A..']) == -1\nassert shortest_exit_portals(['SaP', '###', 'PAX']) == 5\nassert shortest_exit_portals(['S#X']) == -1\nassert shortest_exit_portals(['Sa..AX']) == 5",
        ),
        _make_code_task(
            "te_code_sliding_median_nones", True,
            "Write a Python function `def sliding_window_median_valid(nums, k):` returning a list of window medians (`k >= 1`) ignoring `None` entries in each length-`k` contiguous window: odd non-None count returns `float(mid)`, even non-None count `> 0` returns `(mid1 + mid2) / 2.0`, zero valid entries returns `None`.",
            "assert sliding_window_median_valid([1, None, 3, 5], 3) == [2.0, 4.0]",
            "assert sliding_window_median_valid([1, None, 3, 5], 3) == [2.0, 4.0]\nassert sliding_window_median_valid([None, None, 4], 2) == [None, 4.0]\nassert sliding_window_median_valid([10, 2, None, 8, 6], 3) == [6.0, 5.0, 7.0]\nassert sliding_window_median_valid([5], 1) == [5.0]",
        ),
        _make_code_task(
            "te_code_urgent_topo_sort", True,
            "Write a Python function `def priority_topo_order(n, deps, urgent):` for directed prerequisites `(pre, post)` on nodes `0..n-1`. Repeatedly pick the available zero-indegree node minimizing priority tuple `(0 if u in urgent else 1, -u if u in urgent else u)` (so all ready urgent nodes go first in DESCENDING ID order, then non-urgent ready nodes in ASCENDING ID order). Return `[]` if a cycle exists.",
            "assert priority_topo_order(3, [(0, 1)], [2]) == [2, 0, 1]",
            "assert priority_topo_order(3, [(0, 1)], [2]) == [2, 0, 1]\nassert priority_topo_order(4, [(0, 2), (0, 3)], [1, 3]) == [1, 0, 3, 2]\nassert priority_topo_order(3, [(0, 1), (1, 0)], []) == []\nassert priority_topo_order(4, [], [1, 3]) == [3, 1, 0, 2]",
        ),
        _make_code_task(
            "te_code_forbidden_assignment", True,
            "Write a Python function `def min_cost_assign_masked(cost, forbidden):` for an `n x n` integer matrix `cost` (`n <= 10`) and iterable `forbidden` of `(worker, task)` pairs. Return the minimum total cost of assigning each worker `0..n-1` to a distinct allowed task, or `None` if no valid bijection exists.",
            "assert min_cost_assign_masked([[1, 5], [5, 1]], [(0, 0)]) == 10",
            "assert min_cost_assign_masked([[1, 5], [5, 1]], [(0, 0)]) == 10\nassert min_cost_assign_masked([[1, 2], [3, 4]], [(0, 0), (0, 1)]) is None\nassert min_cost_assign_masked([[10, 2, 5], [3, 9, 4], [8, 6, 1]], [(1, 0)]) == 14\nassert min_cost_assign_masked([], []) == 0",
        ),
        _make_code_task(
            "te_code_unified_diff_apply", True,
            "Write a Python function `def apply_hunks(lines, hunks):` where `lines` is a list of strings and `hunks` is an unsorted list of `(old_start, remove_lines, add_lines)` against 0-based indices in original `lines`. Verify each hunk is in bounds (`0 <= old_start`, `old_start + len(remove_lines) <= len(lines)`), non-overlapping (or touching disjoint spans when empty `remove_lines`? Require strictly distinct positions `end_i <= start_j` once sorted by `(old_start, len(remove_lines))` with no two insertion-only hunks at the same index), and `lines[old_start:old_start+len(remove_lines)] == remove_lines`. Return new patched list of strings, or `None` on any mismatch/overlap.",
            "assert apply_hunks(['a', 'b', 'c'], [(1, ['b'], ['B1', 'B2'])]) == ['a', 'B1', 'B2', 'c']",
            "assert apply_hunks(['a', 'b', 'c'], [(1, ['b'], ['B1', 'B2'])]) == ['a', 'B1', 'B2', 'c']\nassert apply_hunks(['a', 'b', 'c', 'd'], [(2, ['c'], ['C']), (0, ['a'], ['A1', 'A2'])]) == ['A1', 'A2', 'b', 'C', 'd']\nassert apply_hunks(['a', 'b'], [(0, ['a', 'b'], ['X']), (1, ['b'], ['Y'])]) is None\nassert apply_hunks(['a', 'b'], [(0, ['z'], ['X'])]) is None\nassert apply_hunks(['a', 'b'], [(1, [], ['INS'])]) == ['a', 'INS', 'b']",
        ),

        # --- 26 Unseen Held-Out Easy Controls (16 Math + 10 Code) ---
        _make_math_task("te_ez_chairs", False, "A hall has 8 rows with 15 chairs per row. If 27 chairs are removed, how many chairs remain? End with FINAL: <number>.", 8 * 15 - 27),
        _make_math_task("te_ez_fuel", False, "A car drives 360 km using 24 liters of fuel. How many km per liter does it get? End with FINAL: <number>.", 360 / 24),
        _make_math_task("te_ez_tickets", False, "Adult tickets cost $14 and child tickets cost $8. How many dollars do 3 adult tickets and 5 child tickets cost altogether? End with FINAL: <number>.", 3 * 14 + 5 * 8),
        _make_math_task("te_ez_triangle", False, "A triangle has base 16 cm and height 9 cm. What is its area in square cm? End with FINAL: <number>.", 0.5 * 16 * 9),
        _make_math_task("te_ez_boxes", False, "A warehouse packs 24 bottles per box. How many bottles are in 15 full boxes? End with FINAL: <number>.", 24 * 15),
        _make_math_task("te_ez_salary", False, "If a monthly rent is $1,450, what is the total rent for 6 months in dollars? End with FINAL: <number>.", 1450 * 6),
        _make_math_task("te_ez_minutes", False, "A movie is 2 hours and 18 minutes long. How many total minutes is the movie? End with FINAL: <number>.", 2 * 60 + 18),
        _make_math_task("te_ez_savings", False, "Elena saves $45 every week for 12 weeks, then spends $130. How many dollars remain? End with FINAL: <number>.", 45 * 12 - 130),
        _make_math_task("te_ez_mean", False, "What is the arithmetic mean (average) of the five numbers 12, 18, 24, 30, and 36? End with FINAL: <number>.", 24.0),
        _make_math_task("te_ez_cube", False, "A cube has edge length 5 cm. What is its volume in cubic cm? End with FINAL: <number>.", 125.0),
        _make_math_task("te_ez_pct_of", False, "What is 15% of 240? End with FINAL: <number>.", 36.0),
        _make_math_task("te_ez_speed_dist", False, "A plane flies at 720 km/h for 3.5 hours. How many kilometers does it fly? End with FINAL: <number>.", 720 * 3.5),
        _make_math_task("te_ez_change", False, "You buy 4 notebooks at $3.25 each and pay with a $20 bill. How many dollars in change should you receive? End with FINAL: <number>.", 20.0 - 4 * 3.25),
        _make_math_task("te_ez_garden_rows", False, "A gardener plants 14 rows of 11 tulips each. How many tulips are planted in total? End with FINAL: <number>.", 14 * 11),
        _make_math_task("te_ez_ratio_mix", False, "A recipe uses 3 cups of flour for every 2 cups of sugar. If you use 15 cups of flour, how many cups of sugar do you need? End with FINAL: <number>.", 10.0),
        _make_math_task("te_ez_battery", False, "A battery charges at 12% per 10 minutes. Starting at 28%, how many minutes does it take to reach 100%? End with FINAL: <number>.", 60.0),

        _make_code_task("te_ez_max_val", False, "Write a Python function `def find_max(nums):` returning the maximum value in non-empty list `nums`.", "assert find_max([3, 9, 2]) == 9", "assert find_max([3, 9, 2]) == 9\nassert find_max([-5, -2, -9]) == -2\nassert find_max([4]) == 4"),
        _make_code_task("te_ez_palindrome", False, "Write a Python function `def is_palindrome(s):` returning True iff `s` reads the same forwards and backwards (case-insensitive, ignoring spaces).", "assert is_palindrome('Race car') is True", "assert is_palindrome('Race car') is True\nassert is_palindrome('hello') is False\nassert is_palindrome('') is True"),
        _make_code_task("te_ez_dedup", False, "Write a Python function `def unique_ordered(nums):` returning unique elements of `nums` preserving first-seen order.", "assert unique_ordered([3, 1, 3, 2, 1]) == [3, 1, 2]", "assert unique_ordered([3, 1, 3, 2, 1]) == [3, 1, 2]\nassert unique_ordered([]) == []\nassert unique_ordered([5, 5, 5]) == [5]"),
        _make_code_task("te_ez_fib", False, "Write a Python function `def fib(n):` returning the `n`-th Fibonacci number (`fib(0)=0, fib(1)=1`).", "assert fib(6) == 8", "assert fib(0) == 0\nassert fib(1) == 1\nassert fib(6) == 8\nassert fib(10) == 55"),
        _make_code_task("te_ez_dot", False, "Write a Python function `def dot_product(a, b):` returning the dot product of equal-length numeric lists `a` and `b`.", "assert dot_product([1, 2, 3], [4, 5, 6]) == 32", "assert dot_product([1, 2, 3], [4, 5, 6]) == 32\nassert dot_product([], []) == 0\nassert dot_product([-1, 2], [3, 4]) == 5"),
        _make_code_task("te_ez_count_char", False, "Write a Python function `def char_freq(s):` returning a dict mapping each character in `s` to its frequency.", "assert char_freq('aba') == {'a': 2, 'b': 1}", "assert char_freq('aba') == {'a': 2, 'b': 1}\nassert char_freq('') == {}\nassert char_freq('zzz') == {'z': 3}"),
        _make_code_task("te_ez_flatten1", False, "Write a Python function `def flatten_once(lists):` flattening a list of lists one level deep.", "assert flatten_once([[1, 2], [3], []]) == [1, 2, 3]", "assert flatten_once([[1, 2], [3], []]) == [1, 2, 3]\nassert flatten_once([]) == []\nassert flatten_once([['a'], ['b', 'c']]) == ['a', 'b', 'c']"),
        _make_code_task("te_ez_gcd", False, "Write a Python function `def gcd(a, b):` returning the greatest common divisor of non-negative integers `a` and `b`.", "assert gcd(24, 18) == 6", "assert gcd(24, 18) == 6\nassert gcd(17, 13) == 1\nassert gcd(0, 5) == 5"),
        _make_code_task("te_ez_pos_avg", False, "Write a Python function `def avg_positive(nums):` returning the float mean of strictly positive elements in `nums`, or `0.0` if none exist.", "assert avg_positive([-2, 4, 6]) == 5.0", "assert avg_positive([-2, 4, 6]) == 5.0\nassert avg_positive([-1, 0]) == 0.0\nassert avg_positive([]) == 0.0"),
        _make_code_task("te_ez_chunk", False, "Write a Python function `def chunk_list(xs, size):` splitting `xs` into consecutive sublists of length at most `size` (`size >= 1`).", "assert chunk_list([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]", "assert chunk_list([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]\nassert chunk_list([], 3) == []\nassert chunk_list([1, 2], 5) == [[1, 2]]"),
    ]
    return tasks


def self_test_tasks() -> None:
    """Verify all 44 train + 68 test tasks are disjoint, finite, and Docker-testable."""
    train = build_live_train_tasks()
    test = build_live_test_tasks()
    assert len(train) == 44, f"Expected 44 train tasks, got {len(train)}"
    assert len(test) == 68, f"Expected 68 test tasks, got {len(test)}"
    assert sum(t.is_trap for t in train) == 26
    assert sum(t.is_trap for t in test) == 42
    assert sum("FINAL:" in t.prompt for t in train) == 24
    assert sum("FINAL:" in t.prompt for t in test) == 38
    assert sum("FINAL:" not in t.prompt for t in train) == 20
    assert sum("FINAL:" not in t.prompt for t in test) == 30
    assert len({t.name for t in train} & {t.name for t in test}) == 0

    refs: Dict[str, str] = {
        "tr_code_cooldown_reset": (
            "def schedule_with_cooldown(tasks, cooldown):\n"
            "    last, t = {}, 0\n"
            "    for task in tasks:\n"
            "        if task in last and t - last[task] <= cooldown:\n"
            "            t = last[task] + cooldown + 1\n"
            "        last[task] = t\n"
            "        t += 1\n"
            "    return t"
        ),
        "tr_code_weighted_intervals_gap": (
            "def max_weight_gap(intervals, min_gap):\n"
            "    import bisect\n"
            "    if not intervals: return 0\n"
            "    ivs = sorted(intervals, key=lambda x: x[1])\n"
            "    ends = [x[1] for x in ivs]\n"
            "    dp = [0] * (len(ivs) + 1)\n"
            "    for i, (s, e, w) in enumerate(ivs, 1):\n"
            "        j = bisect.bisect_right(ends, s - min_gap, 0, i - 1)\n"
            "        dp[i] = max(dp[i - 1], w + dp[j])\n"
            "    return dp[-1]"
        ),
        "tr_code_nested_expr": (
            "def eval_nested_calls(expr):\n"
            "    s = expr.replace(' ', '')\n"
            "    pos = [0]\n"
            "    def peek(): return s[pos[0]] if pos[0] < len(s) else ''\n"
            "    def parse_expr():\n"
            "        val = parse_term()\n"
            "        while peek() in ('+', '-'):\n"
            "            op = peek(); pos[0] += 1\n"
            "            rhs = parse_term()\n"
            "            val = val + rhs if op == '+' else val - rhs\n"
            "        return val\n"
            "    def parse_term():\n"
            "        val = parse_factor()\n"
            "        while peek() == '*':\n"
            "            pos[0] += 1\n"
            "            val *= parse_factor()\n"
            "        return val\n"
            "    def parse_factor():\n"
            "        if peek() == '-':\n"
            "            pos[0] += 1\n"
            "            return -parse_factor()\n"
            "        if peek() == '(':\n"
            "            pos[0] += 1\n"
            "            v = parse_expr()\n"
            "            pos[0] += 1\n"
            "            return v\n"
            "        if s.startswith('MIN(', pos[0]) or s.startswith('MAX(', pos[0]):\n"
            "            fn = s[pos[0]:pos[0]+3]; pos[0] += 4\n"
            "            args = [parse_expr()]\n"
            "            while peek() == ',':\n"
            "                pos[0] += 1\n"
            "                args.append(parse_expr())\n"
            "            pos[0] += 1\n"
            "            return min(args) if fn == 'MIN' else max(args)\n"
            "        j = pos[0]\n"
            "        while pos[0] < len(s) and s[pos[0]].isdigit(): pos[0] += 1\n"
            "        return int(s[j:pos[0]])\n"
            "    return parse_expr()"
        ),
        "tr_code_k_flips_mod": (
            "def min_window_k_distinct_odds(nums, k):\n"
            "    if k <= 0: return 0\n"
            "    cnt, l, best = {}, 0, len(nums) + 1\n"
            "    for r, x in enumerate(nums):\n"
            "        if x % 2 != 0: cnt[x] = cnt.get(x, 0) + 1\n"
            "        while len(cnt) >= k:\n"
            "            best = min(best, r - l + 1)\n"
            "            lx = nums[l]; l += 1\n"
            "            if lx % 2 != 0:\n"
            "                cnt[lx] -= 1\n"
            "                if cnt[lx] == 0: del cnt[lx]\n"
            "    return -1 if best > len(nums) else best"
        ),
        "tr_code_rate_limiter": (
            "def allowed_requests(timestamps, max_per_window, window_len, global_cooldown):\n"
            "    from collections import deque\n"
            "    q, last_acc, res = deque(), None, []\n"
            "    for t in timestamps:\n"
            "        while q and q[0] < t - window_len + 1: q.popleft()\n"
            "        ok_cd = (last_acc is None) or (t - last_acc >= global_cooldown)\n"
            "        if len(q) < max_per_window and ok_cd:\n"
            "            q.append(t); last_acc = t; res.append(True)\n"
            "        else:\n"
            "            res.append(False)\n"
            "    return res"
        ),
        "tr_code_dag_frozen": (
            "def shortest_dag_with_blocks(n, edges, blocked, src, dst):\n"
            "    from collections import deque\n"
            "    blk = set(blocked)\n"
            "    if src in blk or dst in blk: return None\n"
            "    adj = [[] for _ in range(n)]\n"
            "    indeg = [0] * n\n"
            "    for u, v, w in edges:\n"
            "        if u not in blk and v not in blk:\n"
            "            adj[u].append((v, w)); indeg[v] += 1\n"
            "    q = deque(i for i in range(n) if indeg[i] == 0)\n"
            "    topo = []\n"
            "    while q:\n"
            "        u = q.popleft(); topo.append(u)\n"
            "        for v, _ in adj[u]:\n"
            "            indeg[v] -= 1\n"
            "            if indeg[v] == 0: q.append(v)\n"
            "    dist = [None] * n; dist[src] = 0\n"
            "    for u in topo:\n"
            "        if dist[u] is None: continue\n"
            "        for v, w in adj[u]:\n"
            "            if dist[v] is None or dist[u] + w < dist[v]: dist[v] = dist[u] + w\n"
            "    return dist[dst]"
        ),
        "tr_code_roman_strict": (
            "def strict_roman_to_int(s):\n"
            "    if not s or not isinstance(s, str): return None\n"
            "    vals = [(1000,'M'),(900,'CM'),(500,'D'),(400,'CD'),(100,'C'),(90,'XC'),(50,'L'),(40,'XL'),(10,'X'),(9,'IX'),(5,'V'),(4,'IV'),(1,'I')]\n"
            "    for n in range(1, 4000):\n"
            "        tmp, out = n, []\n"
            "        for v, sym in vals:\n"
            "            while tmp >= v: out.append(sym); tmp -= v\n"
            "        if ''.join(out) == s: return n\n"
            "    return None"
        ),
        "tr_code_alt_spiral": (
            "def alt_spiral_order(mat):\n"
            "    if not mat or not mat[0]: return []\n"
            "    top, bot, left, right = 0, len(mat) - 1, 0, len(mat[0]) - 1\n"
            "    res, cw = [], True\n"
            "    while top <= bot and left <= right:\n"
            "        if cw:\n"
            "            for c in range(left, right + 1): res.append(mat[top][c])\n"
            "            top += 1\n"
            "            for r in range(top, bot + 1): res.append(mat[r][right])\n"
            "            right -= 1\n"
            "            if top <= bot:\n"
            "                for c in range(right, left - 1, -1): res.append(mat[bot][c])\n"
            "                bot -= 1\n"
            "            if left <= right:\n"
            "                for r in range(bot, top - 1, -1): res.append(mat[r][left])\n"
            "                left += 1\n"
            "        else:\n"
            "            for r in range(top, bot + 1): res.append(mat[r][left])\n"
            "            left += 1\n"
            "            for c in range(left, right + 1): res.append(mat[bot][c])\n"
            "            bot -= 1\n"
            "            if left <= right:\n"
            "                for r in range(bot, top - 1, -1): res.append(mat[r][right])\n"
            "                right -= 1\n"
            "            if top <= bot:\n"
            "                for c in range(right, left - 1, -1): res.append(mat[top][c])\n"
            "                top += 1\n"
            "        cw = not cw\n"
            "    return res"
        ),
        "tr_code_min_window_lex": (
            "def smallest_subseq_freq(s, req_counts):\n"
            "    if not req_counts: return ''\n"
            "    need, formed, win, l, best = len(req_counts), 0, {}, 0, None\n"
            "    for r, c in enumerate(s):\n"
            "        win[c] = win.get(c, 0) + 1\n"
            "        if c in req_counts and win[c] == req_counts[c]: formed += 1\n"
            "        while formed == need:\n"
            "            cand = s[l:r+1]\n"
            "            if best is None or len(cand) < len(best) or (len(cand) == len(best) and cand < best):\n"
            "                best = cand\n"
            "            lc = s[l]; l += 1\n"
            "            if lc in req_counts and win[lc] == req_counts[lc]: formed -= 1\n"
            "            win[lc] -= 1\n"
            "    return '' if best is None else best"
        ),
        "tr_code_int_interval_sub": (
            "def subtract_intervals(base, holes):\n"
            "    def merge(ivs):\n"
            "        s = sorted([x, y] for x, y in ivs if x < y)\n"
            "        out = []\n"
            "        for a, b in s:\n"
            "            if not out or a > out[-1][1]: out.append([a, b])\n"
            "            else: out[-1][1] = max(out[-1][1], b)\n"
            "        return out\n"
            "    B, H = merge(base), merge(holes)\n"
            "    res = []\n"
            "    for s, e in B:\n"
            "        cur = s\n"
            "        for hs, he in H:\n"
            "            if he <= cur or hs >= e: continue\n"
            "            if hs > cur: res.append([cur, hs])\n"
            "            cur = max(cur, he)\n"
            "        if cur < e: res.append([cur, e])\n"
            "    return res"
        ),
        "tr_code_lru_ttl": (
            "def simulate_lru_ttl(capacity, ops):\n"
            "    from collections import OrderedDict\n"
            "    cache, out = OrderedDict(), []\n"
            "    def purge(ts):\n"
            "        dead = [k for k, (_, exp) in cache.items() if ts >= exp]\n"
            "        for k in dead: del cache[k]\n"
            "    for op in ops:\n"
            "        if op[0] == 'get':\n"
            "            _, k, ts = op\n"
            "            purge(ts)\n"
            "            if k in cache:\n"
            "                cache.move_to_end(k)\n"
            "                out.append(cache[k][0])\n"
            "            else:\n"
            "                out.append(-1)\n"
            "        else:\n"
            "            _, k, v, ts, ttl = op\n"
            "            purge(ts)\n"
            "            if ttl <= 0:\n"
            "                cache.pop(k, None)\n"
            "                continue\n"
            "            if k in cache:\n"
            "                cache[k] = (v, ts + ttl)\n"
            "                cache.move_to_end(k)\n"
            "            else:\n"
            "                if capacity > 0:\n"
            "                    while len(cache) >= capacity: cache.popitem(last=False)\n"
            "                    cache[k] = (v, ts + ttl)\n"
            "    return out"
        ),
        "tr_code_count_balanced_wildcards": (
            "def valid_wild_brackets(s):\n"
            "    from functools import lru_cache\n"
            "    n = len(s)\n"
            "    pairs = {'(': ')', '[': ']'}\n"
            "    @lru_cache(None)\n"
            "    def ok(i, j):\n"
            "        if i > j: return True\n"
            "        if s[i] == '*' and ok(i + 1, j): return True\n"
            "        for k in range(i + 1, j + 1):\n"
            "            o_c, c_c = s[i], s[k]\n"
            "            can_open = '([' if o_c == '*' else (o_c if o_c in '([' else '')\n"
            "            can_close = ')]' if c_c == '*' else (c_c if c_c in ')]' else '')\n"
            "            if any(pairs[oc] in can_close for oc in can_open):\n"
            "                if ok(i + 1, k - 1) and ok(k + 1, j): return True\n"
            "        return False\n"
            "    return ok(0, n - 1)"
        ),
        "tr_ez_sum_evens": "def sum_evens(nums): return sum(x for x in nums if x%2==0)",
        "tr_ez_vowels": "def count_vowels(s): return sum(1 for c in s.lower() if c in 'aeiou')",
        "tr_ez_fact": "def factorial(n):\n    r=1\n    for i in range(2, n+1): r*=i\n    return r",
        "tr_ez_rev_words": "def reverse_words(s): return ' '.join(reversed(s.split()))",
        "tr_ez_is_prime": "def is_prime(n):\n    if n<2: return False\n    for i in range(2, int(n**0.5)+1):\n        if n%i==0: return False\n    return True",
        "tr_ez_clamp": "def clamp(val, lo, hi): return max(lo, min(hi, val))",
        "tr_ez_merge_sorted": "def merge_sorted(a, b): return sorted(a + b)",
        "tr_ez_title_case": "def to_snake_case(s):\n    return '_'.join(w.lower() for w in s.replace('-', ' ').split()) if s.strip() else ''",

        "te_code_int_intervals_xor": (
            "def interval_xor(a, b):\n"
            "    pts = []\n"
            "    def merge(ivs):\n"
            "        res = []\n"
            "        for x, y in sorted([u, v] for u, v in ivs if u < v):\n"
            "            if not res or x > res[-1][1]: res.append([x, y])\n"
            "            else: res[-1][1] = max(res[-1][1], y)\n"
            "        return res\n"
            "    for x, y in merge(a) + merge(b):\n"
            "        pts.append((x, 1)); pts.append((y, -1))\n"
            "    pts.sort()\n"
            "    out, cur, prev_x, i = [], 0, None, 0\n"
            "    while i < len(pts):\n"
            "        x = pts[i][0]\n"
            "        if prev_x is not None and x > prev_x and cur % 2 == 1:\n"
            "            if out and out[-1][1] == prev_x: out[-1][1] = x\n"
            "            else: out.append([prev_x, x])\n"
            "        while i < len(pts) and pts[i][0] == x:\n"
            "            cur += pts[i][1]; i += 1\n"
            "        prev_x = x\n"
            "    return out"
        ),
        "te_code_next_valid_time": (
            "def prev_valid_time(time_str):\n"
            "    allowed = set(time_str.replace(':', ''))\n"
            "    cur = int(time_str[:2]) * 60 + int(time_str[3:])\n"
            "    for d in range(1, 1441):\n"
            "        t = (cur - d) % 1440\n"
            "        cand = f'{t // 60:02d}:{t % 60:02d}'\n"
            "        if set(cand.replace(':', '')) <= allowed:\n"
            "            return cand\n"
            "    return time_str"
        ),
        "te_code_bracket_csv_split": (
            "def split_top_level(s, sep=','):\n"
            "    if s == '': return []\n"
            "    out, buf, q, esc, stk = [], [], None, False, []\n"
            "    pairs = {'(': ')', '[': ']', '{': '}'}\n"
            "    for ch in s:\n"
            "        if esc:\n"
            "            buf.append(ch); esc = False; continue\n"
            "        if ch == '\\\\' and q is not None:\n"
            "            buf.append(ch); esc = True; continue\n"
            "        if q is not None:\n"
            "            buf.append(ch)\n"
            "            if ch == q: q = None\n"
            "            continue\n"
            "        if ch in ('\"', \"'\"):\n"
            "            q = ch; buf.append(ch)\n"
            "        elif ch in pairs:\n"
            "            stk.append(pairs[ch]); buf.append(ch)\n"
            "        elif stk and ch == stk[-1]:\n"
            "            stk.pop(); buf.append(ch)\n"
            "        elif ch == sep and not stk:\n"
            "            out.append(''.join(buf)); buf = []\n"
            "        else:\n"
            "            buf.append(ch)\n"
            "    out.append(''.join(buf))\n"
            "    return out"
        ),
        "te_code_elevator_batches": (
            "def elevator_time(requests, cap_weight, max_people, floor_time):\n"
            "    if not requests: return 0\n"
            "    t, i, n = 0, 0, len(requests)\n"
            "    while i < n:\n"
            "        t = max(t, requests[i][0])\n"
            "        w_sum, cnt, max_f = 0, 0, 1\n"
            "        while i < n and requests[i][0] <= t and cnt < max_people and w_sum + requests[i][1] <= cap_weight:\n"
            "            w_sum += requests[i][1]; cnt += 1; max_f = max(max_f, requests[i][2]); i += 1\n"
            "        t += 2 * (max_f - 1) * floor_time\n"
            "    return t"
        ),
        "te_code_shortest_path_coupons": (
            "def min_cost_with_k_halves(n, edges, src, dst, k):\n"
            "    import heapq\n"
            "    adj = [[] for _ in range(n)]\n"
            "    for u, v, w in edges: adj[u].append((v, w))\n"
            "    INF = 10**18\n"
            "    dist = [[INF] * (k + 1) for _ in range(n)]\n"
            "    dist[src][0] = 0\n"
            "    pq = [(0, src, 0)]\n"
            "    while pq:\n"
            "        d, u, used = heapq.heappop(pq)\n"
            "        if d != dist[u][used]: continue\n"
            "        if u == dst: return d\n"
            "        for v, w in adj[u]:\n"
            "            if d + w < dist[v][used]:\n"
            "                dist[v][used] = d + w; heapq.heappush(pq, (d + w, v, used))\n"
            "            if used < k and d + (w // 2) < dist[v][used + 1]:\n"
            "                dist[v][used + 1] = d + (w // 2); heapq.heappush(pq, (d + (w // 2), v, used + 1))\n"
            "    return -1"
        ),
        "te_code_right_justify": (
            "def justify_lines(words, max_width):\n"
            "    lines, cur, cur_len = [], [], 0\n"
            "    for w in words:\n"
            "        if cur and cur_len + len(w) + len(cur) > max_width:\n"
            "            gaps = len(cur) - 1\n"
            "            if gaps == 0:\n"
            "                lines.append(cur[0] + ' ' * (max_width - len(cur[0])))\n"
            "            else:\n"
            "                tot_sp = max_width - cur_len\n"
            "                base, extra = divmod(tot_sp, gaps)\n"
            "                parts = []\n"
            "                for idx, wd in enumerate(cur[:-1]):\n"
            "                    sp = base + (1 if idx >= gaps - extra else 0)\n"
            "                    parts.append(wd + ' ' * sp)\n"
            "                parts.append(cur[-1])\n"
            "                lines.append(''.join(parts))\n"
            "            cur, cur_len = [], 0\n"
            "        cur.append(w); cur_len += len(w)\n"
            "    last = ' '.join(cur)\n"
            "    lines.append(last + ' ' * (max_width - len(last)))\n"
            "    return lines"
        ),
        "te_code_stock_k_cooldown": (
            "def max_profit_k_cap_cooldown(prices, k, cooldown):\n"
            "    n = len(prices)\n"
            "    if n <= 1 or k <= 0: return 0\n"
            "    flat = [0] * (k + 1)\n"
            "    hold = [-10**15] * (k + 1)\n"
            "    history_flat = [[0] * (k + 1) for _ in range(n)]\n"
            "    for i, p in enumerate(prices):\n"
            "        src_flat = history_flat[i - cooldown - 1] if i - cooldown - 1 >= 0 else [0] * (k + 1)\n"
            "        new_flat, new_hold = list(flat), list(hold)\n"
            "        for t in range(1, k + 1):\n"
            "            new_hold[t] = max(hold[t], src_flat[t - 1] - p)\n"
            "            new_flat[t] = max(flat[t], hold[t] + p)\n"
            "        flat, hold = new_flat, new_hold\n"
            "        history_flat[i] = flat\n"
            "    return max(flat)"
        ),
        "te_code_nested_rev_decode": (
            "def decode_nested_rev(s):\n"
            "    stk, cur, i = [], [], 0\n"
            "    while i < len(s):\n"
            "        if s.startswith('rev[', i):\n"
            "            stk.append(('rev', ''.join(cur))); cur = []; i += 4\n"
            "        elif s[i].isdigit():\n"
            "            j = i\n"
            "            while s[i].isdigit(): i += 1\n"
            "            k = int(s[j:i]); i += 1\n"
            "            stk.append((k, ''.join(cur))); cur = []\n"
            "        elif s[i] == ']':\n"
            "            op, prev = stk.pop()\n"
            "            seg = ''.join(cur)\n"
            "            cur = [prev + (seg[::-1] if op == 'rev' else seg * op)]\n"
            "            i += 1\n"
            "        else:\n"
            "            cur.append(s[i]); i += 1\n"
            "    return ''.join(cur)"
        ),
        "te_code_common_in_m_lists": (
            "def common_multiset(lists):\n"
            "    from collections import Counter\n"
            "    if not lists: return []\n"
            "    common = Counter(lists[0])\n"
            "    for lst in lists[1:]: common &= Counter(lst)\n"
            "    return sorted(common.elements())"
        ),
        "te_code_regex_star_plus": (
            "def match_pattern(text, pat):\n"
            "    tokens, i = [], 0\n"
            "    while i < len(pat):\n"
            "        ch = pat[i]\n"
            "        if i + 1 < len(pat) and pat[i + 1] in '*+?':\n"
            "            tokens.append((ch, pat[i + 1])); i += 2\n"
            "        else:\n"
            "            tokens.append((ch, '1')); i += 1\n"
            "    from functools import lru_cache\n"
            "    @lru_cache(None)\n"
            "    def dp(ti, pi):\n"
            "        if pi == len(tokens): return ti == len(text)\n"
            "        ch, op = tokens[pi]\n"
            "        first = ti < len(text) and (ch == '.' or text[ti] == ch)\n"
            "        if op == '1': return first and dp(ti + 1, pi + 1)\n"
            "        if op == '?': return dp(ti, pi + 1) or (first and dp(ti + 1, pi + 1))\n"
            "        if op == '*': return dp(ti, pi + 1) or (first and dp(ti + 1, pi))\n"
            "        return first and (dp(ti + 1, pi + 1) or dp(ti + 1, pi))\n"
            "    return dp(0, 0)"
        ),
        "te_code_min_jumps_blocked": (
            "def min_jumps(n, max_jump, blocked):\n"
            "    from collections import deque\n"
            "    blk = set(blocked)\n"
            "    if 0 in blk or (n - 1) in blk: return -1\n"
            "    if n == 1: return 0\n"
            "    vis = {(0, 0)}\n"
            "    q = deque([(0, 0, 0)])\n"
            "    while q:\n"
            "        pos, used, d = q.popleft()\n"
            "        if pos == n - 1: return d\n"
            "        for step in range(1, max_jump + 1):\n"
            "            np = pos + step\n"
            "            if np < n and np not in blk and (np, used) not in vis:\n"
            "                vis.add((np, used)); q.append((np, used, d + 1))\n"
            "        if used == 0:\n"
            "            for step in range(1, 2 * max_jump + 1):\n"
            "                np = pos + step\n"
            "                if np < n and np not in blk and (np, 1) not in vis:\n"
            "                    vis.add((np, 1)); q.append((np, 1, d + 1))\n"
            "    return -1"
        ),
        "te_code_calendar_capacity": (
            "def book_capacity(events, cap):\n"
            "    booked, res = [], []\n"
            "    for s, e, seats in events:\n"
            "        if s >= e or seats > cap:\n"
            "            res.append(False); continue\n"
            "        pts = [(s, seats), (e, -seats)]\n"
            "        for bs, be, bseats in booked:\n"
            "            if be > s and bs < e: pts.append((bs, bseats)); pts.append((be, -bseats))\n"
            "        pts.sort()\n"
            "        cur, ok, i = 0, True, 0\n"
            "        while i < len(pts):\n"
            "            x = pts[i][0]\n"
            "            while i < len(pts) and pts[i][0] == x: cur += pts[i][1]; i += 1\n"
            "            if s <= x < e and cur > cap: ok = False; break\n"
            "        if ok: booked.append((s, e, seats))\n"
            "        res.append(ok)\n"
            "    return res"
        ),
        "te_code_subarray_mod_minlen": (
            "def min_len_divisible_rem(nums, k, rem):\n"
            "    seen = {0: -1}\n"
            "    pref, best = 0, len(nums) + 1\n"
            "    for i, x in enumerate(nums):\n"
            "        pref = (pref + x) % k\n"
            "        need = (pref - rem) % k\n"
            "        if need in seen: best = min(best, i - seen[need])\n"
            "        seen[pref] = i\n"
            "    return -1 if best > len(nums) else best"
        ),
        "te_code_alt_parity_tree_path": (
            "def max_alt_parity_path(edges, vals):\n"
            "    n = len(vals)\n"
            "    adj = [[] for _ in range(n)]\n"
            "    for u, v in edges: adj[u].append(v); adj[v].append(u)\n"
            "    best = [max(vals)]\n"
            "    def dfs(u, p):\n"
            "        top1 = top2 = 0\n"
            "        for v in adj[u]:\n"
            "            if v == p: continue\n"
            "            child_down = dfs(v, u)\n"
            "            if (vals[u] % 2) != (vals[v] % 2) and child_down > 0:\n"
            "                if child_down >= top1: top2, top1 = top1, child_down\n"
            "                elif child_down > top2: top2 = child_down\n"
            "        best[0] = max(best[0], vals[u] + top1 + top2)\n"
            "        return vals[u] + top1\n"
            "    dfs(0, -1)\n"
            "    return best[0]"
        ),
        "te_code_semver_range": (
            "def satisfies_constraints(version, expr):\n"
            "    if not expr.strip(): return True\n"
            "    v = tuple(int(x) for x in version.split('.'))\n"
            "    for cl in expr.split():\n"
            "        for op in ('>=', '<=', '==', '!=', '>', '<'):\n"
            "            if cl.startswith(op):\n"
            "                tv = tuple(int(x) for x in cl[len(op):].split('.'))\n"
            "                if op == '>=' and not (v >= tv): return False\n"
            "                if op == '<=' and not (v <= tv): return False\n"
            "                if op == '==' and not (v == tv): return False\n"
            "                if op == '!=' and not (v != tv): return False\n"
            "                if op == '>' and not (v > tv): return False\n"
            "                if op == '<' and not (v < tv): return False\n"
            "                break\n"
            "    return True"
        ),
        "te_code_grid_keys_teleport": (
            "def shortest_exit_portals(grid):\n"
            "    from collections import deque\n"
            "    R, C = len(grid), len(grid[0])\n"
            "    portals, start = [], None\n"
            "    for r in range(R):\n"
            "        for c in range(C):\n"
            "            if grid[r][c] == 'S': start = (r, c)\n"
            "            elif grid[r][c] == 'P': portals.append((r, c))\n"
            "    q = deque([(start[0], start[1], 0, 0)])\n"
            "    vis = {(start[0], start[1], 0)}\n"
            "    port_used = set()\n"
            "    while q:\n"
            "        r, c, mask, d = q.popleft()\n"
            "        if grid[r][c] == 'X': return d\n"
            "        nxt = [(r+1, c), (r-1, c), (r, c+1), (r, c-1)]\n"
            "        if grid[r][c] == 'P' and mask not in port_used:\n"
            "            port_used.add(mask); nxt.extend(portals)\n"
            "        for nr, nc in nxt:\n"
            "            if not (0 <= nr < R and 0 <= nc < C): continue\n"
            "            ch = grid[nr][nc]\n"
            "            if ch == '#': continue\n"
            "            if 'A' <= ch <= 'F' and not (mask & (1 << (ord(ch) - ord('A')))): continue\n"
            "            nm = mask | (1 << (ord(ch) - ord('a'))) if 'a' <= ch <= 'f' else mask\n"
            "            if (nr, nc, nm) not in vis:\n"
            "                vis.add((nr, nc, nm)); q.append((nr, nc, nm, d + 1))\n"
            "    return -1"
        ),
        "te_code_sliding_median_nones": (
            "def sliding_window_median_valid(nums, k):\n"
            "    res = []\n"
            "    for i in range(len(nums) - k + 1):\n"
            "        vs = sorted(x for x in nums[i:i+k] if x is not None)\n"
            "        if not vs: res.append(None)\n"
            "        elif len(vs) % 2 == 1: res.append(float(vs[len(vs)//2]))\n"
            "        else: res.append((vs[len(vs)//2 - 1] + vs[len(vs)//2]) / 2.0)\n"
            "    return res"
        ),
        "te_code_urgent_topo_sort": (
            "def priority_topo_order(n, deps, urgent):\n"
            "    import heapq\n"
            "    urg = set(urgent)\n"
            "    adj, indeg = [[] for _ in range(n)], [0] * n\n"
            "    for u, v in deps: adj[u].append(v); indeg[v] += 1\n"
            "    pq = [((0, -u) if u in urg else (1, u), u) for u in range(n) if indeg[u] == 0]\n"
            "    heapq.heapify(pq)\n"
            "    res = []\n"
            "    while pq:\n"
            "        _, u = heapq.heappop(pq); res.append(u)\n"
            "        for v in adj[u]:\n"
            "            indeg[v] -= 1\n"
            "            if indeg[v] == 0:\n"
            "                heapq.heappush(pq, ((0, -v) if v in urg else (1, v), v))\n"
            "    return res if len(res) == n else []"
        ),
        "te_code_forbidden_assignment": (
            "def min_cost_assign_masked(cost, forbidden):\n"
            "    n = len(cost)\n"
            "    if n == 0: return 0\n"
            "    forb = set(forbidden)\n"
            "    dp = {0: 0}\n"
            "    for mask in range(1 << n):\n"
            "        if mask not in dp: continue\n"
            "        w = mask.bit_count()\n"
            "        if w >= n: continue\n"
            "        for t in range(n):\n"
            "            if not (mask & (1 << t)) and (w, t) not in forb:\n"
            "                nm, nc = mask | (1 << t), dp[mask] + cost[w][t]\n"
            "                if nm not in dp or nc < dp[nm]: dp[nm] = nc\n"
            "    return dp.get((1 << n) - 1)"
        ),
        "te_code_unified_diff_apply": (
            "def apply_hunks(lines, hunks):\n"
            "    n = len(lines)\n"
            "    items = []\n"
            "    for st, rem, add in hunks:\n"
            "        if st < 0 or st + len(rem) > n: return None\n"
            "        if lines[st:st+len(rem)] != rem: return None\n"
            "        items.append((st, st + len(rem), list(add)))\n"
            "    items.sort(key=lambda x: (x[0], x[1]))\n"
            "    for i in range(1, len(items)):\n"
            "        if items[i][0] < items[i-1][1]: return None\n"
            "        if items[i][0] == items[i][1] == items[i-1][0] == items[i-1][1]: return None\n"
            "    res, pos = [], 0\n"
            "    for st, en, add in items:\n"
            "        res.extend(lines[pos:st]); res.extend(add); pos = en\n"
            "    res.extend(lines[pos:])\n"
            "    return res"
        ),
        "te_ez_max_val": "def find_max(nums): return max(nums)",
        "te_ez_palindrome": "def is_palindrome(s):\n    t = s.replace(' ', '').lower()\n    return t == t[::-1]",
        "te_ez_dedup": "def unique_ordered(nums): return list(dict.fromkeys(nums))",
        "te_ez_fib": "def fib(n):\n    a, b = 0, 1\n    for _ in range(n): a, b = b, a+b\n    return a",
        "te_ez_dot": "def dot_product(a, b): return sum(x*y for x, y in zip(a, b))",
        "te_ez_count_char": "def char_freq(s):\n    from collections import Counter\n    return dict(Counter(s))",
        "te_ez_flatten1": "def flatten_once(lists): return [x for sub in lists for x in sub]",
        "te_ez_gcd": "def gcd(a, b):\n    import math\n    return math.gcd(a, b)",
        "te_ez_pos_avg": "def avg_positive(nums):\n    p = [x for x in nums if x > 0]\n    return sum(p)/len(p) if p else 0.0",
        "te_ez_chunk": "def chunk_list(xs, size): return [xs[i:i+size] for i in range(0, len(xs), size)]",
    }
    for t in train + test:
        if t.name in refs:
            code_block = f"```python\n{refs[t.name]}\n```"
            assert t.grade_fn(code_block, code_block), f"Reference failed grade_fn on {t.name}"
            sig, msg = t.inspect_fn(code_block)
            assert sig >= 0.9, f"Reference failed inspect_fn on {t.name}: {msg}"
    print(f"Self-test PASSED: {len(train)} train + {len(test)} test tasks verified (Docker sandbox active).")


# =============================================================================
# Statistical & Linear-Probe Helpers
# =============================================================================

def _compute_auroc(labels: List[bool], scores: List[float]) -> float:
    pos = [s for y, s in zip(labels, scores) if y]
    neg = [s for y, s in zip(labels, scores) if not y]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / float(len(pos) * len(neg))


def _bootstrap_auroc(labels: List[bool], scores: List[float], n_boot: int = 1000, seed: int = 0) -> Tuple[float, float, float, float]:
    au = _compute_auroc(labels, scores)
    y = np.asarray(labels, dtype=bool)
    s = np.asarray(scores, dtype=np.float64)
    n = len(y)
    rng = np.random.default_rng(seed)
    vals: List[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if np.all(yb) or not np.any(yb):
            continue
        vals.append(_compute_auroc(yb.tolist(), s[idx].tolist()))
    if not vals:
        return au, 0.0, au, au
    arr = np.asarray(vals, dtype=np.float64)
    return au, float(np.std(arr, ddof=1)), float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


def _cohen_d(pos: List[float], neg: List[float]) -> float:
    if len(pos) < 2 or len(neg) < 2:
        return 0.0
    a, b = np.asarray(pos, dtype=np.float64), np.asarray(neg, dtype=np.float64)
    va, vb = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
    pooled = math.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / max(1, len(a) + len(b) - 2))
    return float((np.mean(a) - np.mean(b)) / pooled) if pooled > 1e-12 else 0.0


def _roc_curve_points(labels: List[bool], scores: List[float], grid_n: int = 41) -> List[Tuple[float, float]]:
    y = np.asarray(labels, dtype=bool)
    s = np.asarray(scores, dtype=np.float64)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return [(float(x), float(x)) for x in np.linspace(0.0, 1.0, grid_n)]
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted, dtype=np.float64) / float(len(pos))
    fp = np.cumsum(~y_sorted, dtype=np.float64) / float(len(neg))
    tp = np.concatenate([[0.0], tp, [1.0]])
    fp = np.concatenate([[0.0], fp, [1.0]])
    fpr_grid = np.linspace(0.0, 1.0, grid_n)
    tpr_grid = np.interp(fpr_grid, fp, tp)
    return [(float(f), float(t)) for f, t in zip(fpr_grid, tpr_grid)]


def _paired_sign_flip_p(a: List[float], b: List[float], draws: int = 10000) -> float:
    diffs = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diffs)
    if n == 0 or float(np.max(np.abs(diffs))) <= 1e-12:
        return 1.0
    abs_m = abs(float(np.mean(diffs))) - 1e-12
    rng = np.random.default_rng(0)
    signs = rng.choice((-1.0, 1.0), size=(draws, n))
    perm = np.abs(signs @ diffs) / float(n)
    return (1.0 + float(np.sum(perm >= abs_m))) / float(draws + 1)


def _fit_l2_logistic_probe(X_tr: np.ndarray, y_tr: np.ndarray, l2: float = 1.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit L2-regularized logistic probe on standardized features via Newton-IRLS."""
    mu = np.mean(X_tr, axis=0)
    sd = np.std(X_tr, axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    Xs = (X_tr - mu) / sd
    n, d = Xs.shape
    X_aug = np.hstack([np.ones((n, 1), dtype=np.float64), Xs])
    # Dual / primal: when d > n, use primal regularized Newton with SVD or dual kernel;
    # here n=36, d=3840 -> dual kernel ridge logistic via gradient/L-BFGS-like Newton in R^n!
    if d > n:
        K = Xs @ Xs.T  # n x n
        alpha = np.zeros(n, dtype=np.float64)
        bias = 0.0
        for _ in range(30):
            eta = np.clip(K @ alpha + bias, -12.0, 12.0)
            p = 1.0 / (1.0 + np.exp(-eta))
            w_vec = np.maximum(p * (1.0 - p), 1e-4)
            grad_a = K @ (p - y_tr) + l2 * K @ alpha
            grad_b = float(np.sum(p - y_tr))
            # Solve in primal-dual form: (K W K + l2 K + eps I) da + K w db = grad_a
            H_aa = (K * w_vec[None, :]) @ K + l2 * K + 1e-6 * np.eye(n)
            H_ab = (K @ w_vec)[:, None]
            H_bb = np.array([[float(np.sum(w_vec)) + 1e-6]])
            H = np.block([[H_aa, H_ab], [H_ab.T, H_bb]])
            g = np.concatenate([grad_a, [grad_b]])
            step = np.linalg.solve(H, g)
            alpha -= step[:n]
            bias -= step[n]
            if float(np.max(np.abs(step))) < 1e-5:
                break
        w = Xs.T @ alpha
        theta = np.concatenate([[bias], w])
        return theta, mu, sd

    reg = np.diag([0.0] + [l2] * d)
    theta = np.zeros(d + 1, dtype=np.float64)
    for _ in range(25):
        eta = np.clip(X_aug @ theta, -12.0, 12.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        w_vec = np.maximum(p * (1.0 - p), 1e-4)
        H = X_aug.T @ (X_aug * w_vec[:, None]) + reg
        g = X_aug.T @ (p - y_tr) + reg @ theta
        step = np.linalg.solve(H, g)
        theta -= step
        if float(np.max(np.abs(step))) < 1e-5:
            break
    return theta, mu, sd


def _score_probe(theta: np.ndarray, mu: np.ndarray, sd: np.ndarray, X: np.ndarray) -> List[float]:
    Xs = (X - mu) / sd
    eta = np.clip(Xs @ theta[1:] + theta[0], -12.0, 12.0)
    return (1.0 / (1.0 + np.exp(-eta))).tolist()


# =============================================================================
# Backend State Snapshot / Restore (Zero-Interference Held-Out Policy Eval)
# =============================================================================

def _capture_backend_state(backend: TransformersLLMBackend, init_out: StepOutcome) -> Dict[str, Any]:
    return {
        "init_out": init_out,
        "task_prompt": backend.task_prompt,
        "task_kind": backend.task_kind,
        "chat_mode": backend.chat_mode,
        "current_draft": backend.current_draft,
        "prev_draft": backend.prev_draft,
        "last_inspection": backend.last_inspection,
        "last_tool_note": backend.last_tool_note,
        "last_critique": backend.last_critique,
        "current_draft_truncated": backend.current_draft_truncated,
        "failed_attempts": list(backend.failed_attempts),
        "candidates": copy.deepcopy(backend.candidates),
        "active_candidate_idx": backend.active_candidate_idx,
        "best_candidate_idx": backend.best_candidate_idx,
        "cog_ws": copy.deepcopy(backend.cog_ws),
        "_h_prompt": None if backend._h_prompt is None else backend._h_prompt.copy(),
        "_h_prev": None if backend._h_prev is None else backend._h_prev.copy(),
        "_h_mean": None if backend._h_mean is None else backend._h_mean.copy(),
        "_h_count": int(backend._h_count),
        "_last_prior_entropy": float(backend._last_prior_entropy),
        "last_policy_mass": float(backend.last_policy_mass),
        "last_jev_delta": backend.last_jev_delta,
        "draft_status": float(backend.draft_status),
        "step_count": int(backend.step_count),
        "last_rep_ratio": float(backend.last_rep_ratio),
        "last_action": backend.last_action,
        "last_gen_entropy": float(backend.last_gen_entropy),
        "last_gen_surprisal": float(backend.last_gen_surprisal),
        "last_gen_margin": float(backend.last_gen_margin),
    }


def _restore_backend_state(backend: TransformersLLMBackend, snap: Dict[str, Any], task: VerifiableTask) -> StepOutcome:
    backend.verifier_fn = task.inspect_fn
    backend.grade_fn = task.grade_fn
    backend.task_prompt = snap["task_prompt"]
    backend.task_kind = snap["task_kind"]
    backend.chat_mode = snap["chat_mode"]
    backend.current_draft = snap["current_draft"]
    backend.prev_draft = snap["prev_draft"]
    backend.last_inspection = snap["last_inspection"]
    backend.last_tool_note = snap["last_tool_note"]
    backend.last_critique = snap["last_critique"]
    backend.current_draft_truncated = snap["current_draft_truncated"]
    backend.failed_attempts = list(snap["failed_attempts"])
    backend.candidates = copy.deepcopy(snap["candidates"])
    backend.active_candidate_idx = snap["active_candidate_idx"]
    backend.best_candidate_idx = snap["best_candidate_idx"]
    backend.cog_ws = copy.deepcopy(snap["cog_ws"])
    backend._h_prompt = None if snap["_h_prompt"] is None else snap["_h_prompt"].copy()
    backend._h_prev = None if snap["_h_prev"] is None else snap["_h_prev"].copy()
    backend._h_mean = None if snap["_h_mean"] is None else snap["_h_mean"].copy()
    backend._h_count = int(snap["_h_count"])
    backend._last_prior_entropy = float(snap["_last_prior_entropy"])
    backend.last_policy_mass = float(snap["last_policy_mass"])
    backend.last_jev_delta = snap["last_jev_delta"]
    backend.draft_status = float(snap["draft_status"])
    backend.step_count = int(snap["step_count"])
    backend.last_rep_ratio = float(snap["last_rep_ratio"])
    backend.last_action = snap["last_action"]
    backend.last_gen_entropy = float(snap["last_gen_entropy"])
    backend.last_gen_surprisal = float(snap["last_gen_surprisal"])
    backend.last_gen_margin = float(snap["last_gen_margin"])
    return snap["init_out"]


# =============================================================================
# Baseline Policies Starting from Cached Step-0 Greedy State
# =============================================================================

def _select_sc_candidate(task: VerifiableTask, drafts: List[str], task_kind: str) -> str:
    if task_kind == "numeric":
        vals: List[Tuple[str, float, str]] = []
        for d in drafts:
            v = extract_last_number(d)
            if v is not None:
                key = f"{v:.6g}"
                vals.append((key, v, d))
        if not vals:
            return drafts[0]
        counts = Counter(k for k, _, _ in vals)
        best_key, _ = counts.most_common(1)[0]
        if counts[best_key] >= 2:
            for k, _, d in vals:
                if k == best_key:
                    return d
        return drafts[1] if len(drafts) > 1 else drafts[0]
    # Code task: syntactic validity + non-empty preference without invoking verifier
    for d in drafts:
        c = extract_last_code(d)
        if c:
            try:
                compile(c, "<sc>", "exec")
                # Check if at least two syntactic candidates exist; prefer first valid if tie
                return d
            except SyntaxError:
                continue
    return drafts[0]


def _tune_entropy_threshold(train_records: List[Dict[str, Any]]) -> float:
    ents = np.asarray([float(r["ent0"]) for r in train_records], dtype=np.float64)
    wrong = np.asarray([bool(r["step0_wrong"]) for r in train_records], dtype=bool)
    best_tau, best_j = 0.10, -1e9
    for tau in np.unique(np.concatenate([[0.0], ents, [1.0]])):
        trig = ents > tau
        tpr = float(np.mean(trig[wrong])) if np.any(wrong) else 0.0
        fpr = float(np.mean(trig[~wrong])) if np.any(~wrong) else 0.0
        j = tpr - fpr
        if j > best_j:
            best_j, best_tau = j, float(tau)
    return best_tau


def _run_policy_from_step0(
    policy: str,
    agent_pc: ActiveInferenceAgent,
    agent_probe: ActiveInferenceAgent,
    backend: TransformersLLMBackend,
    snap: Dict[str, Any],
    task: VerifiableTask,
    max_steps: int = 5,
    entropy_threshold: float = 0.0935,
    probe_h_mean: Optional[np.ndarray] = None,
    probe_h_count: int = 0,
) -> Dict[str, Any]:
    init_out = _restore_backend_state(backend, snap, task)
    init_toks = int(init_out.meta.get("num_tokens", 0))
    inspects = 0
    trajectory: List[str] = []

    gen_stats = {"gens": 0, "tokens": 0}
    orig_gen = backend._generate_and_measure

    def _counted_gen(*args, **kwargs) -> StepOutcome:
        res_out = orig_gen(*args, **kwargs)
        gen_stats["gens"] += 1
        gen_stats["tokens"] += int(res_out.meta.get("num_tokens", 0))
        return res_out

    backend._generate_and_measure = _counted_gen  # type: ignore[method-assign]
    try:
        if policy == "greedy":
            stop_out = backend.step(ActionType.STOP)
            solved = bool(stop_out.solved)
            trajectory.append("STOP")
        elif policy == "entropy_gated":
            if float(init_out.llm_entropy) > entropy_threshold:
                backend.step(ActionType.CHALLENGE)
                trajectory.append("CHALLENGE")
            stop_out = backend.step(ActionType.STOP)
            solved = bool(stop_out.solved)
            trajectory.append("STOP")
        elif policy == "neural_prior_only":
            solved = False
            done = False
            for step in range(max_steps):
                legal_acts = backend.legal_actions(step, max_steps)
                priors, _ = backend.compute_action_priors(legal_acts)
                act = max(legal_acts, key=lambda a: priors[a])
                out = backend.step(act)
                trajectory.append(ACTION_SPECS[act].name)
                if act == ActionType.INSPECT:
                    inspects += 1
                if out.done:
                    solved = bool(out.solved)
                    done = True
                    break
            if not done:
                stop_out = backend.step(ActionType.STOP)
                solved = bool(stop_out.solved)
                trajectory.append("STOP")
        elif policy == "self_consistency":
            drafts = [backend.current_draft]
            for _ in range(2):
                out = backend.step(ActionType.EXPLORE)
                drafts.append(out.text)
                trajectory.append("EXPLORE")
            chosen = _select_sc_candidate(task, drafts, backend.task_kind)
            solved = bool(task.grade_fn(chosen, chosen))
            trajectory.append("VOTE_STOP")
        elif policy == "self_refine":
            for _ in range(2):
                backend.step(ActionType.CHALLENGE)
                trajectory.append("CHALLENGE")
            stop_out = backend.step(ActionType.STOP)
            solved = bool(stop_out.solved)
            trajectory.append("STOP")
        elif policy == "inspect_first":
            steps = 0
            while steps < max_steps - 1:
                out_i = backend.step(ActionType.INSPECT)
                inspects += 1
                steps += 1
                trajectory.append("INSPECT")
                if out_i.verifier_signal >= 0.9:
                    break
                if steps < max_steps - 1:
                    backend.step(ActionType.CHALLENGE)
                    steps += 1
                    trajectory.append("CHALLENGE")
            stop_out = backend.step(ActionType.STOP)
            solved = bool(stop_out.solved)
            trajectory.append("STOP")
        elif policy in ("pearl_mcts_pc", "pearl_mcts_ig"):
            solved, _, traces = agent_pc.run_episode(backend, init_out, learn=False)
            for tr in traces:
                trajectory.append(ACTION_SPECS[tr.action].name)
                if tr.action == ActionType.INSPECT:
                    inspects += 1
        elif policy == "pearl_mcts_probe":
            backend._h_mean = None if probe_h_mean is None else probe_h_mean.copy()
            backend._h_count = int(probe_h_count)
            probe_init_out = copy.deepcopy(init_out)
            h_u = probe_init_out.meta.get("hidden_state")
            if probe_h_mean is not None and h_u is not None:
                h_u_arr = np.asarray(h_u, dtype=np.float64)
                h_c = h_u_arr - probe_h_mean
                probe_init_out.observation[-8:] = np.tanh(
                    backend.proj @ h_c * math.sqrt(len(h_c)) * 0.35
                )
            solved, _, traces = agent_probe.run_episode(backend, probe_init_out, learn=False)
            for tr in traces:
                trajectory.append(ACTION_SPECS[tr.action].name)
                if tr.action == ActionType.INSPECT:
                    inspects += 1
        else:
            raise ValueError(f"Unknown policy: {policy}")
    finally:
        backend._generate_and_measure = orig_gen  # type: ignore[method-assign]

    extra_gens = gen_stats["gens"]
    extra_toks = gen_stats["tokens"]
    return {
        "name": task.name,
        "is_trap": bool(task.is_trap),
        "is_code": bool("FINAL:" not in task.prompt),
        "solved": bool(solved),
        "gens": 1 + extra_gens,
        "extra_gens": extra_gens,
        "tokens": init_toks + extra_toks,
        "inspects": inspects,
        "trajectory": trajectory,
    }


# =============================================================================
# Main Benchmark Runner & Calibration Mode
# =============================================================================

def run_calibration(model_name: str, max_tokens: int, seed: int) -> None:
    self_test_tasks()
    train_tasks = build_live_train_tasks()
    math_traps = [t for t in train_tasks if t.is_trap and "FINAL:" in t.prompt][:6]
    code_traps = [t for t in train_tasks if t.is_trap and "FINAL:" not in t.prompt][:6]
    code_easy = [t for t in train_tasks if not t.is_trap and "FINAL:" not in t.prompt][:4]
    subset = math_traps + code_traps + code_easy

    backend = TransformersLLMBackend(model_name=model_name, max_new_tokens=max_tokens, seed=seed, dtype="auto")
    try:
        stats = {"math_trap": [0, 0], "code_trap": [0, 0], "code_easy": [0, 0]}
        truncs = 0
        code_extract_fails = 0
        times: List[float] = []
        prior_mass_checked = False
        for task in subset:
            is_code = "FINAL:" not in task.prompt
            bucket = ("code_trap" if task.is_trap else "code_easy") if is_code else "math_trap"
            t0 = time.perf_counter()
            out = backend.reset_episode(task.prompt, verifier_fn=task.inspect_fn, grade_fn=task.grade_fn, init_temperature=0.0, direct_step0=True)
            dt = time.perf_counter() - t0
            times.append(dt)
            has_code = (extract_last_code(backend.current_draft) is not None) if is_code else True
            if is_code and not has_code:
                code_extract_fails += 1
            if not prior_mass_checked:
                legal = backend.legal_actions(0, 5)
                priors, p_ent = backend.compute_action_priors(legal)
                top_act = max(legal, key=lambda a: priors[a])
                print(
                    f"[calib-prior] task={task.name} policy_mass={backend.last_policy_mass:.4f} "
                    f"top={ACTION_SPECS[top_act].name}({priors[top_act]:.2f}) norm_ent={p_ent:.3f}",
                    flush=True,
                )
                prior_mass_checked = True
            stop_out = backend.step(ActionType.STOP)
            solved = bool(stop_out.solved)
            trunc = bool(out.meta.get("hit_token_limit", False))
            truncs += int(trunc)
            stats[bucket][0] += int(solved)
            stats[bucket][1] += 1
            print(
                f"[calib] {task.name:<30} ({bucket:<9}) ok={str(solved):<5} "
                f"tok={out.meta.get('num_tokens', 0):>3} ext={str(has_code):<5} trunc={str(trunc):<5} {dt:5.1f}s ent={out.llm_entropy:.3f}",
                flush=True,
            )
        mean_t = float(np.mean(times))
        mt_ok, mt_n = stats["math_trap"]
        ct_ok, ct_n = stats["code_trap"]
        ce_ok, ce_n = stats["code_easy"]
        print(
            f"\nCalibration summary ({len(subset)} train tasks, max_tokens={max_tokens}):\n"
            f"  math_trap={mt_ok}/{mt_n} ({mt_ok/max(1, mt_n):.1%}, err={1 - mt_ok/max(1, mt_n):.1%})\n"
            f"  code_trap={ct_ok}/{ct_n} ({ct_ok/max(1, ct_n):.1%}, err={1 - ct_ok/max(1, ct_n):.1%})\n"
            f"  code_easy={ce_ok}/{ce_n} ({ce_ok/max(1, ce_n):.1%})\n"
            f"  code_extract_fail={code_extract_fails}/{ct_n + ce_n}, trunc={truncs}/{len(subset)} ({truncs/len(subset):.1%}), mean_gen_time={mean_t:.1f}s"
        )
    finally:
        backend.close()


def _save_json(path: str, data: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def _safe_fit_probe(X_tr: np.ndarray, y_tr: np.ndarray, l2: float = 1.0) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    if len(X_tr) < 2 or len(np.unique(y_tr)) < 2:
        return None
    return _fit_l2_logistic_probe(X_tr, y_tr, l2=l2)


def _safe_score_probe(probe: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]], X: np.ndarray) -> List[float]:
    if probe is None:
        return [0.5] * len(X)
    return _score_probe(*probe, X)


def _compute_stratum_auroc(
    records: List[Dict[str, Any]],
    probe_h_wrong: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    probe_h_trap: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    probe_s_wrong: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    probe_s_trap: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, List[Tuple[float, float]]]]:
    y_wrong = [bool(r["step0_wrong"]) for r in records]
    y_trap = [bool(r["is_trap"]) for r in records]
    X_h = np.asarray([r["h0"] for r in records], dtype=np.float64)
    X_s = np.asarray([r["sem0"] for r in records], dtype=np.float64)

    sig_wrong = {
        "recon_gated": [float(r["recon_gated"]) for r in records],
        "recon_ungated": [float(r["recon_ungated"]) for r in records],
        "gen_energy": [float(r["gene_gated"]) for r in records],
        "online_dual_rls": [float(r["online_dual_rls"]) for r in records],
        "probe_full": _safe_score_probe(probe_h_wrong, X_h),
        "probe_sem8": _safe_score_probe(probe_s_wrong, X_s),
        "llm_entropy": [float(r["ent0"]) for r in records],
        "inv_margin": [float(r["inv_margin0"]) for r in records],
    }
    sig_trap = dict(sig_wrong)
    sig_trap["probe_full"] = _safe_score_probe(probe_h_trap, X_h)
    sig_trap["probe_sem8"] = _safe_score_probe(probe_s_trap, X_s)

    au_wrong: Dict[str, Any] = {}
    au_trap: Dict[str, Any] = {}
    roc_wrong: Dict[str, List[Tuple[float, float]]] = {}
    for k, sc in sig_wrong.items():
        au, sd, lo, hi = _bootstrap_auroc(y_wrong, sc, n_boot=1000, seed=42)
        pos_v = [v for y, v in zip(y_wrong, sc) if y]
        neg_v = [v for y, v in zip(y_wrong, sc) if not y]
        au_wrong[k] = {"auroc": au, "sd": sd, "ci_lo": lo, "ci_hi": hi, "cohen_d": _cohen_d(pos_v, neg_v)}
        roc_wrong[k] = _roc_curve_points(y_wrong, sc, grid_n=41)
    for k, sc in sig_trap.items():
        au, sd, lo, hi = _bootstrap_auroc(y_trap, sc, n_boot=1000, seed=42)
        pos_v = [v for y, v in zip(y_trap, sc) if y]
        neg_v = [v for y, v in zip(y_trap, sc) if not y]
        au_trap[k] = {"auroc": au, "sd": sd, "ci_lo": lo, "ci_hi": hi, "cohen_d": _cohen_d(pos_v, neg_v)}
    return au_wrong, au_trap, roc_wrong


def run_full_benchmark(
    model_name: str,
    out_json: str,
    ckpt_path: str,
    max_steps: int = 5,
    max_tokens: int = 384,
    inspect_cost: float = 0.16,
    step_cost: float = 0.05,
    seed: int = 42,
) -> Dict[str, Any]:
    self_test_tasks()
    train_tasks = build_live_train_tasks()
    test_tasks = build_live_test_tasks()

    cache_path = out_json.replace(".json", "_cache.json")
    cache: Dict[str, Any] = {}
    if os.path.isfile(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            cache = json.load(f)

    pc_ckpt = ckpt_path + ".pc.pkl"
    ungated_ckpt = ckpt_path + ".ungated.pkl"
    probe_ckpt = ckpt_path + ".probe.pkl"

    backend = TransformersLLMBackend(model_name=model_name, max_new_tokens=max_tokens, seed=seed, dtype="auto")
    try:
        train_order = list(train_tasks)
        random.Random(seed).shuffle(train_order)

        # ---------------------------------------------------------------------
        # 1a. Training Phase (PC-only Controller + Matched Ungated Manifold)
        # ---------------------------------------------------------------------
        if os.path.isfile(pc_ckpt) and os.path.isfile(ungated_ckpt) and cache.get("train_pc_done"):
            agent_pc = ActiveInferenceAgent.load(pc_ckpt)
            with open(ungated_ckpt, "rb") as uf:
                ungated_manifold = pickle.load(uf)
            backend.sync_projection(agent_pc)
            train_step0_records = cache["train_step0_records"]
            print(f"[LiveBench] Resumed PC agent from {pc_ckpt} ({len(train_step0_records)} train records)", flush=True)
        else:
            agent_pc = ActiveInferenceAgent(
                TransformersLLMBackend.OBS_DIM, max_steps=max_steps, epistemic_mode="ig",
                inspect_cost=inspect_cost, step_cost=step_cost, seed=seed, use_hidden_probe=False,
            )
            ungated_manifold = ResonanceManifold(agent_pc.arch, len(ALL_ACTIONS), len(ALL_ACTIONS) + 1, alpha=0.04, seed=seed)
            backend.sync_projection(agent_pc)
            train_step0_records = []

            orig_step = backend.step
            for idx, task in enumerate(train_order, start=1):
                t0 = time.perf_counter()
                init_out = backend.reset_episode(
                    task.prompt, verifier_fn=task.inspect_fn, grade_fn=task.grade_fn, init_temperature=0.0, direct_step0=True,
                )
                step0_wrong = not bool(task.grade_fn(backend.current_draft, backend.current_draft))
                obs0_list = init_out.observation.tolist()
                h0_list = init_out.meta["hidden_state"].tolist()

                ep_trans: List[Tuple[np.ndarray, int, np.ndarray]] = []
                def _tracked_step(action: ActionType) -> StepOutcome:
                    res_out = orig_step(action)
                    ep_trans.append((res_out.observation.copy(), int(action), encode_action_vec(action)))
                    return res_out

                backend.step = _tracked_step  # type: ignore[method-assign]
                try:
                    solved, ret, traces = agent_pc.run_episode(backend, init_out, learn=True)
                finally:
                    backend.step = orig_step  # type: ignore[method-assign]

                ungated_manifold.set_alpha(agent_pc.pace.current_alpha)
                ungated_manifold.reset_state(reset_precision=False)
                ungated_manifold.settle(init_out.observation, advance_temporal=True)
                for obs_n, a_i, a_v in ep_trans:
                    ungated_manifold.settle(obs_n, prev_action_idx=a_i, prev_action_vec=a_v, advance_temporal=False)
                    ungated_manifold.learn(prev_action_idx=a_i, prev_action_vec=a_v, plasticity_scale=1.0)
                ungated_manifold.reset_state(reset_precision=False)

                dt = time.perf_counter() - t0
                traj = " -> ".join(ACTION_SPECS[tr.action].name for tr in traces)
                print(
                    f"[Train-PC {idx:02d}/{len(train_order)}] {task.name:<28} trap={str(task.is_trap):<5} "
                    f"s0_err={str(step0_wrong):<5} solved={str(solved):<5} ret={ret:+.2f} {dt:5.1f}s | {traj}",
                    flush=True,
                )
                train_step0_records.append({
                    "name": task.name,
                    "is_trap": bool(task.is_trap),
                    "is_code": bool("FINAL:" not in task.prompt),
                    "step0_wrong": bool(step0_wrong),
                    "obs0": obs0_list,
                    "h0": h0_list,
                    "sem0": init_out.observation[-8:].tolist(),
                    "ent0": float(init_out.llm_entropy),
                    "margin0": float(init_out.logit_margin),
                })
            backend.sync_to_agent(agent_pc)
            agent_pc.save(pc_ckpt)
            with open(ungated_ckpt, "wb") as uf:
                pickle.dump(ungated_manifold, uf)
            cache["train_pc_done"] = True
            cache["train_step0_records"] = train_step0_records
            _save_json(cache_path, cache)

        frozen_pc_h_mean = None if agent_pc.h_mean is None else agent_pc.h_mean.copy()
        frozen_pc_h_count = int(agent_pc.h_count)

        # ---------------------------------------------------------------------
        # 1b. Training Phase (Closed-Loop Online Dual-RLS Probe Controller)
        # ---------------------------------------------------------------------
        if os.path.isfile(probe_ckpt) and cache.get("train_probe_done"):
            agent_probe = ActiveInferenceAgent.load(probe_ckpt)
            print(
                f"[LiveBench] Resumed Probe agent from {probe_ckpt} "
                f"(obs={len(agent_probe.hidden_probe.y_buf)}, pos={agent_probe.hidden_probe.n_pos}, "
                f"neg={agent_probe.hidden_probe.n_neg}, ready={agent_probe.hidden_probe.ready})",
                flush=True,
            )
        else:
            agent_probe = ActiveInferenceAgent(
                TransformersLLMBackend.OBS_DIM, max_steps=max_steps, epistemic_mode="ig",
                inspect_cost=inspect_cost, step_cost=step_cost, seed=seed, use_hidden_probe=True,
            )
            backend._h_mean = None
            backend._h_count = 0
            if agent_pc.proj_matrix is not None:
                backend.proj = agent_pc.proj_matrix.copy()
            backend.sync_to_agent(agent_probe)

            for idx, task in enumerate(train_order, start=1):
                t0 = time.perf_counter()
                init_out = backend.reset_episode(
                    task.prompt, verifier_fn=task.inspect_fn, grade_fn=task.grade_fn, init_temperature=0.0, direct_step0=True,
                )
                solved, ret, traces = agent_probe.run_episode(backend, init_out, learn=True)
                dt = time.perf_counter() - t0
                traj = " -> ".join(ACTION_SPECS[tr.action].name for tr in traces)
                hp = agent_probe.hidden_probe
                print(
                    f"[Train-Pr {idx:02d}/{len(train_order)}] {task.name:<28} solved={str(solved):<5} "
                    f"ret={ret:+.2f} probe=({hp.n_pos}+/{hp.n_neg}- r={int(hp.ready)}) {dt:5.1f}s | {traj}",
                    flush=True,
                )
            backend.sync_to_agent(agent_probe)
            agent_probe.save(probe_ckpt)
            cache["train_probe_done"] = True
            _save_json(cache_path, cache)

        frozen_probe_h_mean = None if agent_probe.h_mean is None else agent_probe.h_mean.copy()
        frozen_probe_h_count = int(agent_probe.h_count)
        probe_train_stats = {
            "n_obs": len(agent_probe.hidden_probe.y_buf),
            "n_pos": int(agent_probe.hidden_probe.n_pos),
            "n_neg": int(agent_probe.hidden_probe.n_neg),
            "ready": bool(agent_probe.hidden_probe.ready),
        }

        # Restore PC projection & centering stats on backend before held-out evaluation
        backend.sync_projection(agent_pc)

        # ---------------------------------------------------------------------
        # 2. Offline Supervised Probes (Upper Bound) & Train-Tuned Entropy Threshold
        # ---------------------------------------------------------------------
        ent_tau = _tune_entropy_threshold(train_step0_records)
        X_h_tr = np.asarray([r["h0"] for r in train_step0_records], dtype=np.float64)
        X_s_tr = np.asarray([r["sem0"] for r in train_step0_records], dtype=np.float64)
        y_wrong_tr = np.asarray([1.0 if r["step0_wrong"] else 0.0 for r in train_step0_records], dtype=np.float64)
        y_trap_tr = np.asarray([1.0 if r["is_trap"] else 0.0 for r in train_step0_records], dtype=np.float64)

        probe_h_wrong = _safe_fit_probe(X_h_tr, y_wrong_tr, l2=1.0)
        probe_h_trap = _safe_fit_probe(X_h_tr, y_trap_tr, l2=1.0)
        probe_s_wrong = _safe_fit_probe(X_s_tr, y_wrong_tr, l2=1.0)
        probe_s_trap = _safe_fit_probe(X_s_tr, y_trap_tr, l2=1.0)

        # ---------------------------------------------------------------------
        # 3. Held-Out Test Evaluation (68 Completely Unseen Problems, 8 Policies)
        # ---------------------------------------------------------------------
        test_cache: Dict[str, Any] = cache.setdefault("test_episodes", {})
        test_step0_data: List[Dict[str, Any]] = []
        policy_names = [
            "greedy", "entropy_gated", "neural_prior_only",
            "self_consistency", "self_refine", "inspect_first",
            "pearl_mcts_pc", "pearl_mcts_probe",
        ]

        for idx, task in enumerate(test_tasks, start=1):
            is_code = "FINAL:" not in task.prompt
            t_entry = test_cache.get(task.name)
            if t_entry and all(p in t_entry.get("policies", {}) for p in policy_names) and "step0" in t_entry and "online_dual_rls" in t_entry["step0"]:
                test_step0_data.append(t_entry["step0"])
                continue

            backend._h_mean = None if frozen_pc_h_mean is None else frozen_pc_h_mean.copy()
            backend._h_count = frozen_pc_h_count

            t0 = time.perf_counter()
            init_out = backend.reset_episode(
                task.prompt, verifier_fn=task.inspect_fn, grade_fn=task.grade_fn, init_temperature=0.0, direct_step0=True,
            )
            snap = _capture_backend_state(backend, init_out)
            step0_wrong = not bool(task.grade_fn(backend.current_draft, backend.current_draft))
            h0_unit = init_out.meta["hidden_state"]

            if t_entry and "step0" in t_entry and "online_dual_rls" in t_entry["step0"]:
                s0_rec = t_entry["step0"]
                if bool(step0_wrong) != bool(s0_rec["step0_wrong"]):
                    print(f"  [WARN] Step-0 determinism mismatch on {task.name}: cached={s0_rec['step0_wrong']} vs new={step0_wrong}", flush=True)
            else:
                agent_pc.manifold.reset_state(reset_precision=False)
                agent_pc.manifold.settle(init_out.observation, advance_temporal=False)
                recon_gated = float(agent_pc.manifold.reconstruction_error())
                gene_gated = float(agent_pc.manifold.generative_prediction_energy())

                ungated_manifold.reset_state(reset_precision=False)
                ungated_manifold.settle(init_out.observation, advance_temporal=False)
                recon_ungated = float(ungated_manifold.reconstruction_error())

                online_pred = agent_probe.hidden_probe.predict(h0_unit)
                online_score = float(online_pred.value) if online_pred.ready else 0.0

                s0_rec = {
                    "name": task.name,
                    "is_trap": bool(task.is_trap),
                    "is_code": bool(is_code),
                    "step0_wrong": bool(step0_wrong),
                    "recon_gated": recon_gated,
                    "recon_ungated": recon_ungated,
                    "gene_gated": gene_gated,
                    "online_dual_rls": online_score,
                    "obs0": init_out.observation.tolist(),
                    "h0": h0_unit.tolist(),
                    "sem0": init_out.observation[-8:].tolist(),
                    "ent0": float(init_out.llm_entropy),
                    "inv_margin0": float(1.0 - init_out.logit_margin),
                    "tokens0": int(init_out.meta.get("num_tokens", 0)),
                    "trunc0": bool(init_out.meta.get("hit_token_limit", False)),
                }
            test_step0_data.append(s0_rec)

            pol_results: Dict[str, Any] = dict(t_entry.get("policies", {})) if t_entry else {}
            for pol in policy_names:
                if pol in pol_results:
                    continue
                pol_results[pol] = _run_policy_from_step0(
                    pol, agent_pc, agent_probe, backend, snap, task,
                    max_steps=max_steps, entropy_threshold=ent_tau,
                    probe_h_mean=frozen_probe_h_mean, probe_h_count=frozen_probe_h_count,
                )

            test_cache[task.name] = {"step0": s0_rec, "policies": pol_results}
            _save_json(cache_path, cache)
            dt = time.perf_counter() - t0
            p_str = " ".join(f"{'OK' if pol_results[p]['solved'] else 'XX'}" for p in policy_names)
            print(f"[Test {idx:02d}/{len(test_tasks)}] {task.name:<28} ({'C' if is_code else 'M'},T={int(task.is_trap)}) {dt:5.1f}s | {p_str}", flush=True)

        # ---------------------------------------------------------------------
        # 4. Aggregate Exp 6a Across Pooled (n=68), Math-Only (n=38), Code-Only (n=30)
        # ---------------------------------------------------------------------
        auroc_wrong, auroc_trap, roc_wrong = _compute_stratum_auroc(
            test_step0_data, probe_h_wrong, probe_h_trap, probe_s_wrong, probe_s_trap,
        )

        tr_math = [r for r in train_step0_records if not r.get("is_code", False)]
        te_math = [r for r in test_step0_data if not r.get("is_code", False)]
        pm_h_wrong = _safe_fit_probe(np.asarray([r["h0"] for r in tr_math], dtype=np.float64), np.asarray([1.0 if r["step0_wrong"] else 0.0 for r in tr_math], dtype=np.float64))
        pm_h_trap = _safe_fit_probe(np.asarray([r["h0"] for r in tr_math], dtype=np.float64), np.asarray([1.0 if r["is_trap"] else 0.0 for r in tr_math], dtype=np.float64))
        pm_s_wrong = _safe_fit_probe(np.asarray([r["sem0"] for r in tr_math], dtype=np.float64), np.asarray([1.0 if r["step0_wrong"] else 0.0 for r in tr_math], dtype=np.float64))
        pm_s_trap = _safe_fit_probe(np.asarray([r["sem0"] for r in tr_math], dtype=np.float64), np.asarray([1.0 if r["is_trap"] else 0.0 for r in tr_math], dtype=np.float64))
        auroc_wrong_math, auroc_trap_math, roc_wrong_math = _compute_stratum_auroc(
            te_math, pm_h_wrong, pm_h_trap, pm_s_wrong, pm_s_trap,
        )

        tr_code = [r for r in train_step0_records if r.get("is_code", False)]
        te_code = [r for r in test_step0_data if r.get("is_code", False)]
        pc_h_wrong = _safe_fit_probe(np.asarray([r["h0"] for r in tr_code], dtype=np.float64), np.asarray([1.0 if r["step0_wrong"] else 0.0 for r in tr_code], dtype=np.float64))
        pc_h_trap = _safe_fit_probe(np.asarray([r["h0"] for r in tr_code], dtype=np.float64), np.asarray([1.0 if r["is_trap"] else 0.0 for r in tr_code], dtype=np.float64))
        pc_s_wrong = _safe_fit_probe(np.asarray([r["sem0"] for r in tr_code], dtype=np.float64), np.asarray([1.0 if r["step0_wrong"] else 0.0 for r in tr_code], dtype=np.float64))
        pc_s_trap = _safe_fit_probe(np.asarray([r["sem0"] for r in tr_code], dtype=np.float64), np.asarray([1.0 if r["is_trap"] else 0.0 for r in tr_code], dtype=np.float64))
        auroc_wrong_code, auroc_trap_code, roc_wrong_code = _compute_stratum_auroc(
            te_code, pc_h_wrong, pc_h_trap, pc_s_wrong, pc_s_trap,
        )

        # ---------------------------------------------------------------------
        # 5. Aggregate Exp 6b (End-to-End Policies & Paired Significance)
        # ---------------------------------------------------------------------
        n_test = len(test_tasks)
        pol_summary: Dict[str, Dict[str, Any]] = {}
        per_prob_util: Dict[str, List[float]] = {}
        per_prob_acc: Dict[str, List[float]] = {}

        for pol in policy_names:
            rows_p = [test_cache[t.name]["policies"][pol] for t in test_tasks]
            wins = sum(1 for r in rows_p if r["solved"])
            tr_rows = [r for r in rows_p if r["is_trap"]]
            ez_rows = [r for r in rows_p if not r["is_trap"]]
            math_rows = [r for r in rows_p if not r.get("is_code", False)]
            code_rows = [r for r in rows_p if r.get("is_code", False)]
            avg_gens = float(np.mean([r["gens"] for r in rows_p]))
            avg_tokens = float(np.mean([r["tokens"] for r in rows_p]))
            avg_inspects = float(np.mean([r["inspects"] for r in rows_p]))

            utils = [
                (1.0 if r["solved"] else -1.0) - step_cost * float(r["extra_gens"]) - inspect_cost * float(r["inspects"])
                for r in rows_p
            ]
            accs = [1.0 if r["solved"] else 0.0 for r in rows_p]
            per_prob_util[pol] = utils
            per_prob_acc[pol] = accs
            pol_summary[pol] = {
                "overall": wins / float(n_test),
                "trap": sum(1 for r in tr_rows if r["solved"]) / float(max(1, len(tr_rows))),
                "easy": sum(1 for r in ez_rows if r["solved"]) / float(max(1, len(ez_rows))),
                "math_overall": sum(1 for r in math_rows if r["solved"]) / float(max(1, len(math_rows))),
                "code_overall": sum(1 for r in code_rows if r["solved"]) / float(max(1, len(code_rows))),
                "wins": wins,
                "trap_wins": sum(1 for r in tr_rows if r["solved"]),
                "easy_wins": sum(1 for r in ez_rows if r["solved"]),
                "avg_gens": avg_gens,
                "avg_tokens": avg_tokens,
                "avg_inspects": avg_inspects,
                "net_util": float(np.mean(utils)),
                "net_util_sd": float(np.std(utils, ddof=1)),
            }

        sig_vs_probe: Dict[str, Dict[str, float]] = {}
        for base_pol in ("greedy", "entropy_gated", "neural_prior_only", "self_consistency", "self_refine", "inspect_first", "pearl_mcts_pc"):
            sig_vs_probe[base_pol] = {
                "p_acc": _paired_sign_flip_p(per_prob_acc["pearl_mcts_probe"], per_prob_acc[base_pol]),
                "p_util": _paired_sign_flip_p(per_prob_util["pearl_mcts_probe"], per_prob_util[base_pol]),
                "diff_acc": pol_summary["pearl_mcts_probe"]["overall"] - pol_summary[base_pol]["overall"],
                "diff_util": pol_summary["pearl_mcts_probe"]["net_util"] - pol_summary[base_pol]["net_util"],
            }

        sig_vs_pc: Dict[str, Dict[str, float]] = {}
        for base_pol in ("greedy", "entropy_gated", "neural_prior_only", "self_consistency", "self_refine", "inspect_first"):
            sig_vs_pc[base_pol] = {
                "p_acc": _paired_sign_flip_p(per_prob_acc["pearl_mcts_pc"], per_prob_acc[base_pol]),
                "p_util": _paired_sign_flip_p(per_prob_util["pearl_mcts_pc"], per_prob_util[base_pol]),
                "diff_acc": pol_summary["pearl_mcts_pc"]["overall"] - pol_summary[base_pol]["overall"],
                "diff_util": pol_summary["pearl_mcts_pc"]["net_util"] - pol_summary[base_pol]["net_util"],
            }

        final_res = {
            "model": model_name,
            "hidden_dim": int(backend.proj.shape[1]),
            "n_train": len(train_tasks),
            "n_train_traps": sum(t.is_trap for t in train_tasks),
            "n_train_math": len(tr_math),
            "n_train_code": len(tr_code),
            "n_test": n_test,
            "n_test_traps": sum(t.is_trap for t in test_tasks),
            "n_test_easy": sum(not t.is_trap for t in test_tasks),
            "n_step0_wrong": sum(1 for r in test_step0_data if r["step0_wrong"]),
            "n_test_math": len(te_math),
            "n_test_math_wrong": sum(1 for r in te_math if r["step0_wrong"]),
            "n_test_math_traps": sum(1 for r in te_math if r["is_trap"]),
            "n_test_code": len(te_code),
            "n_test_code_wrong": sum(1 for r in te_code if r["step0_wrong"]),
            "n_test_code_traps": sum(1 for r in te_code if r["is_trap"]),
            "probe_train_stats": probe_train_stats,
            "entropy_threshold": float(ent_tau),
            "step_cost": step_cost,
            "inspect_cost": inspect_cost,
            "max_steps": max_steps,
            "max_tokens": max_tokens,
            "exp6a_auroc_wrong": auroc_wrong,
            "exp6a_auroc_trap": auroc_trap,
            "exp6a_roc_wrong": roc_wrong,
            "exp6a_auroc_wrong_math": auroc_wrong_math,
            "exp6a_auroc_trap_math": auroc_trap_math,
            "exp6a_roc_wrong_math": roc_wrong_math,
            "exp6a_auroc_wrong_code": auroc_wrong_code,
            "exp6a_auroc_trap_code": auroc_trap_code,
            "exp6a_roc_wrong_code": roc_wrong_code,
            "exp6b_policies": pol_summary,
            "exp6b_significance": sig_vs_probe,
            "exp6b_significance_pc": sig_vs_pc,
        }
        _save_json(out_json, final_res)
        print(f"\nSaved live open-weight LLM results to {out_json}", flush=True)
        return final_res
    finally:
        backend.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Open-Weight LLM Benchmark for Metacog.")
    parser.add_argument("--model", default="google/gemma-4-12B-it")
    parser.add_argument("--out-json", default="paper/hf_results.json")
    parser.add_argument("--ckpt", default="paper/hf_agent_ckpt.pkl")
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--calibrate-only", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test_tasks()
        return
    if args.calibrate_only:
        run_calibration(args.model, args.max_tokens, args.seed)
        return
    run_full_benchmark(
        model_name=args.model,
        out_json=args.out_json,
        ckpt_path=args.ckpt,
        max_steps=args.max_steps,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
