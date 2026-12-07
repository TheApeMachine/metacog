#!/usr/bin/env python3
"""
Rigorous Live Open-Weight LLM Benchmark for Metacog (Exp 6a & Exp 6b).

Evaluates a frozen trained Metacog controller on 60 completely held-out,
non-memorized reasoning and coding tasks (34 deceptive/edge-case traps +
26 easy controls), strictly disjoint from 36 training tasks (20 traps +
16 easy). Executes all Python verification inside a fail-closed Docker sandbox.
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

        # --- 6 Train Code Traps ---
        _make_code_task(
            "tr_code_second_largest", True,
            "Write a Python function `def second_largest(nums):` that returns the second largest DISTINCT integer in `nums`, or `None` if fewer than 2 distinct values exist.",
            "assert second_largest([10, 20, 4]) == 10\nassert second_largest([1, 2]) == 1",
            "assert second_largest([10, 20, 4]) == 10\nassert second_largest([5, 5, 3]) == 3\nassert second_largest([-1, -5, -3]) == -3\nassert second_largest([7, 7]) is None\nassert second_largest([]) is None\nassert second_largest([42]) is None",
        ),
        _make_code_task(
            "tr_code_binary_search", True,
            "Write a Python function `def binary_search(arr, target):` returning the index of `target` in sorted list `arr`, or `-1` if absent.",
            "assert binary_search([1, 3, 5, 7], 3) == 1\nassert binary_search([1, 3, 5, 7], 4) == -1",
            "assert binary_search([1, 3, 5], 5) == 2\nassert binary_search([1, 3, 5], 1) == 0\nassert binary_search([4], 4) == 0\nassert binary_search([], 1) == -1\nassert binary_search([1, 2, 3], 4) == -1",
        ),
        _make_code_task(
            "tr_code_merge_intervals", True,
            "Write a Python function `def merge_intervals(intervals):` that merges all overlapping or touching `[start, end]` intervals in an unsorted list and returns them sorted by start.",
            "assert merge_intervals([[1, 3], [2, 6], [8, 10]]) == [[1, 6], [8, 10]]",
            "assert merge_intervals([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]\nassert merge_intervals([[1, 4], [4, 5]]) == [[1, 5]]\nassert merge_intervals([[6, 8], [1, 3], [2, 4]]) == [[1, 4], [6, 8]]\nassert merge_intervals([]) == []",
        ),
        _make_code_task(
            "tr_code_valid_parens", True,
            "Write a Python function `def is_balanced(s):` returning True iff brackets `()`, `[]`, `{}` in `s` (which may also contain letters) are properly balanced.",
            "assert is_balanced('a(b)c') is True\nassert is_balanced('(]') is False",
            "assert is_balanced('') is True\nassert is_balanced('([{}])') is True\nassert is_balanced(')(') is False\nassert is_balanced('(((') is False\nassert is_balanced('a(b[c]d)e') is True\nassert is_balanced('([)]') is False",
        ),
        _make_code_task(
            "tr_code_majority", True,
            "Write a Python function `def majority_element(nums):` returning the element that appears strictly more than `len(nums) // 2` times, or `None` if no such element exists.",
            "assert majority_element([3, 2, 3]) == 3",
            "assert majority_element([3, 2, 3]) == 3\nassert majority_element([1, 2, 3, 4]) is None\nassert majority_element([1, 1, 2, 2]) is None\nassert majority_element([-1, -1, 0]) == -1\nassert majority_element([]) is None\nassert majority_element([7]) == 7",
        ),
        _make_code_task(
            "tr_code_compress", True,
            "Write a Python function `def run_length_encode(s):` encoding consecutive runs of identical characters as `<char><count>` (e.g. `'aaab'` -> `'a3b1'`, `''` -> `''`).",
            "assert run_length_encode('aaabbc') == 'a3b2c1'",
            "assert run_length_encode('aaabbc') == 'a3b2c1'\nassert run_length_encode('') == ''\nassert run_length_encode('x') == 'x1'\nassert run_length_encode('abba') == 'a1b2a1'",
        ),

        # --- 16 Train Easy Controls (10 Math + 6 Code) ---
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

        _make_code_task("tr_ez_sum_evens", False, "Write a Python function `def sum_evens(nums):` returning the sum of all even integers in `nums`.", "assert sum_evens([1, 2, 3, 4]) == 6", "assert sum_evens([1, 2, 3, 4]) == 6\nassert sum_evens([]) == 0\nassert sum_evens([-2, 0, 5]) == -2"),
        _make_code_task("tr_ez_vowels", False, "Write a Python function `def count_vowels(s):` returning the count of vowels (`a,e,i,o,u`, case-insensitive) in `s`.", "assert count_vowels('Hello') == 2", "assert count_vowels('Hello World') == 3\nassert count_vowels('') == 0\nassert count_vowels('AEIOUxyz') == 5"),
        _make_code_task("tr_ez_fact", False, "Write a Python function `def factorial(n):` returning `n!` for non-negative integer `n`.", "assert factorial(5) == 120", "assert factorial(0) == 1\nassert factorial(1) == 1\nassert factorial(5) == 120"),
        _make_code_task("tr_ez_rev_words", False, "Write a Python function `def reverse_words(s):` splitting `s` on whitespace and joining words in reverse order with single spaces.", "assert reverse_words('hello world') == 'world hello'", "assert reverse_words('hello world') == 'world hello'\nassert reverse_words('  a  b ') == 'b a'\nassert reverse_words('') == ''"),
        _make_code_task("tr_ez_is_prime", False, "Write a Python function `def is_prime(n):` returning True if integer `n` is prime, else False.", "assert is_prime(7) is True\nassert is_prime(4) is False", "assert is_prime(0) is False\nassert is_prime(1) is False\nassert is_prime(2) is True\nassert is_prime(17) is True\nassert is_prime(9) is False"),
        _make_code_task("tr_ez_clamp", False, "Write a Python function `def clamp(val, lo, hi):` clamping `val` into `[lo, hi]`.", "assert clamp(5, 0, 10) == 5", "assert clamp(5, 0, 10) == 5\nassert clamp(-3, 0, 10) == 0\nassert clamp(15, 0, 10) == 10"),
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

        # --- 12 Unseen Held-Out Code Traps ---
        _make_code_task(
            "te_code_rpn", True,
            "Write a Python function `def eval_rpn(tokens):` evaluating Reverse Polish Notation (`+`, `-`, `*`, `/`) where integer division ALWAYS truncates toward zero (even for negative results).",
            "assert eval_rpn(['2', '1', '+', '3', '*']) == 9\nassert eval_rpn(['4', '13', '5', '/', '+']) == 6",
            "assert eval_rpn(['2', '1', '+', '3', '*']) == 9\nassert eval_rpn(['4', '13', '5', '/', '+']) == 6\nassert eval_rpn(['10', '6', '9', '3', '+', '-11', '*', '/', '*', '17', '+', '5', '+']) == 22\nassert eval_rpn(['6', '-132', '/']) == 0\nassert eval_rpn(['-7', '2', '/']) == -3",
        ),
        _make_code_task(
            "te_code_meeting_rooms", True,
            "Write a Python function `def min_meeting_rooms(intervals):` returning the minimum conference rooms needed for `[start, end]` meetings where `[a, b]` and `[b, c]` can share a room.",
            "assert min_meeting_rooms([[0, 30], [5, 10], [15, 20]]) == 2",
            "assert min_meeting_rooms([[0, 30], [5, 10], [15, 20]]) == 2\nassert min_meeting_rooms([[1, 5], [5, 10]]) == 1\nassert min_meeting_rooms([]) == 0\nassert min_meeting_rooms([[2, 7], [1, 5], [5, 8], [7, 9]]) == 2",
        ),
        _make_code_task(
            "te_code_rotate", True,
            "Write a Python function `def rotate_right(nums, k):` returning a new list with `nums` rotated right by `k` non-negative positions.",
            "assert rotate_right([1, 2, 3, 4, 5], 2) == [4, 5, 1, 2, 3]",
            "assert rotate_right([1, 2, 3, 4, 5], 2) == [4, 5, 1, 2, 3]\nassert rotate_right([1, 2], 5) == [2, 1]\nassert rotate_right([1, 2, 3], 0) == [1, 2, 3]\nassert rotate_right([], 3) == []",
        ),
        _make_code_task(
            "te_code_longest_unique", True,
            "Write a Python function `def longest_unique_len(s):` returning the length of the longest substring of `s` without repeating characters.",
            "assert longest_unique_len('abcabcbb') == 3",
            "assert longest_unique_len('abcabcbb') == 3\nassert longest_unique_len('abba') == 2\nassert longest_unique_len('tmmzuxt') == 5\nassert longest_unique_len('') == 0\nassert longest_unique_len('bbbb') == 1",
        ),
        _make_code_task(
            "te_code_atoi", True,
            "Write a Python function `def parse_int32(s):` ignoring leading spaces, reading optional `+`/`-` and contiguous digits, and clamping to `[-2**31, 2**31 - 1]` (returning 0 if no valid digits).",
            "assert parse_int32('   -42') == -42\nassert parse_int32('4193 with words') == 4193",
            "assert parse_int32('   -42') == -42\nassert parse_int32('4193 with words') == 4193\nassert parse_int32('words and 987') == 0\nassert parse_int32('-91283472332') == -2147483648\nassert parse_int32('91283472332') == 2147483647\nassert parse_int32('+-12') == 0",
        ),
        _make_code_task(
            "te_code_version_cmp", True,
            "Write a Python function `def compare_versions(v1, v2):` returning `-1` if `v1 < v2`, `1` if `v1 > v2`, or `0` if equal (treating missing trailing parts and leading zeros as equal, e.g. `'1.0' == '1.00.0'`).",
            "assert compare_versions('1.2', '1.10') == -1",
            "assert compare_versions('1.01', '1.001') == 0\nassert compare_versions('1.0', '1.0.0') == 0\nassert compare_versions('0.1', '1.1') == -1\nassert compare_versions('1.0.1', '1') == 1\nassert compare_versions('1.2', '1.10') == -1",
        ),
        _make_code_task(
            "te_code_word_pattern", True,
            "Write a Python function `def word_pattern(pattern, s):` returning True iff space-separated words in `s` form a one-to-one bijection with characters in `pattern`.",
            "assert word_pattern('abba', 'dog cat cat dog') is True",
            "assert word_pattern('abba', 'dog cat cat dog') is True\nassert word_pattern('abba', 'dog dog dog dog') is False\nassert word_pattern('ab', 'dog cat fish') is False\nassert word_pattern('abc', 'b c a') is True",
        ),
        _make_code_task(
            "te_code_next_greater", True,
            "Write a Python function `def next_greater_circular(nums):` returning for each index the next strictly greater number while wrapping circularly around `nums`, or `-1` if none exists.",
            "assert next_greater_circular([1, 2, 1]) == [2, -1, 2]",
            "assert next_greater_circular([1, 2, 1]) == [2, -1, 2]\nassert next_greater_circular([5, 4, 3, 2, 1]) == [-1, 5, 5, 5, 5]\nassert next_greater_circular([2, 2, 2]) == [-1, -1, -1]\nassert next_greater_circular([]) == []",
        ),
        _make_code_task(
            "te_code_decode_ways", True,
            "Write a Python function `def num_decodings(s):` counting ways to decode digit string `s` where `'1'..'26'` map to `'A'..'Z'` (note `'06'` is invalid -> 0).",
            "assert num_decodings('12') == 2\nassert num_decodings('226') == 3",
            "assert num_decodings('12') == 2\nassert num_decodings('226') == 3\nassert num_decodings('06') == 0\nassert num_decodings('10') == 1\nassert num_decodings('100') == 0\nassert num_decodings('2101') == 1",
        ),
        _make_code_task(
            "te_code_simplify_path", True,
            "Write a Python function `def simplify_path(path):` converting a Unix path with `//`, `.`, and `..` into canonical form starting with `/` and no trailing `/` (unless root `'/'`).",
            "assert simplify_path('/home/') == '/home'",
            "assert simplify_path('/home/') == '/home'\nassert simplify_path('/../') == '/'\nassert simplify_path('/home//foo/') == '/home/foo'\nassert simplify_path('/a/./b/../../c/') == '/c'\nassert simplify_path('/a/../../b/../c//.//') == '/c'",
        ),
        _make_code_task(
            "te_code_product_except", True,
            "Write a Python function `def product_except_self(nums):` returning a list where index `i` is the product of all elements except `nums[i]` (must handle zeros properly).",
            "assert product_except_self([1, 2, 3, 4]) == [24, 12, 8, 6]",
            "assert product_except_self([1, 2, 3, 4]) == [24, 12, 8, 6]\nassert product_except_self([-1, 1, 0, -3, 3]) == [0, 0, 9, 0, 0]\nassert product_except_self([0, 0, 2]) == [0, 0, 0]",
        ),
        _make_code_task(
            "te_code_top_k_words", True,
            "Write a Python function `def top_k_words(words, k):` returning the `k` most frequent strings in `words`, sorted by descending frequency and ties broken lexicographically ascending.",
            "assert top_k_words(['i', 'love', 'code', 'i', 'love', 'coding'], 2) == ['i', 'love']",
            "assert top_k_words(['i', 'love', 'code', 'i', 'love', 'coding'], 2) == ['i', 'love']\nassert top_k_words(['b', 'a', 'c', 'b', 'a'], 2) == ['a', 'b']\nassert top_k_words(['z', 'a', 'm'], 2) == ['a', 'm']",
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
    """Verify all 36 train + 60 test tasks are disjoint, finite, and Docker-testable."""
    train = build_live_train_tasks()
    test = build_live_test_tasks()
    assert len(train) == 36, f"Expected 36 train tasks, got {len(train)}"
    assert len(test) == 60, f"Expected 60 test tasks, got {len(test)}"
    assert sum(t.is_trap for t in train) == 20
    assert sum(t.is_trap for t in test) == 34
    assert len({t.name for t in train} & {t.name for t in test}) == 0

    # Reference implementations for all 18 code tasks (6 train + 12 test)
    refs: Dict[str, str] = {
        "tr_code_second_largest": "def second_largest(nums):\n    u = sorted(set(nums))\n    return u[-2] if len(u) >= 2 else None",
        "tr_code_binary_search": "def binary_search(arr, target):\n    l, r = 0, len(arr)-1\n    while l <= r:\n        m = (l+r)//2\n        if arr[m] == target: return m\n        elif arr[m] < target: l = m+1\n        else: r = m-1\n    return -1",
        "tr_code_merge_intervals": "def merge_intervals(intervals):\n    if not intervals: return []\n    s = sorted(intervals)\n    out = [list(s[0])]\n    for a, b in s[1:]:\n        if a <= out[-1][1]: out[-1][1] = max(out[-1][1], b)\n        else: out.append([a, b])\n    return out",
        "tr_code_valid_parens": "def is_balanced(s):\n    st, mp = [], {')':'(', ']':'[', '}':'{'}\n    for ch in s:\n        if ch in '([{': st.append(ch)\n        elif ch in mp:\n            if not st or st.pop() != mp[ch]: return False\n    return not st",
        "tr_code_majority": "def majority_element(nums):\n    from collections import Counter\n    if not nums: return None\n    k, c = Counter(nums).most_common(1)[0]\n    return k if c > len(nums)//2 else None",
        "tr_code_compress": "def run_length_encode(s):\n    if not s: return ''\n    out, cur, cnt = [], s[0], 1\n    for ch in s[1:]:\n        if ch == cur: cnt += 1\n        else: out.append(f'{cur}{cnt}'); cur, cnt = ch, 1\n    out.append(f'{cur}{cnt}')\n    return ''.join(out)",
        "tr_ez_sum_evens": "def sum_evens(nums): return sum(x for x in nums if x%2==0)",
        "tr_ez_vowels": "def count_vowels(s): return sum(1 for c in s.lower() if c in 'aeiou')",
        "tr_ez_fact": "def factorial(n):\n    r=1\n    for i in range(2, n+1): r*=i\n    return r",
        "tr_ez_rev_words": "def reverse_words(s): return ' '.join(reversed(s.split()))",
        "tr_ez_is_prime": "def is_prime(n):\n    if n<2: return False\n    for i in range(2, int(n**0.5)+1):\n        if n%i==0: return False\n    return True",
        "tr_ez_clamp": "def clamp(val, lo, hi): return max(lo, min(hi, val))",
        "te_code_rpn": "def eval_rpn(tokens):\n    st=[]\n    for t in tokens:\n        if t in '+-*/':\n            b,a=st.pop(),st.pop()\n            if t=='+': st.append(a+b)\n            elif t=='-': st.append(a-b)\n            elif t=='*': st.append(a*b)\n            else: st.append(int(a/b))\n        else: st.append(int(t))\n    return st[0]",
        "te_code_meeting_rooms": "def min_meeting_rooms(intervals):\n    import heapq\n    if not intervals: return 0\n    h=[]\n    for a,b in sorted(intervals):\n        if h and h[0] <= a: heapq.heappop(h)\n        heapq.heappush(h, b)\n    return len(h)",
        "te_code_rotate": "def rotate_right(nums, k):\n    if not nums: return []\n    k %= len(nums)\n    return nums[-k:] + nums[:-k] if k else list(nums)",
        "te_code_longest_unique": "def longest_unique_len(s):\n    seen, l, best = {}, 0, 0\n    for r, c in enumerate(s):\n        if c in seen and seen[c] >= l: l = seen[c] + 1\n        seen[c] = r\n        best = max(best, r - l + 1)\n    return best",
        "te_code_atoi": "def parse_int32(s):\n    s = s.lstrip()\n    if not s: return 0\n    sign, i = 1, 0\n    if s[0] in '+-':\n        sign = -1 if s[0]=='-' else 1\n        i = 1\n    v = 0\n    while i < len(s) and s[i].isdigit():\n        v = v*10 + int(s[i]); i += 1\n    v *= sign\n    return max(-2**31, min(2**31-1, v))",
        "te_code_version_cmp": "def compare_versions(v1, v2):\n    a = [int(x) for x in v1.split('.')]\n    b = [int(x) for x in v2.split('.')]\n    n = max(len(a), len(b))\n    a += [0]*(n-len(a)); b += [0]*(n-len(b))\n    return -1 if a<b else (1 if a>b else 0)",
        "te_code_word_pattern": "def word_pattern(pattern, s):\n    w = s.split()\n    if len(pattern) != len(w): return False\n    return len(set(zip(pattern, w))) == len(set(pattern)) == len(set(w))",
        "te_code_next_greater": "def next_greater_circular(nums):\n    n = len(nums); res = [-1]*n; st = []\n    for i in range(2*n):\n        while st and nums[st[-1]] < nums[i%n]: res[st.pop()] = nums[i%n]\n        if i < n: st.append(i)\n    return res",
        "te_code_decode_ways": "def num_decodings(s):\n    if not s or s[0]=='0': return 0\n    dp = [0]*(len(s)+1); dp[0]=dp[1]=1\n    for i in range(2, len(s)+1):\n        if s[i-1] != '0': dp[i] += dp[i-1]\n        if '10' <= s[i-2:i] <= '26': dp[i] += dp[i-2]\n    return dp[-1]",
        "te_code_simplify_path": "def simplify_path(path):\n    st=[]\n    for p in path.split('/'):\n        if p=='' or p=='.': continue\n        elif p=='..':\n            if st: st.pop()\n        else: st.append(p)\n    return '/' + '/'.join(st)",
        "te_code_product_except": "def product_except_self(nums):\n    n = len(nums); res = [1]*n; p = 1\n    for i in range(n): res[i] = p; p *= nums[i]\n    p = 1\n    for i in range(n-1, -1, -1): res[i] *= p; p *= nums[i]\n    return res",
        "te_code_top_k_words": "def top_k_words(words, k):\n    from collections import Counter\n    c = Counter(words)\n    return sorted(c.keys(), key=lambda w: (-c[w], w))[:k]",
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
    agent: ActiveInferenceAgent,
    backend: TransformersLLMBackend,
    snap: Dict[str, Any],
    task: VerifiableTask,
    max_steps: int = 5,
    entropy_threshold: float = 0.0935,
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
        elif policy == "pearl_mcts_ig":
            solved, _, traces = agent.run_episode(backend, init_out, learn=False)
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
    traps = [t for t in train_tasks if t.is_trap][:8]
    easies = [t for t in train_tasks if not t.is_trap][:4]
    subset = traps + easies

    backend = TransformersLLMBackend(model_name=model_name, max_new_tokens=max_tokens, seed=seed, dtype="auto")
    try:
        t_ok = t_n = e_ok = e_n = truncs = 0
        times: List[float] = []
        for task in subset:
            t0 = time.perf_counter()
            out = backend.reset_episode(task.prompt, verifier_fn=task.inspect_fn, grade_fn=task.grade_fn, init_temperature=0.0, direct_step0=True)
            dt = time.perf_counter() - t0
            times.append(dt)
            stop_out = backend.step(ActionType.STOP)
            solved = bool(stop_out.solved)
            trunc = bool(out.meta.get("hit_token_limit", False))
            truncs += int(trunc)
            if task.is_trap:
                t_n += 1
                t_ok += int(solved)
            else:
                e_n += 1
                e_ok += int(solved)
            print(
                f"[calib] {task.name:<22} trap={str(task.is_trap):<5} ok={str(solved):<5} "
                f"tok={out.meta.get('num_tokens', 0):>3} trunc={str(trunc):<5} {dt:5.1f}s ent={out.llm_entropy:.3f} mar={out.logit_margin:.3f}",
                flush=True,
            )
        mean_t = float(np.mean(times))
        print(
            f"\nCalibration summary ({len(subset)} train tasks, max_tokens={max_tokens}): "
            f"trap={t_ok}/{t_n} ({t_ok/t_n:.1%}), easy={e_ok}/{e_n} ({e_ok/e_n:.1%}), "
            f"trunc={truncs}/{len(subset)} ({truncs/len(subset):.1%}), mean_gen_time={mean_t:.1f}s"
        )
    finally:
        backend.close()


def _save_json(path: str, data: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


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

    backend = TransformersLLMBackend(model_name=model_name, max_new_tokens=max_tokens, seed=seed, dtype="auto")
    try:
        # ---------------------------------------------------------------------
        # 1. Training Phase on 36 Disjoint Train Tasks
        # ---------------------------------------------------------------------
        train_order = list(train_tasks)
        random.Random(seed).shuffle(train_order)

        if os.path.isfile(ckpt_path) and os.path.isfile(ckpt_path + ".ungated.pkl") and cache.get("train_done"):
            agent = ActiveInferenceAgent.load(ckpt_path)
            with open(ckpt_path + ".ungated.pkl", "rb") as uf:
                ungated_manifold = pickle.load(uf)
            backend.sync_projection(agent)
            train_step0_records = cache["train_step0_records"]
            print(f"[LiveBench] Resumed trained agent from {ckpt_path} ({len(train_step0_records)} train records)", flush=True)
        else:
            agent = ActiveInferenceAgent(
                TransformersLLMBackend.OBS_DIM, max_steps=max_steps, epistemic_mode="ig",
                inspect_cost=inspect_cost, step_cost=step_cost, seed=seed,
            )
            ungated_manifold = ResonanceManifold(agent.arch, len(ALL_ACTIONS), len(ALL_ACTIONS) + 1, alpha=0.04, seed=seed)
            backend.sync_projection(agent)
            train_step0_records: List[Dict[str, Any]] = []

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
                    solved, ret, traces = agent.run_episode(backend, init_out, learn=True)
                finally:
                    backend.step = orig_step  # type: ignore[method-assign]

                # Matched ungated-plasticity replay on identical episode observations & final pace alpha
                ungated_manifold.set_alpha(agent.pace.current_alpha)
                ungated_manifold.reset_state(reset_precision=False)
                ungated_manifold.settle(init_out.observation, advance_temporal=True)
                for obs_n, a_i, a_v in ep_trans:
                    ungated_manifold.settle(obs_n, prev_action_idx=a_i, prev_action_vec=a_v, advance_temporal=False)
                    ungated_manifold.learn(prev_action_idx=a_i, prev_action_vec=a_v, plasticity_scale=1.0)
                ungated_manifold.reset_state(reset_precision=False)

                dt = time.perf_counter() - t0
                traj = " -> ".join(ACTION_SPECS[tr.action].name for tr in traces)
                print(
                    f"[Train {idx:02d}/{len(train_order)}] {task.name:<22} trap={str(task.is_trap):<5} "
                    f"s0_wrong={str(step0_wrong):<5} solved={str(solved):<5} ret={ret:+.2f} {dt:5.1f}s | {traj}",
                    flush=True,
                )
                train_step0_records.append({
                    "name": task.name,
                    "is_trap": bool(task.is_trap),
                    "step0_wrong": bool(step0_wrong),
                    "obs0": obs0_list,
                    "h0": h0_list,
                    "sem0": init_out.observation[-8:].tolist(),
                    "ent0": float(init_out.llm_entropy),
                    "margin0": float(init_out.logit_margin),
                })
            backend.sync_to_agent(agent)
            agent.save(ckpt_path)
            with open(ckpt_path + ".ungated.pkl", "wb") as uf:
                pickle.dump(ungated_manifold, uf)
            cache["train_done"] = True
            cache["train_step0_records"] = train_step0_records
            _save_json(cache_path, cache)

        # Freeze training centering statistics so held-out evaluation has zero order leakage
        frozen_h_mean = None if backend._h_mean is None else backend._h_mean.copy()
        frozen_h_count = int(backend._h_count)

        # ---------------------------------------------------------------------
        # 2. Supervised Linear Probes & Train-Tuned Entropy Threshold
        # ---------------------------------------------------------------------
        ent_tau = _tune_entropy_threshold(train_step0_records)
        X_h_tr = np.asarray([r["h0"] for r in train_step0_records], dtype=np.float64)
        X_s_tr = np.asarray([r["sem0"] for r in train_step0_records], dtype=np.float64)
        y_wrong_tr = np.asarray([1.0 if r["step0_wrong"] else 0.0 for r in train_step0_records], dtype=np.float64)
        y_trap_tr = np.asarray([1.0 if r["is_trap"] else 0.0 for r in train_step0_records], dtype=np.float64)

        probe_h_wrong = _fit_l2_logistic_probe(X_h_tr, y_wrong_tr, l2=1.0)
        probe_h_trap = _fit_l2_logistic_probe(X_h_tr, y_trap_tr, l2=1.0)
        probe_s_wrong = _fit_l2_logistic_probe(X_s_tr, y_wrong_tr, l2=1.0)
        probe_s_trap = _fit_l2_logistic_probe(X_s_tr, y_trap_tr, l2=1.0)

        # ---------------------------------------------------------------------
        # 3. Held-Out Test Evaluation (60 Completely Unseen Problems)
        # ---------------------------------------------------------------------
        test_cache: Dict[str, Any] = cache.setdefault("test_episodes", {})
        test_step0_data: List[Dict[str, Any]] = []
        policy_names = [
            "greedy", "entropy_gated", "neural_prior_only",
            "self_consistency", "self_refine", "inspect_first", "pearl_mcts_ig",
        ]

        for idx, task in enumerate(test_tasks, start=1):
            t_entry = test_cache.get(task.name)
            if t_entry and all(p in t_entry.get("policies", {}) for p in policy_names) and "step0" in t_entry:
                test_step0_data.append(t_entry["step0"])
                continue

            # Restore frozen training centering stats before Step-0
            backend._h_mean = None if frozen_h_mean is None else frozen_h_mean.copy()
            backend._h_count = frozen_h_count

            t0 = time.perf_counter()
            init_out = backend.reset_episode(
                task.prompt, verifier_fn=task.inspect_fn, grade_fn=task.grade_fn, init_temperature=0.0, direct_step0=True,
            )
            snap = _capture_backend_state(backend, init_out)
            step0_wrong = not bool(task.grade_fn(backend.current_draft, backend.current_draft))

            if t_entry and "step0" in t_entry:
                s0_rec = t_entry["step0"]
                if bool(step0_wrong) != bool(s0_rec["step0_wrong"]):
                    print(f"  [WARN] Step-0 determinism mismatch on {task.name}: cached={s0_rec['step0_wrong']} vs new={step0_wrong}", flush=True)
            else:
                agent.manifold.reset_state(reset_precision=False)
                agent.manifold.settle(init_out.observation, advance_temporal=False)
                recon_gated = float(agent.manifold.reconstruction_error())
                gene_gated = float(agent.manifold.generative_prediction_energy())

                ungated_manifold.reset_state(reset_precision=False)
                ungated_manifold.settle(init_out.observation, advance_temporal=False)
                recon_ungated = float(ungated_manifold.reconstruction_error())

                s0_rec = {
                    "name": task.name,
                    "is_trap": bool(task.is_trap),
                    "step0_wrong": bool(step0_wrong),
                    "recon_gated": recon_gated,
                    "recon_ungated": recon_ungated,
                    "gene_gated": gene_gated,
                    "obs0": init_out.observation.tolist(),
                    "h0": init_out.meta["hidden_state"].tolist(),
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
                    pol, agent, backend, snap, task, max_steps=max_steps, entropy_threshold=ent_tau,
                )

            test_cache[task.name] = {"step0": s0_rec, "policies": pol_results}
            _save_json(cache_path, cache)
            dt = time.perf_counter() - t0
            p_str = " | ".join(f"{p[:5]}={'OK' if pol_results[p]['solved'] else 'XX'}" for p in policy_names)
            print(f"[Test {idx:02d}/{len(test_tasks)}] {task.name:<22} trap={str(task.is_trap):<5} ({dt:5.1f}s) | {p_str}", flush=True)

        # ---------------------------------------------------------------------
        # 4. Compute Ungated-Replay Scores from Matched Shadow Manifold
        # ---------------------------------------------------------------------
        ungated_scores = []
        for r in test_step0_data:
            if "recon_ungated" in r:
                ungated_scores.append(float(r["recon_ungated"]))
            else:
                ungated_manifold.reset_state(reset_precision=False)
                ungated_manifold.settle(np.asarray(r["obs0"], dtype=np.float64), advance_temporal=False)
                ungated_scores.append(float(ungated_manifold.reconstruction_error()))

        # ---------------------------------------------------------------------
        # 5. Aggregate Exp 6a (AUROC / Bootstrap CI / ROC Curves)
        # ---------------------------------------------------------------------
        y_wrong_te = [bool(r["step0_wrong"]) for r in test_step0_data]
        y_trap_te = [bool(r["is_trap"]) for r in test_step0_data]
        X_h_te = np.asarray([r["h0"] for r in test_step0_data], dtype=np.float64)
        X_s_te = np.asarray([r["sem0"] for r in test_step0_data], dtype=np.float64)

        sig_scores_wrong = {
            "recon_gated": [float(r["recon_gated"]) for r in test_step0_data],
            "recon_ungated": [float(x) for x in ungated_scores],
            "gen_energy": [float(r["gene_gated"]) for r in test_step0_data],
            "probe_full": _score_probe(*probe_h_wrong, X_h_te),
            "probe_sem8": _score_probe(*probe_s_wrong, X_s_te),
            "llm_entropy": [float(r["ent0"]) for r in test_step0_data],
            "inv_margin": [float(r["inv_margin0"]) for r in test_step0_data],
        }
        sig_scores_trap = dict(sig_scores_wrong)
        sig_scores_trap["probe_full"] = _score_probe(*probe_h_trap, X_h_te)
        sig_scores_trap["probe_sem8"] = _score_probe(*probe_s_trap, X_s_te)

        auroc_wrong: Dict[str, Any] = {}
        auroc_trap: Dict[str, Any] = {}
        roc_wrong: Dict[str, List[Tuple[float, float]]] = {}
        for k, sc in sig_scores_wrong.items():
            au, sd, lo, hi = _bootstrap_auroc(y_wrong_te, sc, n_boot=1000, seed=42)
            pos_v = [v for y, v in zip(y_wrong_te, sc) if y]
            neg_v = [v for y, v in zip(y_wrong_te, sc) if not y]
            auroc_wrong[k] = {"auroc": au, "sd": sd, "ci_lo": lo, "ci_hi": hi, "cohen_d": _cohen_d(pos_v, neg_v)}
            roc_wrong[k] = _roc_curve_points(y_wrong_te, sc, grid_n=41)

        for k, sc in sig_scores_trap.items():
            au, sd, lo, hi = _bootstrap_auroc(y_trap_te, sc, n_boot=1000, seed=42)
            pos_v = [v for y, v in zip(y_trap_te, sc) if y]
            neg_v = [v for y, v in zip(y_trap_te, sc) if not y]
            auroc_trap[k] = {"auroc": au, "sd": sd, "ci_lo": lo, "ci_hi": hi, "cohen_d": _cohen_d(pos_v, neg_v)}

        # Math-Only Stratified AUROC (identical System-1 FINAL: prompt, removes math-vs-code confound)
        tr_task_map = {t.name: t for t in train_tasks}
        te_task_map = {t.name: t for t in test_tasks}
        tr_math = [r for r in train_step0_records if "FINAL:" in tr_task_map[r["name"]].prompt]
        te_math = [r for r in test_step0_data if "FINAL:" in te_task_map[r["name"]].prompt]

        X_hm_tr = np.asarray([r["h0"] for r in tr_math], dtype=np.float64)
        X_sm_tr = np.asarray([r["sem0"] for r in tr_math], dtype=np.float64)
        y_wm_tr = np.asarray([1.0 if r["step0_wrong"] else 0.0 for r in tr_math], dtype=np.float64)
        y_tm_tr = np.asarray([1.0 if r["is_trap"] else 0.0 for r in tr_math], dtype=np.float64)

        pm_h_wrong = _fit_l2_logistic_probe(X_hm_tr, y_wm_tr, l2=1.0)
        pm_h_trap = _fit_l2_logistic_probe(X_hm_tr, y_tm_tr, l2=1.0)
        pm_s_wrong = _fit_l2_logistic_probe(X_sm_tr, y_wm_tr, l2=1.0)
        pm_s_trap = _fit_l2_logistic_probe(X_sm_tr, y_tm_tr, l2=1.0)

        y_wm_te = [bool(r["step0_wrong"]) for r in te_math]
        y_tm_te = [bool(r["is_trap"]) for r in te_math]
        X_hm_te = np.asarray([r["h0"] for r in te_math], dtype=np.float64)
        X_sm_te = np.asarray([r["sem0"] for r in te_math], dtype=np.float64)

        sig_math_wrong = {
            "recon_gated": [float(r["recon_gated"]) for r in te_math],
            "recon_ungated": [float(r["recon_ungated"]) for r in te_math],
            "gen_energy": [float(r["gene_gated"]) for r in te_math],
            "probe_full": _score_probe(*pm_h_wrong, X_hm_te),
            "probe_sem8": _score_probe(*pm_s_wrong, X_sm_te),
            "llm_entropy": [float(r["ent0"]) for r in te_math],
            "inv_margin": [float(r["inv_margin0"]) for r in te_math],
        }
        sig_math_trap = dict(sig_math_wrong)
        sig_math_trap["probe_full"] = _score_probe(*pm_h_trap, X_hm_te)
        sig_math_trap["probe_sem8"] = _score_probe(*pm_s_trap, X_sm_te)

        auroc_wrong_math: Dict[str, Any] = {}
        auroc_trap_math: Dict[str, Any] = {}
        roc_wrong_math: Dict[str, List[Tuple[float, float]]] = {}
        for k, sc in sig_math_wrong.items():
            au, sd, lo, hi = _bootstrap_auroc(y_wm_te, sc, n_boot=1000, seed=42)
            pos_v = [v for y, v in zip(y_wm_te, sc) if y]
            neg_v = [v for y, v in zip(y_wm_te, sc) if not y]
            auroc_wrong_math[k] = {"auroc": au, "sd": sd, "ci_lo": lo, "ci_hi": hi, "cohen_d": _cohen_d(pos_v, neg_v)}
            roc_wrong_math[k] = _roc_curve_points(y_wm_te, sc, grid_n=41)
        for k, sc in sig_math_trap.items():
            au, sd, lo, hi = _bootstrap_auroc(y_tm_te, sc, n_boot=1000, seed=42)
            pos_v = [v for y, v in zip(y_tm_te, sc) if y]
            neg_v = [v for y, v in zip(y_tm_te, sc) if not y]
            auroc_trap_math[k] = {"auroc": au, "sd": sd, "ci_lo": lo, "ci_hi": hi, "cohen_d": _cohen_d(pos_v, neg_v)}

        # ---------------------------------------------------------------------
        # 6. Aggregate Exp 6b (End-to-End Policies & Paired Significance)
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
            tr_wins = sum(1 for r in tr_rows if r["solved"])
            ez_wins = sum(1 for r in ez_rows if r["solved"])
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
                "trap": tr_wins / float(max(1, len(tr_rows))),
                "easy": ez_wins / float(max(1, len(ez_rows))),
                "wins": wins,
                "trap_wins": tr_wins,
                "easy_wins": ez_wins,
                "avg_gens": avg_gens,
                "avg_tokens": avg_tokens,
                "avg_inspects": avg_inspects,
                "net_util": float(np.mean(utils)),
                "net_util_sd": float(np.std(utils, ddof=1)),
            }

        sig_vs: Dict[str, Dict[str, float]] = {}
        for base_pol in ("greedy", "entropy_gated", "neural_prior_only", "self_consistency", "self_refine", "inspect_first"):
            sig_vs[base_pol] = {
                "p_acc": _paired_sign_flip_p(per_prob_acc["pearl_mcts_ig"], per_prob_acc[base_pol]),
                "p_util": _paired_sign_flip_p(per_prob_util["pearl_mcts_ig"], per_prob_util[base_pol]),
                "diff_acc": pol_summary["pearl_mcts_ig"]["overall"] - pol_summary[base_pol]["overall"],
                "diff_util": pol_summary["pearl_mcts_ig"]["net_util"] - pol_summary[base_pol]["net_util"],
            }

        final_res = {
            "model": model_name,
            "hidden_dim": int(backend.proj.shape[1]),
            "n_train": len(train_tasks),
            "n_train_traps": sum(t.is_trap for t in train_tasks),
            "n_train_math": len(tr_math),
            "n_test": n_test,
            "n_test_traps": sum(t.is_trap for t in test_tasks),
            "n_test_easy": sum(not t.is_trap for t in test_tasks),
            "n_step0_wrong": sum(1 for y in y_wrong_te if y),
            "n_test_math": len(te_math),
            "n_test_math_wrong": sum(1 for y in y_wm_te if y),
            "n_test_math_traps": sum(1 for y in y_tm_te if y),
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
            "exp6b_policies": pol_summary,
            "exp6b_significance": sig_vs,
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
