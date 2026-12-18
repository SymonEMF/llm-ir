from __future__ import annotations
from eval.lir3_support import LIR3_SYSTEM_PROMPT, eval_lir3, make_lir3_user_prompt

import argparse
import ast
from collections import Counter
import contextlib
from dataclasses import dataclass, field
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_ir import (
    IRMap,
    IRParseError,
    IRRuntimeError,
    IRValue,
    Interpreter,
    StructVal,
    SumVal,
    make_buffered_ext,
    none,
    ok,
    parse,
    some,
    verify,
)


# =============================================================================
# 1. Spezifikation für den LLM-Prompt (kompakt & eindeutig)
# =============================================================================

LIR_SYSTEM_PROMPT = """\
You emit ONLY valid llm-ir-v0.2 code. No prose, no comments, no markdown fences.

Core syntax:
- Types: u (unit), i (int64), f (float64), b (bool), s (string), [T], {K:V} (K in i|s|b), opt<T>, res<T E>, fn(T1 T2 -> R), tN.
- Declarations (before all functions):
  T tN { T0 T1 ... }
  E tN { 0:(...) 1:(...) }  (tags contiguous starting at 0)
- Functions (entry function MUST be f0; helper functions f1, f2, ...):
  F f0 (a0:T0 a1:T1) -> R {
  b0:
  r0 = <expr>
  <terminator>
  }
- Rules:
  - NO indentation, NO comments, NO blank lines inside functions, single newline between lines.
  - Entry block b0 MUST NOT have block parameters. Every block must be reachable from b0.
  - Strict SSA: every register rN is defined AT MOST ONCE per function (block param OR instr LHS) and must dominate every use.
  - Disjoint IDs: tN (types), fN (funcs), bN (blocks), aN (func args), rN (registers).
  - Non-empty block params: b1(r2:i r3:i):   Jump with args: jmp b1(r0 1)
- Expressions (9 forms):
  1. bin-op val val      (+i -i *i /i %i +f -f *f /f ==i !=i <i <=i >i >=i ==f !=f <f <=f >f >=f ==s !=s ==b !=b && ||)
  2. un-op val           (negi negf not)
  3. cast T val          (allowed: i<->f, i<->b, i->s, f->s, b->s)
  4. call callee(args)   (space-separated args, no commas)
  5. std.name(args)
  6. ext ns.name(args)
  7. new ctor(args)      (tN | tN.tag | opt<T>.0 | opt<T>.1 | res<T E>.0 | res<T E>.1 | [T] | {K:V})
  8. get val.uint        (struct field access)
  9. val                 (rN | aN | fN | int | float | true/false | "str" | () | [v1 v2] | {k:v})
  Note: empty list/map literals [] and {} are illegal; use new [T]() and new {K:V}().
  Note: /i and %i truncate toward zero. Float literals need a decimal point (e.g. 0.5, 10.0).
- Terminators:
  ret val
  jmp bN | jmp bN(args)
  br bool_val bTrue bFalse   (args optional per target)
  match sum_val { 0:bA 1:bB } (no parens unpacks variant payload into target block params; exhaustive or _:bX last)
- Built-in sums:
  opt<T>: 0=() (None), 1=(T) (Some)
  res<T E>: 0=(T) (Ok), 1=(E) (Err)
- std.* catalog:
  len([T]|{K:V}|s)->i
  list_get([T] i)->opt<T>, list_push([T] T)->[T], list_slice([T] i i)->[T]
  map_get({K:V} K)->opt<V>, map_set({K:V} K V)->{K:V}, map_del({K:V} K)->{K:V}, map_keys({K:V})->[K]
  map(fn(A->B) [A])->[B], fil(fn(A->b) [A])->[A], red(fn(Acc A->Acc) [A] Acc)->Acc
  str_cat(s s)->s, str_split(s s)->[s], str_slice(s i i)->s, str_cmp(s s)->i
  parse_int(s)->res<i s>, parse_float(s)->res<f s>
  band(i i)->i, bor(i i)->i, bxor(i i)->i, shl(i i)->i, shr(i i)->i
- ext registry:
  io.print(s)->u, io.eprint(s)->u
"""

PY_SYSTEM_PROMPT = """\
You emit ONLY valid Python 3 code implementing the requested function (standard library imports allowed).
No prose, no explanations, no markdown fences, no example calls or prints outside the function.
"""


# =============================================================================
# 2. Aufgaben & Vergleichslogik
# =============================================================================

Checker = Callable[[Any, list[str], list[str]], tuple[bool, str]]


@dataclass(frozen=True)
class TestCase:
    label: str
    ir_args: tuple[IRValue, ...]
    py_args: tuple[Any, ...]
    check_ir: Checker
    check_py: Checker


@dataclass(frozen=True)
class Task:
    id: str
    description: str
    ir_signature: str
    py_signature: str
    ir_entry: str
    py_entry: str
    tests: list[TestCase]
    ref_ir: str
    ref_py: str
    extra_ir_spec: str = ""


def _exact_eq(actual: Any, expected: Any) -> bool:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(actual) is type(expected) and actual == expected
    if isinstance(expected, float):
        return isinstance(actual, (int, float)) and math.isclose(
            float(actual), expected, rel_tol=1e-6, abs_tol=1e-6
        )
    if isinstance(expected, (tuple, list)) and isinstance(actual, (tuple, list)):
        return len(actual) == len(expected) and all(
            _exact_eq(a, b) for a, b in zip(actual, expected)
        )
    return actual == expected


def _mk_eq_checker(expected: Any) -> Checker:
    def _check(actual: Any, stdout: list[str], stderr: list[str]) -> tuple[bool, str]:
        if _exact_eq(actual, expected):
            return True, ""
        return False, f"Erwartet {expected!r}, erhalten {actual!r}"
    return _check


def _check_ir_res_err(actual: Any, stdout: list[str], stderr: list[str]) -> tuple[bool, str]:
    if isinstance(actual, SumVal) and actual.type_name == "res" and actual.tag == 1:
        if len(actual.fields) == 1 and isinstance(actual.fields[0], str) and actual.fields[0]:
            return True, ""
    return False, f"Erwartet res.1(<non-empty str>), erhalten {actual!r}"


def _check_py_res_err(actual: Any, stdout: list[str], stderr: list[str]) -> tuple[bool, str]:
    if (
        isinstance(actual, tuple)
        and len(actual) == 2
        and actual[0] == "err"
        and isinstance(actual[1], str)
        and actual[1]
    ):
        return True, ""
    return False, f"Erwartet ('err', <non-empty str>), erhalten {actual!r}"


def _mk_io_checker(expected_ret: int, expected_stdout: list[str], expected_stderr_len: int) -> Checker:
    def _check(actual: Any, stdout: list[str], stderr: list[str]) -> tuple[bool, str]:
        if not _exact_eq(actual, expected_ret):
            return False, f"Rückgabewert erwartet {expected_ret!r}, erhalten {actual!r}"
        if stdout != expected_stdout:
            return False, f"stdout erwartet {expected_stdout!r}, erhalten {stdout!r}"
        if len(stderr) != expected_stderr_len:
            return False, f"stderr-Anzahl erwartet {expected_stderr_len}, erhalten {len(stderr)} ({stderr!r})"
        return True, ""
    return _check


def build_tasks() -> list[Task]:
    return [
        Task(
            id="t01_clamp_int",
            description="Begrenzt x auf das geschlossene Intervall [lo, hi] (annahme: lo <= hi).",
            ir_signature="F f0 (a0:i a1:i a2:i) -> i  (a0=x, a1=lo, a2=hi)",
            py_signature="def clamp_int(x: int, lo: int, hi: int) -> int",
            ir_entry="f0",
            py_entry="clamp_int",
            tests=[
                TestCase("inside", (5, 0, 10), (5, 0, 10), _mk_eq_checker(5), _mk_eq_checker(5)),
                TestCase("below", (-3, 0, 10), (-3, 0, 10), _mk_eq_checker(0), _mk_eq_checker(0)),
                TestCase("above", (15, 0, 10), (15, 0, 10), _mk_eq_checker(10), _mk_eq_checker(10)),
                TestCase("low_edge", (0, 0, 10), (0, 0, 10), _mk_eq_checker(0), _mk_eq_checker(0)),
                TestCase("high_edge", (10, 0, 10), (10, 0, 10), _mk_eq_checker(10), _mk_eq_checker(10)),
            ],
            ref_ir="""\
F f0 (a0:i a1:i a2:i) -> i {
b0:
r0 = <i a0 a1
br r0 b1 b2
b1:
ret a1
b2:
r1 = >i a0 a2
br r1 b3 b4
b3:
ret a2
b4:
ret a0
}""",
            ref_py="""\
def clamp_int(x: int, lo: int, hi: int) -> int:
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x""",
        ),
        Task(
            id="t02_factorial",
            description="Berechnet iterativ n!. Für n <= 1 wird 1 zurückgegeben.",
            ir_signature="F f0 (a0:i) -> i",
            py_signature="def factorial(n: int) -> int",
            ir_entry="f0",
            py_entry="factorial",
            tests=[
                TestCase("zero", (0,), (0,), _mk_eq_checker(1), _mk_eq_checker(1)),
                TestCase("one", (1,), (1,), _mk_eq_checker(1), _mk_eq_checker(1)),
                TestCase("five", (5,), (5,), _mk_eq_checker(120), _mk_eq_checker(120)),
                TestCase("six", (6,), (6,), _mk_eq_checker(720), _mk_eq_checker(720)),
                TestCase("neg", (-2,), (-2,), _mk_eq_checker(1), _mk_eq_checker(1)),
            ],
            ref_ir="""\
F f0 (a0:i) -> i {
b0:
jmp b1(a0 1)
b1(r0:i r1:i):
r2 = <=i r0 1
br r2 b2 b3
b2:
ret r1
b3:
r3 = *i r1 r0
r4 = -i r0 1
jmp b1(r4 r3)
}""",
            ref_py="""\
def factorial(n: int) -> int:
    acc = 1
    while n > 1:
        acc *= n
        n -= 1
    return acc""",
        ),
        Task(
            id="t03_sum_even_squares",
            description="Filtert alle geraden Ganzzahlen aus der Liste, quadriert sie und gibt die Summe zurück.",
            ir_signature="F f0 (a0:[i]) -> i",
            py_signature="def sum_even_squares(nums: list[int]) -> int",
            ir_entry="f0",
            py_entry="sum_even_squares",
            tests=[
                TestCase("empty", ((),), ([],), _mk_eq_checker(0), _mk_eq_checker(0)),
                TestCase("mixed", ((1, 2, 3, 4),), ([1, 2, 3, 4],), _mk_eq_checker(20), _mk_eq_checker(20)),
                TestCase("neg_zero", ((-4, -3, 0, 5),), ([-4, -3, 0, 5],), _mk_eq_checker(16), _mk_eq_checker(16)),
                TestCase("all_odd", ((1, 3, 5),), ([1, 3, 5],), _mk_eq_checker(0), _mk_eq_checker(0)),
            ],
            ref_ir="""\
F f0 (a0:[i]) -> i {
b0:
r0 = std.fil(f1 a0)
r1 = std.map(f2 r0)
r2 = std.red(f3 r1 0)
ret r2
}
F f1 (a0:i) -> b {
b0:
r0 = %i a0 2
r1 = ==i r0 0
ret r1
}
F f2 (a0:i) -> i {
b0:
r0 = *i a0 a0
ret r0
}
F f3 (a0:i a1:i) -> i {
b0:
r0 = +i a0 a1
ret r0
}""",
            ref_py="""\
def sum_even_squares(nums: list[int]) -> int:
    return sum(x * x for x in nums if x % 2 == 0)""",
        ),
        Task(
            id="t04_safe_div",
            description=(
                "Teilt a durch b mit Rundung gegen Null. "
                "Bei b == 0 Fehler 'div_by_zero' zurückgeben (Python: ('err', 'div_by_zero') bzw. ('ok', q))."
            ),
            ir_signature="F f0 (a0:i a1:i) -> res<i s>",
            py_signature="def safe_div(a: int, b: int) -> tuple[str, int | str]",
            ir_entry="f0",
            py_entry="safe_div",
            tests=[
                TestCase("pos", (10, 2), (10, 2), _mk_eq_checker(ok(5)), _mk_eq_checker(("ok", 5))),
                TestCase("neg_trunc", (-7, 2), (-7, 2), _mk_eq_checker(ok(-3)), _mk_eq_checker(("ok", -3))),
                TestCase("zero_num", (0, 5), (0, 5), _mk_eq_checker(ok(0)), _mk_eq_checker(("ok", 0))),
                TestCase("div_zero", (5, 0), (5, 0), _mk_eq_checker(SumVal("res", 1, ("div_by_zero",))), _mk_eq_checker(("err", "div_by_zero"))),
            ],
            ref_ir="""\
F f0 (a0:i a1:i) -> res<i s> {
b0:
r0 = ==i a1 0
br r0 b1 b2
b1:
r1 = new res<i s>.1("div_by_zero")
ret r1
b2:
r2 = /i a0 a1
r3 = new res<i s>.0(r2)
ret r3
}""",
            ref_py="""\
def safe_div(a: int, b: int) -> tuple[str, int | str]:
    if b == 0:
        return ("err", "div_by_zero")
    return ("ok", int(a / b))""",
        ),
        Task(
            id="t05_list_max",
            description="Gibt das Maximum einer Ganzzahlliste zurück (leer -> opt.0 / Python: None).",
            ir_signature="F f0 (a0:[i]) -> opt<i>",
            py_signature="def list_max(nums: list[int]) -> int | None",
            ir_entry="f0",
            py_entry="list_max",
            tests=[
                TestCase("empty", ((),), ([],), _mk_eq_checker(none()), _mk_eq_checker(None)),
                TestCase("single", ((42,),), ([42],), _mk_eq_checker(some(42)), _mk_eq_checker(42)),
                TestCase("all_neg", ((-10, -3, -25),), ([-10, -3, -25],), _mk_eq_checker(some(-3)), _mk_eq_checker(-3)),
                TestCase("mixed", ((3, 9, 2, 9, 1),), ([3, 9, 2, 9, 1],), _mk_eq_checker(some(9)), _mk_eq_checker(9)),
            ],
            ref_ir="""\
F f0 (a0:[i]) -> opt<i> {
b0:
r0 = std.list_get(a0 0)
match r0 { 0:b1 1:b2 }
b1:
r1 = new opt<i>.0()
ret r1
b2(r2:i):
r3 = std.len(a0)
jmp b3(1 r2)
b3(r4:i r5:i):
r6 = <i r4 r3
br r6 b4 b5
b4:
r7 = std.list_get(a0 r4)
match r7 { 0:b6 1:b7 }
b6:
jmp b3(r3 r5)
b7(r8:i):
r9 = >i r8 r5
br r9 b8 b9
b8:
jmp b10(r8)
b9:
jmp b10(r5)
b10(r10:i):
r11 = +i r4 1
jmp b3(r11 r10)
b5:
r12 = new opt<i>.1(r5)
ret r12
}""",
            ref_py="""\
def list_max(nums: list[int]) -> int | None:
    if not nums:
        return None
    best = nums[0]
    for x in nums[1:]:
        if x > best:
            best = x
    return best""",
        ),
        Task(
            id="t06_parse_sum_csv",
            description=(
                "Zerlegt einen kommagetrennten String in Ganzzahlen und summiert sie. "
                "Leerer String -> Ok(0). Bei ungültiger Zahl Fehler zurückgeben "
                "(Python: ('ok', sum) bzw. ('err', msg))."
            ),
            ir_signature="F f0 (a0:s) -> res<i s>",
            py_signature="def parse_sum_csv(text: str) -> tuple[str, int | str]",
            ir_entry="f0",
            py_entry="parse_sum_csv",
            tests=[
                TestCase("empty", ("",), ("",), _mk_eq_checker(ok(0)), _mk_eq_checker(("ok", 0))),
                TestCase("simple", ("1,2,3",), ("1,2,3",), _mk_eq_checker(ok(6)), _mk_eq_checker(("ok", 6))),
                TestCase("signed", ("-4,10,6",), ("-4,10,6",), _mk_eq_checker(ok(12)), _mk_eq_checker(("ok", 12))),
                TestCase("single", ("42",), ("42",), _mk_eq_checker(ok(42)), _mk_eq_checker(("ok", 42))),
                TestCase("bad", ("1,x,3",), ("1,x,3",), _check_ir_res_err, _check_py_res_err),
            ],
            ref_ir="""\
F f0 (a0:s) -> res<i s> {
b0:
r0 = ==s a0 ""
br r0 b1 b2
b1:
r1 = new res<i s>.0(0)
ret r1
b2:
r2 = std.str_split(a0 ",")
r3 = std.len(r2)
jmp b3(0 0)
b3(r4:i r5:i):
r6 = <i r4 r3
br r6 b4 b5
b4:
r7 = std.list_get(r2 r4)
match r7 { 0:b6 1:b7 }
b6:
jmp b3(r3 r5)
b7(r8:s):
r9 = std.parse_int(r8)
match r9 { 0:b8 1:b9 }
b8(r10:i):
r11 = +i r5 r10
r12 = +i r4 1
jmp b3(r12 r11)
b9(r13:s):
r14 = new res<i s>.1(r13)
ret r14
b5:
r15 = new res<i s>.0(r5)
ret r15
}""",
            ref_py="""\
def parse_sum_csv(text: str) -> tuple[str, int | str]:
    if text == "":
        return ("ok", 0)
    total = 0
    for part in text.split(","):
        if "_" in part:
            return ("err", f"invalid int: {part!r}")
        try:
            total += int(part)
        except ValueError:
            return ("err", f"invalid int: {part!r}")
    return ("ok", total)""",
        ),
        Task(
            id="t07_word_freq",
            description="Zählt die Häufigkeit jedes Strings in der Liste und gibt eine Map Wort -> Anzahl zurück.",
            ir_signature="F f0 (a0:[s]) -> {s:i}",
            py_signature="def word_freq(words: list[str]) -> dict[str, int]",
            ir_entry="f0",
            py_entry="word_freq",
            tests=[
                TestCase(
                    "empty",
                    ((),),
                    ([],),
                    _mk_eq_checker(IRMap.empty()),
                    _mk_eq_checker({}),
                ),
                TestCase(
                    "multi",
                    (("a", "b", "a", "c", "a", "b"),),
                    (["a", "b", "a", "c", "a", "b"],),
                    _mk_eq_checker(IRMap.from_pairs([("a", 3), ("b", 2), ("c", 1)])),
                    _mk_eq_checker({"a": 3, "b": 2, "c": 1}),
                ),
                TestCase(
                    "single",
                    (("x",),),
                    (["x"],),
                    _mk_eq_checker(IRMap.from_pairs([("x", 1)])),
                    _mk_eq_checker({"x": 1}),
                ),
            ],
            ref_ir="""\
F f0 (a0:[s]) -> {s:i} {
b0:
r0 = std.len(a0)
r1 = new {s:i}()
jmp b1(0 r1)
b1(r2:i r3:{s:i}):
r4 = <i r2 r0
br r4 b2 b3
b2:
r5 = std.list_get(a0 r2)
match r5 { 0:b4 1:b5 }
b4:
jmp b1(r0 r3)
b5(r6:s):
r7 = std.map_get(r3 r6)
match r7 { 0:b6 1:b7 }
b6:
r8 = std.map_set(r3 r6 1)
jmp b8(r8)
b7(r9:i):
r10 = +i r9 1
r11 = std.map_set(r3 r6 r10)
jmp b8(r11)
b8(r12:{s:i}):
r13 = +i r2 1
jmp b1(r13 r12)
b3:
ret r3
}""",
            ref_py="""\
def word_freq(words: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for w in words:
        counts[w] = counts.get(w, 0) + 1
    return counts""",
        ),
        Task(
            id="t08_struct_area",
            description=(
                "Berechnet die Fläche einer Form (pi = 3.14159265): "
                "Kreis(r) -> pi*r*r, Rechteck(w, h) -> w*h, Dreieck(b, h) -> 0.5*b*h."
            ),
            ir_signature="F f0 (a0:t1) -> f",
            py_signature=(
                "def shape_area(shape: tuple[str, float | tuple[float, float]]) -> float  "
                "# ('circle', r) | ('rect', (w, h)) | ('tri', (b, h))"
            ),
            extra_ir_spec="Use EXACTLY these type declarations:\nT t0 { f f }\nE t1 { 0:(f) 1:(t0) 2:(f f) }",
            ir_entry="f0",
            py_entry="shape_area",
            tests=[
                TestCase(
                    "circle",
                    (SumVal("t1", 0, (2.0,)),),
                    (("circle", 2.0),),
                    _mk_eq_checker(3.14159265 * 4.0),
                    _mk_eq_checker(3.14159265 * 4.0),
                ),
                TestCase(
                    "rect",
                    (SumVal("t1", 1, (StructVal("t0", (3.0, 4.0)),)),),
                    (("rect", (3.0, 4.0)),),
                    _mk_eq_checker(12.0),
                    _mk_eq_checker(12.0),
                ),
                TestCase(
                    "tri",
                    (SumVal("t1", 2, (5.0, 6.0)),),
                    (("tri", (5.0, 6.0)),),
                    _mk_eq_checker(15.0),
                    _mk_eq_checker(15.0),
                ),
            ],
            ref_ir="""\
T t0 { f f }
E t1 { 0:(f) 1:(t0) 2:(f f) }
F f0 (a0:t1) -> f {
b0:
match a0 { 0:b1 1:b2 2:b3 }
b1(r0:f):
r1 = *f r0 r0
r2 = *f 3.14159265 r1
ret r2
b2(r3:t0):
r4 = get r3.0
r5 = get r3.1
r6 = *f r4 r5
ret r6
b3(r7:f r8:f):
r9 = *f r7 r8
r10 = *f 0.5 r9
ret r10
}""",
            ref_py="""\
def shape_area(shape: tuple[str, float | tuple[float, float]]) -> float:
    kind, data = shape
    if kind == "circle":
        r = data
        return 3.14159265 * r * r
    if kind == "rect":
        w, h = data
        return w * h
    b, h = data
    return 0.5 * b * h""",
        ),
        Task(
            id="t09_collatz_steps",
            description="Zählt die Collatz-Schritte bis n == 1 (gerade: n/2, ungerade: 3*n+1; für n <= 1 -> 0).",
            ir_signature="F f0 (a0:i) -> i",
            py_signature="def collatz_steps(n: int) -> int",
            ir_entry="f0",
            py_entry="collatz_steps",
            tests=[
                TestCase("one", (1,), (1,), _mk_eq_checker(0), _mk_eq_checker(0)),
                TestCase("two", (2,), (2,), _mk_eq_checker(1), _mk_eq_checker(1)),
                TestCase("six", (6,), (6,), _mk_eq_checker(8), _mk_eq_checker(8)),
                TestCase("twenty_seven", (27,), (27,), _mk_eq_checker(111), _mk_eq_checker(111)),
            ],
            ref_ir="""\
F f0 (a0:i) -> i {
b0:
jmp b1(a0 0)
b1(r0:i r1:i):
r2 = <=i r0 1
br r2 b2 b3
b2:
ret r1
b3:
r3 = %i r0 2
r4 = ==i r3 0
br r4 b4 b5
b4:
r5 = /i r0 2
jmp b6(r5)
b5:
r6 = *i 3 r0
r7 = +i r6 1
jmp b6(r7)
b6(r8:i):
r9 = +i r1 1
jmp b1(r8 r9)
}""",
            ref_py="""\
def collatz_steps(n: int) -> int:
    steps = 0
    while n > 1:
        if n % 2 == 0:
            n //= 2
        else:
            n = 3 * n + 1
        steps += 1
    return steps""",
        ),
        Task(
            id="t10_filter_log_io",
            description=(
                "Durchläuft eine Liste von Strings und parst jeden als Ganzzahl. "
                "Bei gültiger Zahl > 0: den Originalstring ausgeben (ext io.print / print) und zählen. "
                "Bei Zahl <= 0: ignorieren. Bei Parse-Fehler: Fehlermeldung auf stderr "
                "(ext io.eprint / print(..., file=sys.stderr)). Rückgabewert: Anzahl ausgegebener Zahlen."
            ),
            ir_signature="F f0 (a0:[s]) -> i",
            py_signature="def filter_log_io(items: list[str]) -> int",
            ir_entry="f0",
            py_entry="filter_log_io",
            tests=[
                TestCase(
                    "mixed",
                    (("12", "-3", "0", "abc", "7", "bad"),),
                    (["12", "-3", "0", "abc", "7", "bad"],),
                    _mk_io_checker(2, ["12", "7"], 2),
                    _mk_io_checker(2, ["12", "7"], 2),
                ),
                TestCase(
                    "empty",
                    ((),),
                    ([],),
                    _mk_io_checker(0, [], 0),
                    _mk_io_checker(0, [], 0),
                ),
            ],
            ref_ir="""\
F f0 (a0:[s]) -> i {
b0:
r0 = std.len(a0)
jmp b1(0 0)
b1(r1:i r2:i):
r3 = <i r1 r0
br r3 b2 b3
b2:
r4 = std.list_get(a0 r1)
match r4 { 0:b4 1:b5 }
b4:
jmp b1(r0 r2)
b5(r5:s):
r6 = std.parse_int(r5)
match r6 { 0:b6 1:b7 }
b6(r7:i):
r8 = >i r7 0
br r8 b8 b9
b8:
r9 = ext io.print(r5)
r10 = +i r2 1
jmp b10(r10)
b9:
jmp b10(r2)
b7(r11:s):
r12 = ext io.eprint(r11)
jmp b10(r2)
b10(r13:i):
r14 = +i r1 1
jmp b1(r14 r13)
b3:
ret r2
}""",
            ref_py="""\
import sys

def filter_log_io(items: list[str]) -> int:
    count = 0
    for s in items:
        try:
            n = int(s)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            continue
        if n > 0:
            print(s)
            count += 1
    return count""",
        ),
    ]


# =============================================================================
# 3. LLM-Backends (mock, llama-server, OpenAI-kompatibel, Gemini REST)
# =============================================================================

@dataclass
class LLMResponse:
    text: str
    completion_tokens: int
    tokens_estimated: bool
    latency_s: float
    thought_tokens: int = 0


def _estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4)) if text else 0


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} von {url}: {body}") from exc


class Backend:
    def generate(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        *,
        mode: str,
        task: Task,
        grammar: str | None = None,
    ) -> LLMResponse:
        raise NotImplementedError


class MockBackend(Backend):
    def generate(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        *,
        mode: str,
        task: Task,
        grammar: str | None = None,
    ) -> LLMResponse:
        code = task.ref_ir if mode == "lir" else task.ref_py
        return LLMResponse(
            text=code,
            completion_tokens=_estimate_tokens(code),
            tokens_estimated=True,
            latency_s=0.0,
        )


class OpenAICompatBackend(Backend):
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
        *,
        send_grammar: bool = False,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout: float = 120.0,
    ) -> None:
        self.url = base_url.rstrip("/") + "/v1/chat/completions"
        self.model = model
        self.api_key = api_key
        self.send_grammar = send_grammar
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    def generate(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        *,
        mode: str,
        task: Task,
        grammar: str | None = None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system_prompt}, *messages],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.send_grammar and mode in ("lir", "lir3") and grammar:
            payload["grammar"] = grammar

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        t0 = time.perf_counter()
        raw = _post_json(self.url, payload, headers, self.timeout)
        elapsed = time.perf_counter() - t0

        text = raw["choices"][0]["message"]["content"] or ""
        usage = raw.get("usage") or {}
        if "completion_tokens" in usage and usage["completion_tokens"] is not None:
            tokens = int(usage["completion_tokens"])
            estimated = False
        else:
            tokens = _estimate_tokens(text)
            estimated = True

        return LLMResponse(text=text, completion_tokens=tokens, tokens_estimated=estimated, latency_s=elapsed)


class GeminiBackend(Backend):
    def __init__(
        self,
        model: str,
        api_key: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout: float = 120.0,
    ) -> None:
        self.url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    def generate(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        *,
        mode: str,
        task: Task,
        grammar: str | None = None,
    ) -> LLMResponse:
        contents = [
            {
                "role": "model" if m["role"] == "assistant" else "user",
                "parts": [{"text": m["content"]}],
            }
            for m in messages
        ]
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_tokens,
            },
        }
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }

        t0 = time.perf_counter()
        raw = _post_json(self.url, payload, headers, self.timeout)
        elapsed = time.perf_counter() - t0

        candidates = raw.get("candidates") or []
        parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))

        meta = raw.get("usageMetadata") or {}
        if "candidatesTokenCount" in meta and meta["candidatesTokenCount"] is not None:
            tokens = int(meta["candidatesTokenCount"])
            estimated = False
        else:
            tokens = _estimate_tokens(text)
            estimated = True
        thought_tokens = int(meta.get("thoughtsTokenCount") or 0)

        return LLMResponse(
            text=text,
            completion_tokens=tokens,
            tokens_estimated=estimated,
            latency_s=elapsed,
            thought_tokens=thought_tokens,
        )


# =============================================================================
# 4. Auswertung (Parser / Verifier / Runtime)
# =============================================================================

_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]+)?\s*\n(.*?)```", re.DOTALL)


def extract_code(raw: str) -> str:
    m = _FENCE_RE.search(raw)
    if m:
        return m.group(1).strip()
    return raw.strip()


@dataclass
class AttemptResult:
    attempt: int
    code: str
    completion_tokens: int
    thought_tokens: int
    tokens_estimated: bool
    latency_s: float
    parse_ok: bool
    verify_ok: bool
    passed: bool
    error_stage: str | None = None  # "parse" | "verify" | "runtime" | "test"
    error_codes: list[str] = field(default_factory=list)
    feedback: str = ""


@dataclass
class TaskResult:
    task_id: str
    mode: str
    attempts: list[AttemptResult]

    @property
    def pass_at_1(self) -> bool:
        return bool(self.attempts) and self.attempts[0].passed

    @property
    def pass_final(self) -> bool:
        return any(a.passed for a in self.attempts)

    @property
    def total_tokens(self) -> int:
        return sum(a.completion_tokens for a in self.attempts)


def eval_lir(code: str, task: Task) -> tuple[bool, bool, bool, str | None, list[str], str]:
    try:
        prog = parse(code)
    except IRParseError as exc:
        return False, False, False, "parse", ["PARSE"], str(exc)

    diags = verify(prog)
    if diags:
        codes = [d.code for d in diags]
        msg = "\n".join(str(d) for d in diags)
        return True, False, False, "verify", codes, msg

    for tc in task.tests:
        handlers, buf = make_buffered_ext()
        try:
            interp = Interpreter(prog, ext_handlers=handlers, verify=False, max_steps=100_000, max_depth=256)
            actual = interp.call(task.ir_entry, *tc.ir_args)
        except IRRuntimeError as exc:
            return True, True, False, "runtime", ["RUNTIME"], f"Test '{tc.label}' Laufzeitfehler: {exc}"

        ok_test, reason = tc.check_ir(actual, buf.stdout, buf.stderr)
        if not ok_test:
            return True, True, False, "test", ["TEST"], f"Test '{tc.label}' fehlgeschlagen: {reason}"

    return True, True, True, None, [], ""


def eval_python(code: str, task: Task) -> tuple[bool, bool, bool, str | None, list[str], str]:
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return False, False, False, "parse", ["SYNTAX"], f"SyntaxError: {exc}"

    ns: dict[str, Any] = {}
    try:
        exec(compile(code, f"<{task.id}.py>", "exec"), ns)
    except Exception as exc:
        return True, False, False, "verify", [type(exc).__name__], f"Fehler beim Laden: {type(exc).__name__}: {exc}"

    fn = ns.get(task.py_entry)
    if not callable(fn):
        return True, False, False, "verify", ["MISSING_FN"], f"Funktion '{task.py_entry}' nicht gefunden"

    for tc in task.tests:
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                actual = fn(*tc.py_args)
        except Exception as exc:
            return True, True, False, "runtime", [type(exc).__name__], f"Test '{tc.label}' Exception: {type(exc).__name__}: {exc}"

        ok_test, reason = tc.check_py(actual, out_buf.getvalue().splitlines(), err_buf.getvalue().splitlines())
        if not ok_test:
            return True, True, False, "test", ["TEST"], f"Test '{tc.label}' fehlgeschlagen: {reason}"

    return True, True, True, None, [], ""


def make_user_prompt(task: Task, mode: str) -> str:
    if mode == "lir3":
        return make_lir3_user_prompt(task)
    if mode == "lir":
        extra = f"\n{task.extra_ir_spec}" if task.extra_ir_spec else ""
        return (
            f"Task: {task.description}\n"
            f"Signature: {task.ir_signature}{extra}\n"
            f"Output ONLY the llm-ir-v0.2 program."
        )
    return (
        f"Task: {task.description}\n"
        f"Signature: {task.py_signature}\n"
        f"Output ONLY the Python 3 implementation."
    )


def run_task(
    backend: Backend,
    task: Task,
    mode: str,
    *,
    repair_rounds: int,
    grammar: str | None,
) -> TaskResult:
    sys_prompt = (
        LIR3_SYSTEM_PROMPT if mode == "lir3"
        else LIR_SYSTEM_PROMPT if mode == "lir"
        else PY_SYSTEM_PROMPT
    )
    messages: list[dict[str, str]] = [{"role": "user", "content": make_user_prompt(task, mode)}]
    attempts: list[AttemptResult] = []

    for attempt_idx in range(repair_rounds + 1):
        resp = backend.generate(sys_prompt, messages, mode=mode, task=task, grammar=grammar)
        code = extract_code(resp.text)
        if mode == "lir3":
            p_ok, v_ok, passed, stage, codes, fb = eval_lir3(code, task)
        elif mode == "lir":
            p_ok, v_ok, passed, stage, codes, fb = eval_lir(code, task)
        else:
            p_ok, v_ok, passed, stage, codes, fb = eval_python(code, task)

        attempts.append(
            AttemptResult(
                attempt=attempt_idx + 1,
                code=code,
                completion_tokens=resp.completion_tokens,
                thought_tokens=resp.thought_tokens,
                tokens_estimated=resp.tokens_estimated,
                latency_s=resp.latency_s,
                parse_ok=p_ok,
                verify_ok=v_ok,
                passed=passed,
                error_stage=stage,
                error_codes=codes,
                feedback=fb,
            )
        )
        if passed or attempt_idx >= repair_rounds:
            break

        messages.append({"role": "assistant", "content": code})
        messages.append(
            {
                "role": "user",
                "content": f"Your previous output failed ({stage}):\n{fb}\nFix it and output ONLY the corrected code.",
            }
        )

    return TaskResult(task_id=task.id, mode=mode, attempts=attempts)


# =============================================================================
# 5. Report & CLI
# =============================================================================

def summarize(results: list[TaskResult], mode: str) -> dict[str, Any]:
    subset = [r for r in results if r.mode == mode]
    n = len(subset)
    if n == 0:
        return {}
    first = [r.attempts[0] for r in subset]
    err_counter: Counter[str] = Counter()
    for a in first:
        err_counter.update(a.error_codes)

    est_any = any(a.tokens_estimated for a in first)
    return {
        "mode": mode,
        "tasks": n,
        "parse_ok_pct": round(100.0 * sum(a.parse_ok for a in first) / n, 1),
        "verify_ok_pct": round(100.0 * sum(a.verify_ok for a in first) / n, 1),
        "pass_at_1_pct": round(100.0 * sum(r.pass_at_1 for r in subset) / n, 1),
        "pass_final_pct": round(100.0 * sum(r.pass_final for r in subset) / n, 1),
        "avg_tokens_attempt1": round(sum(a.completion_tokens for a in first) / n, 1),
        "avg_thought_tokens_attempt1": round(sum(a.thought_tokens for a in first) / n, 1),
        "avg_tokens_total": round(sum(r.total_tokens for r in subset) / n, 1),
        "tokens_estimated": est_any,
        "avg_latency_s": round(sum(a.latency_s for a in first) / n, 2),
        "attempt1_errors": dict(err_counter.most_common()),
    }


def print_report(summaries: list[dict[str, Any]], results: list[TaskResult]) -> None:
    print("\n=== BENCHMARK-ERGEBNIS ===")
    header = f"{'Mode':<8} {'Parse%':>7} {'Verif%':>7} {'Pass@1':>7} {'PassEnd':>8} {'Tok#1':>7} {'Lat(s)':>7}  Errors(#1)"
    print(header)
    print("-" * len(header))
    for s in summaries:
        tok_mark = "~" if s["tokens_estimated"] else ""
        errs = ", ".join(f"{k}:{v}" for k, v in s["attempt1_errors"].items()) or "-"
        print(
            f"{s['mode']:<8} {s['parse_ok_pct']:>6.1f}% {s['verify_ok_pct']:>6.1f}% "
            f"{s['pass_at_1_pct']:>6.1f}% {s['pass_final_pct']:>7.1f}% "
            f"{tok_mark}{s['avg_tokens_attempt1']:>6.1f} {s['avg_latency_s']:>7.2f}  {errs}"
        )

    failures = [r for r in results if not r.pass_final]
    if failures:
        print("\n--- Fehlgeschlagene Aufgaben ---")
        for r in failures:
            last = r.attempts[-1]
            print(f"[{r.mode}] {r.task_id} ({last.error_stage}): {last.feedback}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark: llm-ir-v0.2 vs. Python 3")
    parser.add_argument("--backend", choices=("mock", "llama", "openai", "gemini"), default="mock")
    parser.add_argument("--modes", nargs="+", choices=("lir", "lir3", "python"), default=["python", "lir3"])
    parser.add_argument("--model", default=os.getenv("BENCH_MODEL", ""))
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--api-key-env", default="")
    parser.add_argument("--grammar-file", default="")
    parser.add_argument("--repair-rounds", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--tasks", nargs="*", default=None, help="Optionale Task-IDs zum Filtern")
    parser.add_argument("--out", default="", help="Optionaler Pfad für JSON-Ergebnisdatei")
    args = parser.parse_args()

    grammar_text: str | None = None
    if args.grammar_file:
        grammar_text = Path(args.grammar_file).read_text(encoding="utf-8")

    if args.backend == "mock":
        backend: Backend = MockBackend()
    elif args.backend == "llama":
        api_key = os.getenv(args.api_key_env, "") if args.api_key_env else ""
        backend = OpenAICompatBackend(
            args.base_url,
            args.model or "local",
            api_key,
            send_grammar=bool(grammar_text),
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
    elif args.backend == "openai":
        if not args.model:
            parser.error("--model ist für --backend openai erforderlich")
        api_key = os.getenv(args.api_key_env or "OPENAI_API_KEY", "")
        backend = OpenAICompatBackend(
            args.base_url,
            args.model,
            api_key,
            send_grammar=False,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
    else:
        if not args.model:
            parser.error("--model ist für --backend gemini erforderlich")
        api_key = os.getenv(args.api_key_env or "GEMINI_API_KEY", "")
        if not api_key:
            parser.error("Kein API-Key gefunden (GEMINI_API_KEY oder --api-key-env setzen)")
        backend = GeminiBackend(
            args.model,
            api_key,
            temperature=args.temperature,
            max_tokens=max(args.max_tokens, 2048),
        )

    tasks = build_tasks()
    if args.tasks:
        wanted = set(args.tasks)
        tasks = [t for t in tasks if t.id in wanted]
        if not tasks:
            parser.error(f"Keine passenden Aufgaben für {args.tasks}")

    results: list[TaskResult] = []
    for mode in args.modes:
        for task in tasks:
            res = run_task(backend, task, mode, repair_rounds=args.repair_rounds, grammar=grammar_text)
            status = "PASS" if res.pass_at_1 else ("FIXED" if res.pass_final else "FAIL")
            a1 = res.attempts[0]
            print(f"[{mode:<6}] {task.id:<20} {status:<5} tok={a1.completion_tokens:<4} err={','.join(a1.error_codes) or '-'}")
            results.append(res)

    summaries = [summarize(results, m) for m in args.modes]
    print_report(summaries, results)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "backend": args.backend,
            "model": args.model,
            "grammar": bool(grammar_text),
            "repair_rounds": args.repair_rounds,
            "summaries": summaries,
            "results": [
                {
                    "task_id": r.task_id,
                    "mode": r.mode,
                    "pass_at_1": r.pass_at_1,
                    "pass_final": r.pass_final,
                    "attempts": [
                        {
                            "attempt": a.attempt,
                            "completion_tokens": a.completion_tokens,
                            "thought_tokens": a.thought_tokens,
                            "tokens_estimated": a.tokens_estimated,
                            "latency_s": round(a.latency_s, 3),
                            "parse_ok": a.parse_ok,
                            "verify_ok": a.verify_ok,
                            "passed": a.passed,
                            "error_stage": a.error_stage,
                            "error_codes": a.error_codes,
                            "feedback": a.feedback,
                            "code": a.code,
                        }
                        for a in r.attempts
                    ],
                }
                for r in results
            ],
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nGespeichert nach: {out_path}")


if __name__ == "__main__":
    main()