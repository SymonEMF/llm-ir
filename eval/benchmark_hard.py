from __future__ import annotations

import argparse
import ast
from collections import Counter, deque
import contextlib
from dataclasses import dataclass
import io
import json
import os
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.lir3_support import LIR3_SYSTEM_PROMPT, eval_lir3
from eval.benchmark import (
    LIR_SYSTEM_PROMPT,
    PY_SYSTEM_PROMPT,
    AttemptResult,
    Backend,
    GeminiBackend,
    MockBackend,
    OpenAICompatBackend,
    Task,
    TaskResult,
    TestCase,
    _check_ir_res_err,
    _check_py_res_err,
    _mk_eq_checker,
    eval_lir,
    extract_code,
    make_user_prompt,
    summarize,
)
from llm_ir import StructVal, SumVal, none, ok, some


@dataclass(frozen=True)
class HardTask:
    task: Task
    forbid_eval: bool = False


# =============================================================================
# 1. Die 6 harten Aufgaben
# =============================================================================

def build_hard_tasks() -> list[HardTask]:
    return [
        # ---------------------------------------------------------------------
        # h01: Bytecode-Stack-VM
        # ---------------------------------------------------------------------
        HardTask(
            task=Task(
                id="h01_mini_vm_exec",
                description=(
                    "Führt eine Stack-Bytecode-VM aus. Opcodes: "
                    "PUSH(v), ADD (a+b), SUB (a-b, oberstes Element ist b), "
                    "DIV (a/b mit Rundung gegen Null, b==0 -> Fehler), "
                    "DUP (oberstes duplizieren), SWAP (oberste 2 tauschen), "
                    "JMP(off) (pc = pc + off), "
                    "JZ(off) (pop cond; wenn cond==0 dann pc = pc + off, sonst pc = pc + 1), "
                    "HALT (stoppt und gibt oberstes Stack-Element zurück; leerer Stack -> Fehler). "
                    "Regeln: Start bei pc=0; pc außerhalb [0, len) -> Fehler; "
                    "maximal 50 ausgeführte Instruktionen inkl. HALT (bei >50 -> Fehler); "
                    "Stack-Underflow -> Fehler. "
                    "Rückgabe: Ok(ergebnis) bzw. Err(msg) (Python: ('ok', int) | ('err', str))."
                ),
                ir_signature="F f0 (a0:[t0]) -> res<i s>",
                py_signature=(
                    "def vm_exec(prog: list[tuple[str, int] | tuple[str]]) -> tuple[str, int | str]  "
                    "# ('PUSH', v) | ('ADD',) | ('SUB',) | ('DIV',) | ('DUP',) | ('SWAP',) | ('JMP', off) | ('JZ', off) | ('HALT',)"
                ),
                extra_ir_spec=(
                    "Use EXACTLY this type declaration:\n"
                    "E t0 { 0:(i) 1:() 2:() 3:() 4:() 5:() 6:(i) 7:(i) 8:() }\n"
                    "Tag mapping: 0=PUSH(i), 1=ADD, 2=SUB, 3=DIV, 4=DUP, 5=SWAP, 6=JMP(off), 7=JZ(off), 8=HALT"
                ),
                ir_entry="f0",
                py_entry="vm_exec",
                tests=[
                    TestCase(
                        "swap_sub_div_trunc",
                        ((SumVal("t0", 0, (2,)), SumVal("t0", 0, (-7,)), SumVal("t0", 5, ()), SumVal("t0", 3, ()), SumVal("t0", 8, ())),),
                        ([("PUSH", 2), ("PUSH", -7), ("SWAP",), ("DIV",), ("HALT",)],),
                        _mk_eq_checker(ok(-3)),
                        _mk_eq_checker(("ok", -3)),
                    ),
                    TestCase(
                        "sub_order",
                        ((SumVal("t0", 0, (10,)), SumVal("t0", 0, (3,)), SumVal("t0", 2, ()), SumVal("t0", 8, ())),),
                        ([("PUSH", 10), ("PUSH", 3), ("SUB",), ("HALT",)],),
                        _mk_eq_checker(ok(7)),
                        _mk_eq_checker(("ok", 7)),
                    ),
                    TestCase(
                        "countdown_loop",
                        (
                            (
                                SumVal("t0", 0, (9,)),   # 0: PUSH 9
                                SumVal("t0", 4, ()),     # 1: DUP
                                SumVal("t0", 7, (4,)),   # 2: JZ +4 -> 6
                                SumVal("t0", 0, (3,)),   # 3: PUSH 3
                                SumVal("t0", 2, ()),     # 4: SUB
                                SumVal("t0", 6, (-4,)),  # 5: JMP -4 -> 1
                                SumVal("t0", 0, (42,)),  # 6: PUSH 42
                                SumVal("t0", 1, ()),     # 7: ADD
                                SumVal("t0", 8, ()),     # 8: HALT
                            ),
                        ),
                        (
                            [
                                ("PUSH", 9), ("DUP",), ("JZ", 4), ("PUSH", 3),
                                ("SUB",), ("JMP", -4), ("PUSH", 42), ("ADD",), ("HALT",),
                            ],
                        ),
                        _mk_eq_checker(ok(42)),
                        _mk_eq_checker(("ok", 42)),
                    ),
                    TestCase(
                        "step_limit_exceeded",
                        ((SumVal("t0", 6, (0,)),),),
                        ([("JMP", 0)],),
                        _check_ir_res_err,
                        _check_py_res_err,
                    ),
                    TestCase(
                        "div_by_zero",
                        ((SumVal("t0", 0, (5,)), SumVal("t0", 0, (0,)), SumVal("t0", 3, ()), SumVal("t0", 8, ())),),
                        ([("PUSH", 5), ("PUSH", 0), ("DIV",), ("HALT",)],),
                        _check_ir_res_err,
                        _check_py_res_err,
                    ),
                    TestCase(
                        "pc_oob_fallthrough",
                        ((SumVal("t0", 0, (1,)),),),
                        ([("PUSH", 1)],),
                        _check_ir_res_err,
                        _check_py_res_err,
                    ),
                    TestCase(
                        "pc_oob_neg",
                        ((SumVal("t0", 6, (-1,)),),),
                        ([("JMP", -1)],),
                        _check_ir_res_err,
                        _check_py_res_err,
                    ),
                    TestCase(
                        "swap_underflow",
                        ((SumVal("t0", 0, (1,)), SumVal("t0", 5, ()), SumVal("t0", 8, ())),),
                        ([("PUSH", 1), ("SWAP",), ("HALT",)],),
                        _check_ir_res_err,
                        _check_py_res_err,
                    ),
                    TestCase(
                        "halt_empty_stack",
                        ((SumVal("t0", 8, ()),),),
                        ([("HALT",)],),
                        _check_ir_res_err,
                        _check_py_res_err,
                    ),
                ],
                ref_ir="",
                ref_py="""\
def vm_exec(prog: list[tuple[str, int] | tuple[str]]) -> tuple[str, int | str]:
    stack: list[int] = []
    pc = 0
    steps = 0
    n = len(prog)
    while True:
        if pc < 0 or pc >= n:
            return ("err", "pc_oob")
        if steps >= 50:
            return ("err", "step_limit")
        steps += 1
        ins = prog[pc]
        op = ins[0]
        if op == "PUSH":
            stack.append(ins[1])  # type: ignore[misc]
            pc += 1
        elif op == "ADD":
            if len(stack) < 2:
                return ("err", "underflow")
            b, a = stack.pop(), stack.pop()
            stack.append(a + b)
            pc += 1
        elif op == "SUB":
            if len(stack) < 2:
                return ("err", "underflow")
            b, a = stack.pop(), stack.pop()
            stack.append(a - b)
            pc += 1
        elif op == "DIV":
            if len(stack) < 2:
                return ("err", "underflow")
            b, a = stack.pop(), stack.pop()
            if b == 0:
                return ("err", "div_by_zero")
            q = abs(a) // abs(b)
            stack.append(-q if (a < 0) ^ (b < 0) else q)
            pc += 1
        elif op == "DUP":
            if not stack:
                return ("err", "underflow")
            stack.append(stack[-1])
            pc += 1
        elif op == "SWAP":
            if len(stack) < 2:
                return ("err", "underflow")
            stack[-1], stack[-2] = stack[-2], stack[-1]
            pc += 1
        elif op == "JMP":
            pc += ins[1]  # type: ignore[misc]
        elif op == "JZ":
            if not stack:
                return ("err", "underflow")
            cond = stack.pop()
            pc = pc + ins[1] if cond == 0 else pc + 1  # type: ignore[misc]
        elif op == "HALT":
            if not stack:
                return ("err", "empty_stack")
            return ("ok", stack[-1])
        else:
            return ("err", f"unknown op: {op}")""",
            ),
        ),

        # ---------------------------------------------------------------------
        # h02: Strenger RFC-CSV-Zeilenparser
        # ---------------------------------------------------------------------
        HardTask(
            task=Task(
                id="h02_csv_quote_parser",
                description=(
                    "Parst eine einzelne CSV-Zeile streng nach RFC-Regeln in eine Liste von Feldern. "
                    "Trennzeichen: ',', Quote: '\"'. "
                    "Regeln: "
                    "(1) Leerer String '' -> Ok([]) (0 Felder). "
                    "(2) Ein gequotetes Feld beginnt direkt mit '\"'; darin steht '\"\"' für ein literales '\"' und ',' ist literal. "
                    "(3) Nach dem schließenden '\"' darf NUR ',' oder String-Ende folgen (sonst Fehler). "
                    "(4) Nicht geschlossenes '\"' am Ende -> Fehler. "
                    "(5) Ein '\"' mitten in einem ungequoteten Feld (z. B. a\"b) -> Fehler. "
                    "(6) Abschließendes Komma erzeugt ein leeres Feld am Ende ('a,' -> ['a', ''], ',' -> ['', '']). "
                    "Rückgabe: Ok(felder) bzw. Err(msg) (Python: ('ok', list[str]) | ('err', str))."
                ),
                ir_signature="F f0 (a0:s) -> res<[s] s>",
                py_signature="def parse_csv_line(line: str) -> tuple[str, list[str] | str]",
                ir_entry="f0",
                py_entry="parse_csv_line",
                tests=[
                    TestCase("empty", ("",), ("",), _mk_eq_checker(ok(())), _mk_eq_checker(("ok", []))),
                    TestCase("single_comma", (",",), (",",), _mk_eq_checker(ok(("", ""))), _mk_eq_checker(("ok", ["", ""]))),
                    TestCase("trailing_comma", ("a,",), ("a,",), _mk_eq_checker(ok(("a", ""))), _mk_eq_checker(("ok", ["a", ""]))),
                    TestCase("empty_quoted", ('""',), ('""',), _mk_eq_checker(ok(("",))), _mk_eq_checker(("ok", [""]))),
                    TestCase("escaped_quote_only", ('""""',), ('""""',), _mk_eq_checker(ok(('"',))), _mk_eq_checker(("ok", ['"']))),
                    TestCase(
                        "complex_valid",
                        ('a,"b,c","d""e",',),
                        ('a,"b,c","d""e",',),
                        _mk_eq_checker(ok(("a", "b,c", 'd"e', ""))),
                        _mk_eq_checker(("ok", ["a", "b,c", 'd"e', ""])),
                    ),
                    TestCase("quote_in_unquoted", ('a"b,c',), ('a"b,c',), _check_ir_res_err, _check_py_res_err),
                    TestCase("char_after_quote", ('"abc"x,d',), ('"abc"x,d',), _check_ir_res_err, _check_py_res_err),
                    TestCase("unclosed_quote", ('"abc',), ('"abc',), _check_ir_res_err, _check_py_res_err),
                    TestCase("unclosed_after_escape", ('"a""',), ('"a""',), _check_ir_res_err, _check_py_res_err),
                ],
                ref_ir="",
                ref_py="""\
def parse_csv_line(line: str) -> tuple[str, list[str] | str]:
    if line == "":
        return ("ok", [])
    fields: list[str] = []
    cur: list[str] = []
    state = "START"  # START | UNQUOTED | IN_QUOTE | AFTER_QUOTE
    for ch in line:
        if state == "START":
            if ch == '"':
                state = "IN_QUOTE"
            elif ch == ",":
                fields.append("")
            else:
                cur.append(ch)
                state = "UNQUOTED"
        elif state == "UNQUOTED":
            if ch == ",":
                fields.append("".join(cur))
                cur = []
                state = "START"
            elif ch == '"':
                return ("err", "unexpected quote in unquoted field")
            else:
                cur.append(ch)
        elif state == "IN_QUOTE":
            if ch == '"':
                state = "AFTER_QUOTE"
            else:
                cur.append(ch)
        else:  # AFTER_QUOTE
            if ch == '"':
                cur.append('"')
                state = "IN_QUOTE"
            elif ch == ",":
                fields.append("".join(cur))
                cur = []
                state = "START"
            else:
                return ("err", "unexpected char after closing quote")
    if state == "IN_QUOTE":
        return ("err", "unclosed quote")
    fields.append("".join(cur))
    return ("ok", fields)""",
            ),
        ),

        # ---------------------------------------------------------------------
        # h03: SemVer-Range-Evaluator
        # ---------------------------------------------------------------------
        HardTask(
            task=Task(
                id="h03_semver_range_eval",
                description=(
                    "Prüft, ob eine strikte SemVer-Version 'M.m.p' alle kommagetrennten Constraints erfüllt. "
                    "Strikte SemVer-Regeln: genau 3 Punkt-getrennte nicht-negative Ganzzahlen aus Ziffern 0-9, "
                    "KEINE Leerzeichen, KEINE Vorzeichen, KEINE führenden Nullen bei Länge > 1 ('0' erlaubt, '01' verboten). "
                    "Erlaubte Constraint-Präfixe (UND-verknüpft via ',', keine Leerzeichen, keine leeren Klauseln): "
                    "'>=', '<=', '>', '<', '=', '^', '~' oder nackte Version (=). "
                    "Caret-Semantik '^M.m.p': "
                    "M>0 -> >=M.m.p und <(M+1).0.0; "
                    "M==0 und m>0 -> >=0.m.p und <0.(m+1).0; "
                    "M==0 und m==0 -> >=0.0.p und <0.0.(p+1). "
                    "Tilde-Semantik '~M.m.p': >=M.m.p und <M.(m+1).0. "
                    "Ungültige Version oder ungültiges Constraint -> Fehler. "
                    "Rückgabe: Ok(bool) bzw. Err(msg) (Python: ('ok', bool) | ('err', str))."
                ),
                ir_signature="F f0 (a0:s a1:s) -> res<b s>  (a0=version, a1=constraints)",
                py_signature="def semver_match(version: str, constraints: str) -> tuple[str, bool | str]",
                ir_entry="f0",
                py_entry="semver_match",
                tests=[
                    TestCase("caret_major_hit", ("1.5.0", "^1.2.3"), ("1.5.0", "^1.2.3"), _mk_eq_checker(ok(True)), _mk_eq_checker(("ok", True))),
                    TestCase("caret_major_miss", ("2.0.0", "^1.2.3"), ("2.0.0", "^1.2.3"), _mk_eq_checker(ok(False)), _mk_eq_checker(("ok", False))),
                    TestCase("caret_zero_minor_hit", ("0.2.9", "^0.2.3"), ("0.2.9", "^0.2.3"), _mk_eq_checker(ok(True)), _mk_eq_checker(("ok", True))),
                    TestCase("caret_zero_minor_miss", ("0.3.0", "^0.2.3"), ("0.3.0", "^0.2.3"), _mk_eq_checker(ok(False)), _mk_eq_checker(("ok", False))),
                    TestCase("caret_zero_patch_hit", ("0.0.3", "^0.0.3"), ("0.0.3", "^0.0.3"), _mk_eq_checker(ok(True)), _mk_eq_checker(("ok", True))),
                    TestCase("caret_zero_patch_miss", ("0.0.4", "^0.0.3"), ("0.0.4", "^0.0.3"), _mk_eq_checker(ok(False)), _mk_eq_checker(("ok", False))),
                    TestCase("tilde_hit", ("1.2.9", "~1.2.3"), ("1.2.9", "~1.2.3"), _mk_eq_checker(ok(True)), _mk_eq_checker(("ok", True))),
                    TestCase("tilde_miss", ("1.3.0", "~1.2.3"), ("1.3.0", "~1.2.3"), _mk_eq_checker(ok(False)), _mk_eq_checker(("ok", False))),
                    TestCase("and_range_hit", ("1.4.0", ">=1.2.0,<1.5.0"), ("1.4.0", ">=1.2.0,<1.5.0"), _mk_eq_checker(ok(True)), _mk_eq_checker(("ok", True))),
                    TestCase("and_range_miss", ("1.5.0", ">=1.2.0,<1.5.0"), ("1.5.0", ">=1.2.0,<1.5.0"), _mk_eq_checker(ok(False)), _mk_eq_checker(("ok", False))),
                    TestCase("bare_exact", ("0.0.0", "0.0.0"), ("0.0.0", "0.0.0"), _mk_eq_checker(ok(True)), _mk_eq_checker(("ok", True))),
                    TestCase("leading_zero_err", ("01.2.3", ">=1.0.0"), ("01.2.3", ">=1.0.0"), _check_ir_res_err, _check_py_res_err),
                    TestCase("empty_clause_err", ("1.2.3", ">=1.0.0,"), ("1.2.3", ">=1.0.0,"), _check_ir_res_err, _check_py_res_err),
                    TestCase("short_ver_err", ("1.2", "^1.0.0"), ("1.2", "^1.0.0"), _check_ir_res_err, _check_py_res_err),
                    TestCase("neg_ver_err", ("1.-2.3", ">=1.0.0"), ("1.-2.3", ">=1.0.0"), _check_ir_res_err, _check_py_res_err),
                ],
                ref_ir="",
                ref_py="""\
def _parse_ver(s: str) -> tuple[int, int, int] | None:
    parts = s.split(".")
    if len(parts) != 3:
        return None
    nums: list[int] = []
    for p in parts:
        if not p or not all("0" <= c <= "9" for c in p):
            return None
        if len(p) > 1 and p[0] == "0":
            return None
        nums.append(int(p))
    return (nums[0], nums[1], nums[2])

def semver_match(version: str, constraints: str) -> tuple[str, bool | str]:
    v = _parse_ver(version)
    if v is None:
        return ("err", "invalid version")
    if constraints == "":
        return ("err", "empty constraints")
    clauses = constraints.split(",")
    for cl in clauses:
        if cl == "":
            return ("err", "empty clause")
        if cl.startswith(">="):
            op, rest = ">=", cl[2:]
        elif cl.startswith("<="):
            op, rest = "<=", cl[2:]
        elif cl[0] in (">", "<", "=", "^", "~"):
            op, rest = cl[0], cl[1:]
        else:
            op, rest = "=", cl
        t = _parse_ver(rest)
        if t is None:
            return ("err", f"invalid constraint version: {cl}")
        if op == ">=":
            ok_c = v >= t
        elif op == "<=":
            ok_c = v <= t
        elif op == ">":
            ok_c = v > t
        elif op == "<":
            ok_c = v < t
        elif op == "=":
            ok_c = v == t
        elif op == "~":
            upper = (t[0], t[1] + 1, 0)
            ok_c = t <= v < upper
        else:  # "^"
            if t[0] > 0:
                upper = (t[0] + 1, 0, 0)
            elif t[1] > 0:
                upper = (0, t[1] + 1, 0)
            else:
                upper = (0, 0, t[2] + 1)
            ok_c = t <= v < upper
        if not ok_c:
            return ("ok", False)
    return ("ok", True)""",
            ),
        ),

        # ---------------------------------------------------------------------
        # h04: Arithmetik-Recursive-Descent-Parser (ohne eval/exec/ast)
        # ---------------------------------------------------------------------
        HardTask(
            task=Task(
                id="h04_expr_calc_precedence",
                description=(
                    "Parst und wertet einen Ganzzahl-Arithmetikausdruck aus (ohne eval/exec/ast!). "
                    "Grammatik: "
                    "expr := term (('+' | '-') term)*; "
                    "term := unary (('*' | '/') unary)*; "
                    "unary := '-' unary | primary; "
                    "primary := UINT | '(' expr ')'. "
                    "Regeln: Leerzeichen ' ' zwischen Tokens ignorieren (nicht innerhalb einer Zahl: '1 2' ist ein Fehler); "
                    "Operator-Assoziativität links; '/' rundet gegen Null; Division durch 0 -> Fehler; "
                    "unäres '+' ist NICHT erlaubt ('+5' -> Fehler); "
                    "leerer String, offene Klammern oder überzählige Tokens -> Fehler. "
                    "Rückgabe: Ok(int) bzw. Err(msg) (Python: ('ok', int) | ('err', str))."
                ),
                ir_signature="F f0 (a0:s) -> res<i s>",
                py_signature="def eval_expr(expr: str) -> tuple[str, int | str]",
                ir_entry="f0",
                py_entry="eval_expr",
                tests=[
                    TestCase("left_assoc_sub", ("10 - 3 - 2",), ("10 - 3 - 2",), _mk_eq_checker(ok(5)), _mk_eq_checker(("ok", 5))),
                    TestCase("precedence", ("2 + 3 * 4",), ("2 + 3 * 4",), _mk_eq_checker(ok(14)), _mk_eq_checker(("ok", 14))),
                    TestCase("parens_unary", ("(2 + 3) * -4",), ("(2 + 3) * -4",), _mk_eq_checker(ok(-20)), _mk_eq_checker(("ok", -20))),
                    TestCase("chained_unary", ("--5 + -2 * -3",), ("--5 + -2 * -3",), _mk_eq_checker(ok(11)), _mk_eq_checker(("ok", 11))),
                    TestCase("trunc_div_neg", ("-7 / 2",), ("-7 / 2",), _mk_eq_checker(ok(-3)), _mk_eq_checker(("ok", -3))),
                    TestCase("nested_neg", ("-(10 - (3 + 2))",), ("-(10 - (3 + 2))",), _mk_eq_checker(ok(-5)), _mk_eq_checker(("ok", -5))),
                    TestCase("div_zero", ("1 / (2 - 2)",), ("1 / (2 - 2)",), _check_ir_res_err, _check_py_res_err),
                    TestCase("trailing_num", ("1 2",), ("1 2",), _check_ir_res_err, _check_py_res_err),
                    TestCase("unary_plus_err", ("+5",), ("+5",), _check_ir_res_err, _check_py_res_err),
                    TestCase("unclosed_paren", ("((1+2)",), ("((1+2)",), _check_ir_res_err, _check_py_res_err),
                    TestCase("empty", ("   ",), ("   ",), _check_ir_res_err, _check_py_res_err),
                ],
                ref_ir="",
                ref_py="""\
def eval_expr(expr: str) -> tuple[str, int | str]:
    n = len(expr)
    pos = 0

    def skip_ws() -> None:
        nonlocal pos
        while pos < n and expr[pos] == " ":
            pos += 1

    def parse_expr() -> tuple[bool, int | str]:
        nonlocal pos
        ok_l, val = parse_term()
        if not ok_l:
            return False, val
        assert isinstance(val, int)
        while True:
            skip_ws()
            if pos < n and expr[pos] in ("+", "-"):
                op = expr[pos]
                pos += 1
                ok_r, rhs = parse_term()
                if not ok_r:
                    return False, rhs
                assert isinstance(rhs, int)
                val = val + rhs if op == "+" else val - rhs
            else:
                break
        return True, val

    def parse_term() -> tuple[bool, int | str]:
        nonlocal pos
        ok_l, val = parse_unary()
        if not ok_l:
            return False, val
        assert isinstance(val, int)
        while True:
            skip_ws()
            if pos < n and expr[pos] in ("*", "/"):
                op = expr[pos]
                pos += 1
                ok_r, rhs = parse_unary()
                if not ok_r:
                    return False, rhs
                assert isinstance(rhs, int)
                if op == "*":
                    val = val * rhs
                else:
                    if rhs == 0:
                        return False, "div_by_zero"
                    q = abs(val) // abs(rhs)
                    val = -q if (val < 0) ^ (rhs < 0) else q
            else:
                break
        return True, val

    def parse_unary() -> tuple[bool, int | str]:
        nonlocal pos
        skip_ws()
        if pos < n and expr[pos] == "-":
            pos += 1
            ok_v, val = parse_unary()
            if not ok_v:
                return False, val
            assert isinstance(val, int)
            return True, -val
        return parse_primary()

    def parse_primary() -> tuple[bool, int | str]:
        nonlocal pos
        skip_ws()
        if pos >= n:
            return False, "unexpected end"
        if expr[pos] == "(":
            pos += 1
            ok_v, val = parse_expr()
            if not ok_v:
                return False, val
            skip_ws()
            if pos >= n or expr[pos] != ")":
                return False, "missing closing paren"
            pos += 1
            return True, val
        if "0" <= expr[pos] <= "9":
            start = pos
            while pos < n and "0" <= expr[pos] <= "9":
                pos += 1
            return True, int(expr[start:pos])
        return False, f"unexpected char: {expr[pos]}"

    ok_res, val = parse_expr()
    if not ok_res:
        return ("err", str(val))
    skip_ws()
    if pos != n:
        return ("err", "trailing tokens")
    assert isinstance(val, int)
    return ("ok", val)""",
            ),
            forbid_eval=True,
        ),

        # ---------------------------------------------------------------------
        # h05: Gewichteter DAG – Längster Pfad + globale Zykluserkennung
        # ---------------------------------------------------------------------
        HardTask(
            task=Task(
                id="h05_dag_longest_path",
                description=(
                    "Gegeben ein gerichteter gewichteter Graph mit Knoten 0..n-1 und Kanten (u, v, w), "
                    "wobei Kantengewichte w auch NEGATIV sein können, sowie start und goal. "
                    "Validierung: "
                    "(1) n <= 0 oder start/goal oder ein u/v außerhalb [0, n) -> Fehler. "
                    "(2) Enthält der GESAMTE Graph irgendwo einen Zyklus (auch außerhalb von start->goal oder Self-Loop) -> Fehler. "
                    "Sonst: längste (maximale Gewichtssumme) gerichtete Pfadlänge von start nach goal zurückgeben: "
                    "Ok(Some(max_w)) falls erreichbar (start==goal -> Ok(Some(0))), sonst Ok(None). "
                    "(Python: ('ok', int | None) | ('err', str))."
                ),
                ir_signature="F f0 (a0:i a1:[t0] a2:i a3:i) -> res<opt<i> s>  (a0=n, a1=edges, a2=start, a3=goal)",
                py_signature="def dag_longest_path(n: int, edges: list[tuple[int, int, int]], start: int, goal: int) -> tuple[str, int | None | str]",
                extra_ir_spec="Use EXACTLY this type declaration:\nT t0 { i i i }  # (u, v, weight)",
                ir_entry="f0",
                py_entry="dag_longest_path",
                tests=[
                    TestCase(
                        "negative_weights",
                        (3, (StructVal("t0", (0, 1, -5)), StructVal("t0", (0, 2, -2)), StructVal("t0", (2, 1, -1))), 0, 1),
                        (3, [(0, 1, -5), (0, 2, -2), (2, 1, -1)], 0, 1),
                        _mk_eq_checker(ok(some(-3))),
                        _mk_eq_checker(("ok", -3)),
                    ),
                    TestCase(
                        "diamond_pos",
                        (4, (StructVal("t0", (0, 1, 2)), StructVal("t0", (0, 2, 5)), StructVal("t0", (1, 3, 10)), StructVal("t0", (2, 3, 4))), 0, 3),
                        (4, [(0, 1, 2), (0, 2, 5), (1, 3, 10), (2, 3, 4)], 0, 3),
                        _mk_eq_checker(ok(some(12))),
                        _mk_eq_checker(("ok", 12)),
                    ),
                    TestCase(
                        "unreachable",
                        (3, (StructVal("t0", (0, 1, 5)),), 0, 2),
                        (3, [(0, 1, 5)], 0, 2),
                        _mk_eq_checker(ok(none())),
                        _mk_eq_checker(("ok", None)),
                    ),
                    TestCase(
                        "start_eq_goal",
                        (2, (StructVal("t0", (0, 1, 5)),), 0, 0),
                        (2, [(0, 1, 5)], 0, 0),
                        _mk_eq_checker(ok(some(0))),
                        _mk_eq_checker(("ok", 0)),
                    ),
                    TestCase(
                        "disconnected_cycle",
                        (4, (StructVal("t0", (0, 1, 5)), StructVal("t0", (2, 3, 1)), StructVal("t0", (3, 2, 1))), 0, 1),
                        (4, [(0, 1, 5), (2, 3, 1), (3, 2, 1)], 0, 1),
                        _check_ir_res_err,
                        _check_py_res_err,
                    ),
                    TestCase(
                        "self_loop",
                        (2, (StructVal("t0", (0, 0, 1)), StructVal("t0", (0, 1, 2))), 0, 1),
                        (2, [(0, 0, 1), (0, 1, 2)], 0, 1),
                        _check_ir_res_err,
                        _check_py_res_err,
                    ),
                    TestCase(
                        "invalid_edge_oob",
                        (2, (StructVal("t0", (0, 2, 1)),), 0, 1),
                        (2, [(0, 2, 1)], 0, 1),
                        _check_ir_res_err,
                        _check_py_res_err,
                    ),
                ],
                ref_ir="",
                ref_py="""\
from collections import deque

def dag_longest_path(n: int, edges: list[tuple[int, int, int]], start: int, goal: int) -> tuple[str, int | None | str]:
    if n <= 0 or not (0 <= start < n) or not (0 <= goal < n):
        return ("err", "invalid_node")
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    indeg = [0] * n
    for u, v, w in edges:
        if not (0 <= u < n) or not (0 <= v < n):
            return ("err", "invalid_edge")
        adj[u].append((v, w))
        indeg[v] += 1

    q: deque[int] = deque(i for i in range(n) if indeg[i] == 0)
    topo: list[int] = []
    while q:
        u = q.popleft()
        topo.append(u)
        for v, _ in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    if len(topo) != n:
        return ("err", "cycle")

    dist: list[int | None] = [None] * n
    dist[start] = 0
    for u in topo:
        du = dist[u]
        if du is None:
            continue
        for v, w in adj[u]:
            cand = du + w
            dv = dist[v]
            if dv is None or cand > dv:
                dist[v] = cand
    return ("ok", dist[goal])""",
            ),
        ),

        # ---------------------------------------------------------------------
        # h06: LRU-Cache-Simulator
        # ---------------------------------------------------------------------
        HardTask(
            task=Task(
                id="h06_lru_cache_sim",
                description=(
                    "Simuliert einen LRU-Cache mit Kapazität cap und einer Operationsliste: "
                    "GET(k) liefert opt<i> (Some(v) bei Hit + markiert k als zuletzt genutzt, sonst None), "
                    "PUT(k, v) speichert/aktualisiert k (bei existierendem k KEINE Eviction, nur Wert-Update + Recency-Refresh; "
                    "bei neuem k und vollem Cache wird der am längsten ungenutzte Key verdrängt), "
                    "DEL(k) entfernt k falls vorhanden (gibt Slot frei; sonst No-op). "
                    "Bei cap <= 0 -> Fehler. "
                    "Rückgabe: Ok(Liste aller GET-Ergebnisse in Reihenfolge) bzw. Err(msg) "
                    "(Python: ('ok', list[int | None]) | ('err', str))."
                ),
                ir_signature="F f0 (a0:i a1:[t0]) -> res<[opt<i>] s>  (a0=cap, a1=ops)",
                py_signature=(
                    "def lru_sim(cap: int, ops: list[tuple[str, int] | tuple[str, int, int]]) -> tuple[str, list[int | None] | str]  "
                    "# ('GET', k) | ('PUT', k, v) | ('DEL', k)"
                ),
                extra_ir_spec=(
                    "Use EXACTLY this type declaration:\n"
                    "E t0 { 0:(i) 1:(i i) 2:(i) }\n"
                    "Tag mapping: 0=GET(k), 1=PUT(k v), 2=DEL(k)"
                ),
                ir_entry="f0",
                py_entry="lru_sim",
                tests=[
                    TestCase(
                        "evict_and_refresh",
                        (
                            2,
                            (
                                SumVal("t0", 1, (1, 10)),
                                SumVal("t0", 1, (2, 20)),
                                SumVal("t0", 0, (1,)),
                                SumVal("t0", 1, (3, 30)),
                                SumVal("t0", 0, (2,)),
                                SumVal("t0", 0, (3,)),
                            ),
                        ),
                        (2, [("PUT", 1, 10), ("PUT", 2, 20), ("GET", 1), ("PUT", 3, 30), ("GET", 2), ("GET", 3)]),
                        _mk_eq_checker(ok((some(10), none(), some(30)))),
                        _mk_eq_checker(("ok", [10, None, 30])),
                    ),
                    TestCase(
                        "update_no_evict_and_del",
                        (
                            2,
                            (
                                SumVal("t0", 1, (1, 10)),
                                SumVal("t0", 1, (2, 20)),
                                SumVal("t0", 1, (1, 11)),
                                SumVal("t0", 2, (2,)),
                                SumVal("t0", 2, (99,)),
                                SumVal("t0", 1, (3, 30)),
                                SumVal("t0", 0, (1,)),
                                SumVal("t0", 0, (2,)),
                                SumVal("t0", 0, (3,)),
                            ),
                        ),
                        (
                            2,
                            [
                                ("PUT", 1, 10), ("PUT", 2, 20), ("PUT", 1, 11),
                                ("DEL", 2), ("DEL", 99), ("PUT", 3, 30),
                                ("GET", 1), ("GET", 2), ("GET", 3),
                            ],
                        ),
                        _mk_eq_checker(ok((some(11), none(), some(30)))),
                        _mk_eq_checker(("ok", [11, None, 30])),
                    ),
                    TestCase(
                        "cap_one",
                        (
                            1,
                            (
                                SumVal("t0", 1, (1, 5)),
                                SumVal("t0", 1, (1, 6)),
                                SumVal("t0", 0, (1,)),
                                SumVal("t0", 1, (2, 7)),
                                SumVal("t0", 0, (1,)),
                                SumVal("t0", 0, (2,)),
                            ),
                        ),
                        (1, [("PUT", 1, 5), ("PUT", 1, 6), ("GET", 1), ("PUT", 2, 7), ("GET", 1), ("GET", 2)]),
                        _mk_eq_checker(ok((some(6), none(), some(7)))),
                        _mk_eq_checker(("ok", [6, None, 7])),
                    ),
                    TestCase(
                        "invalid_cap",
                        (0, (SumVal("t0", 0, (1,)),)),
                        (0, [("GET", 1)]),
                        _check_ir_res_err,
                        _check_py_res_err,
                    ),
                ],
                ref_ir="",
                ref_py="""\
from collections import OrderedDict

def lru_sim(cap: int, ops: list[tuple[str, int] | tuple[str, int, int]]) -> tuple[str, list[int | None] | str]:
    if cap <= 0:
        return ("err", "invalid_capacity")
    cache: OrderedDict[int, int] = OrderedDict()
    out: list[int | None] = []
    for op in ops:
        kind = op[0]
        if kind == "GET":
            k = op[1]
            if k in cache:
                cache.move_to_end(k)
                out.append(cache[k])
            else:
                out.append(None)
        elif kind == "PUT":
            k, v = op[1], op[2]  # type: ignore[misc]
            if k in cache:
                cache.move_to_end(k)
                cache[k] = v
            else:
                if len(cache) >= cap:
                    cache.popitem(last=False)
                cache[k] = v
        elif kind == "DEL":
            cache.pop(op[1], None)
    return ("ok", out)""",
            ),
        ),
    ]


# =============================================================================
# 2. Python-Evaluator mit Anti-Eval-Guard & Runner
# =============================================================================

_FORBIDDEN_NAMES = frozenset({"eval", "exec", "compile", "__import__"})
_FORBIDDEN_MODULES = frozenset({"ast", "builtins"})


def _check_no_eval_cheat(tree: ast.AST) -> str | None:
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in _FORBIDDEN_NAMES:
            return f"Verbotener Aufruf '{node.id}' in Parser-Aufgabe"
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in _FORBIDDEN_MODULES:
                    return f"Verbotener Import '{alias.name}' in Parser-Aufgabe"
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in _FORBIDDEN_MODULES:
                return f"Verbotener Import '{node.module}' in Parser-Aufgabe"
    return None


def eval_python_strict(
    code: str,
    ht: HardTask,
) -> tuple[bool, bool, bool, str | None, list[str], str]:
    task = ht.task
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, False, False, "parse", ["SYNTAX"], f"SyntaxError: {exc}"

    if ht.forbid_eval:
        cheat = _check_no_eval_cheat(tree)
        if cheat:
            return True, False, False, "verify", ["FORBIDDEN_EVAL"], cheat

    ns: dict[str, Any] = {}
    try:
        exec(compile(tree, f"<{task.id}.py>", "exec"), ns)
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


def run_hard_task(
    backend: Backend,
    ht: HardTask,
    mode: str,
    *,
    repair_rounds: int,
    grammar: str | None,
) -> TaskResult:
    task = ht.task
    sys_prompt = (
        LIR3_SYSTEM_PROMPT if mode == "lir3"
        else LIR_SYSTEM_PROMPT if mode == "lir"
        else PY_SYSTEM_PROMPT
    )
    base_user_msg = {"role": "user", "content": make_user_prompt(task, mode)}
    messages: list[dict[str, str]] = [base_user_msg]
    attempts: list[AttemptResult] = []

    for attempt_idx in range(repair_rounds + 1):
        try:
            resp = backend.generate(sys_prompt, messages, mode=mode, task=task, grammar=grammar)
        except (TimeoutError, OSError, RuntimeError) as exc:
            attempts.append(
                AttemptResult(
                    attempt=attempt_idx + 1,
                    code="",
                    completion_tokens=0,
                    thought_tokens=0,
                    tokens_estimated=False,
                    latency_s=float(getattr(backend, "timeout", 0)),
                    parse_ok=False,
                    verify_ok=False,
                    passed=False,
                    error_stage="api_error",
                    error_codes=["API_ERROR"],
                    feedback=str(exc),
                )
            )
            break

        code = extract_code(resp.text)
        if mode == "lir3":
            p_ok, v_ok, passed, stage, codes, fb = eval_lir3(code, task)
        elif mode == "lir":
            p_ok, v_ok, passed, stage, codes, fb = eval_lir(code, task)
        else:
            p_ok, v_ok, passed, stage, codes, fb = eval_python_strict(code, ht)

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

        messages = [
            base_user_msg,
            {"role": "assistant", "content": code},
            {
                "role": "user",
                "content": f"Your previous output failed ({stage}):\n{fb}\nFix it and output ONLY the corrected code.",
            },
        ]

    return TaskResult(task_id=task.id, mode=mode, attempts=attempts)


def print_hard_report(summaries: list[dict[str, Any]], results: list[TaskResult]) -> None:
    print("\n=== HARD-BENCHMARK-ERGEBNIS ===")
    header = (
        f"{'Mode':<7} {'Parse%':>7} {'Verif%':>7} {'Pass@1':>7} {'PassEnd':>8} "
        f"{'Out#1':>7} {'Thk#1':>7} {'Tot#1':>7} {'Lat(s)':>7}  Errors(#1)"
    )
    print(header)
    print("-" * len(header))
    for s in summaries:
        out_t = s["avg_tokens_attempt1"]
        thk_t = s["avg_thought_tokens_attempt1"]
        tot_t = round(out_t + thk_t, 1)
        errs = ", ".join(f"{k}:{v}" for k, v in s["attempt1_errors"].items()) or "-"
        print(
            f"{s['mode']:<7} {s['parse_ok_pct']:>6.1f}% {s['verify_ok_pct']:>6.1f}% "
            f"{s['pass_at_1_pct']:>6.1f}% {s['pass_final_pct']:>7.1f}% "
            f"{out_t:>7.1f} {thk_t:>7.1f} {tot_t:>7.1f} {s['avg_latency_s']:>7.2f}  {errs}"
        )

    failures = [r for r in results if not r.pass_final]
    if failures:
        print("\n--- Fehlgeschlagene Aufgaben ---")
        for r in failures:
            last = r.attempts[-1]
            print(f"[{r.mode}] {r.task_id} ({last.error_stage}): {last.feedback}")


# =============================================================================
# 3. CLI
# =============================================================================

def run_self_test(tasks: list[HardTask]) -> None:
    failed = 0
    for ht in tasks:
        _, _, passed, stage, codes, fb = eval_python_strict(ht.task.ref_py, ht)
        status = "PASS" if passed else "FAIL"
        print(f"[self-test] {ht.task.id:<25} {status:<4} {fb}")
        if not passed:
            failed += 1
    if failed:
        raise SystemExit(f"Self-Test fehlgeschlagen ({failed} Aufgaben)")
    print(f"\nAlle {len(tasks)} Referenzlösungen & Test-Checker lokal verifiziert.")


def save_results_to_file(out_path_str: str, args: argparse.Namespace, results: list[TaskResult], grammar_text: str | None) -> None:
    if not out_path_str:
        return
    out_path = Path(out_path_str)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summaries = [summarize(results, m) for m in args.modes]
    out_path.write_text(
        json.dumps(
            {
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
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Hard Benchmark: llm-ir-v0.2 vs. Python 3")
    parser.add_argument("--self-test", action="store_true", help="Prüft lokal alle Python-Referenzlösungen ohne API")
    parser.add_argument("--backend", choices=("mock", "llama", "openai", "gemini"), default="gemini")
    parser.add_argument("--modes", nargs="+", choices=("lir", "lir3", "python"), default=["python", "lir3"])
    parser.add_argument("--model", default=os.getenv("BENCH_MODEL", ""))
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--api-key-env", default="")
    parser.add_argument("--grammar-file", default="")
    parser.add_argument("--repair-rounds", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--out", default="eval/results_hard.json")
    args = parser.parse_args()

    tasks = build_hard_tasks()
    if args.tasks:
        wanted = set(args.tasks)
        tasks = [ht for ht in tasks if ht.task.id in wanted]
        if not tasks:
            parser.error(f"Keine passenden Aufgaben für {args.tasks}")

    if args.self_test:
        run_self_test(tasks)
        return

    grammar_text = Path(args.grammar_file).read_text(encoding="utf-8") if args.grammar_file else None

    if args.backend == "mock":
        backend = MockBackend()
    elif args.backend == "llama":
        api_key = os.getenv(args.api_key_env, "") if args.api_key_env else ""
        backend: Backend = OpenAICompatBackend(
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
        backend = OpenAICompatBackend(
            args.base_url,
            args.model,
            os.getenv(args.api_key_env or "OPENAI_API_KEY", ""),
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
            max_tokens=args.max_tokens,
        )

    results: list[TaskResult] = []
    for mode in args.modes:
        for ht in tasks:
            res = run_hard_task(backend, ht, mode, repair_rounds=args.repair_rounds, grammar=grammar_text)
            status = "PASS" if res.pass_at_1 else ("FIXED" if res.pass_final else "FAIL")
            a1 = res.attempts[0]
            print(
                f"[{mode:<6}] {ht.task.id:<24} {status:<5} "
                f"out={a1.completion_tokens:<4} thk={a1.thought_tokens:<4} "
                f"err={','.join(a1.error_codes) or '-'}"
            )
            results.append(res)
            save_results_to_file(args.out, args, results, grammar_text)

    summaries = [summarize(results, m) for m in args.modes]
    print_hard_report(summaries, results)
    save_results_to_file(args.out, args, results, grammar_text)
    if args.out:
        print(f"\nGespeichert nach: {args.out}")


if __name__ == "__main__":
    main()