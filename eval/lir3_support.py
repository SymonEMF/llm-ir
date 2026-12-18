from __future__ import annotations

import re
from typing import TYPE_CHECKING

from llm_ir import (
    IRParseError,
    IRRuntimeError,
    IRVerifyError,
    Interpreter,
    make_buffered_ext,
    parse,
)
from llm_ir.v3_compiler import V3CompileError, compile_v3
from llm_ir.v3_parser import V3ParseError

if TYPE_CHECKING:
    from eval.benchmark import Task


LIR3_SYSTEM_PROMPT = """\
You emit ONLY valid llm-ir-v0.3 code. No prose, no comments, no markdown fences.

Core syntax:
- Types: u (unit), i (int64), f (float64), b (bool), s (string), [T], {K:V} (K in i|s|b), opt<T>, res<T, E>, fn(T1, T2 -> R), tN.
- Declarations (before all functions):
  T t0 { T0, T1 }
  E t0 { 0:(...), 1:(...) }  (tags contiguous starting at 0)
- Functions (entry function MUST be the first function, named f0; helpers f1, f2, ...):
  fn f0(a0:T0, a1:T1) -> R {
  ...
  }
- Statements & scoping:
  - x = expr  or  x: T = expr  (first assignment declares x; re-assignment must keep type T; no shadowing of outer vars or params; variables are block-scoped, so declare before if/while/for/match if used after).
  - ret expr | break | continue | expr
  - if cond { ... } else if cond2 { ... } else { ... }
  - while cond { ... }
  - for i in a..b { ... }   (half-open int range [a, b))
  - for x in xs { ... }     (xs is [T] or s; for s, x is a 1-char string)
  - match val { ... } with arms `pattern => { ... }` or `pattern => simple_stmt`:
    * opt<T>: some(v) => ..., none => ...
    * res<T, E>: ok(v) => ..., err(e) => ...
    * E-type: 0(a, b) => ..., 1 => ... (0-field variant needs no parens)
    * Wildcard `_ => ...` must be last. Match must be exhaustive.
- Expressions & operators:
  - Precedence: `??` (opt coalesce, lazy) < `||` < `&&` (short-circuit) < `== != < <= > >=` < `+ -` < `* / %` < unary `- !` < postfix `() [] . ?`.
  - `+` works on i, f, s (concat). `/` and `%` on i truncate toward zero. `< <= > >=` work on i, f, s. `== !=` work on i, f, s, b.
  - Float literals need a decimal point (e.g. 0.5, 10.0).
  - Indexing/slicing: s[i] -> s (1 char or "" if OOB), xs[i] -> opt<T>, m[k] -> opt<V>, x[a..b] -> slice (clamped).
  - Struct field: x.0, x.1. Struct ctor: t0(a, b). Sum ctor: t0.1(v) or t0.0 (if 0 fields).
  - Constructors: ok(v), err(e), some(v), none, [a, b], {k: v}. Empty [] and {} need type context (e.g. xs: [i] = [], m: {s:i} = {}, or ret ok([])).
  - Postfix `?`: unwraps res<T, E> (inside fn -> res<R, E>) or opt<T> (inside fn -> opt<R>) with early return on err/none.
- Builtins:
  - len([T]|{K:V}|s)->i, push([T], T)->[T], last([T])->opt<T>, pop([T])->[T], remove([T], T)->[T] (T in i|f|s|b)
  - set({K:V}, K, V)->{K:V}, del({K:V}, K)->{K:V}, has({K:V}, K)->b, keys({K:V})->[K]
  - split(s, s)->[s], cmp(s, s)->i, is_digit(s)->b, starts_with(s, s)->b, parse_i(s)->res<i, s>, parse_f(s)->res<f, s>
  - Casts: int(x), float(x), bool(x), str(x) (allowed: i<->f, i<->b, i/f/b->s)
  - HOFs: map(fn, xs), fil(fn, xs), red(fn, xs, init)
  - Bitwise: band(i, i), bor(i, i), bxor(i, i), shl(i, i), shr(i, i)
  - Host: io.print(s)->u, io.eprint(s)->u
"""

LIR3_TRAIN_SYSTEM_PROMPT = """\
You are an llm-ir-v0.3 compiler target. Output ONLY valid, flat (no indentation, no blank lines, no comments) llm-ir-v0.3 code matching the requested signature.
Types: u, i, f, b, s, [T], {K:V}, opt<T>, res<T, E>, fn(... -> R), T/E decls.
Values are immutable: assign results of push/pop/remove/set/del back (e.g. xs = push(xs, v)).
Use `?` to propagate res/opt, `ok_or(opt, err)?` to convert opt to res, and `??` for opt fallback.\
"""

_SIG_RE = re.compile(r"^F\s+(\w+)\s*\(([^)]*)\)\s*->\s*(.+)$")
_RES_RE = re.compile(r"res<(\S+)\s+(\S+)>")


def to_v3_signature(ir_sig: str) -> str:
    m = _SIG_RE.match(ir_sig.strip())
    if not m:
        return ir_sig
    fname, raw_params, rest = m.groups()
    params = ", ".join(raw_params.split())
    rest_v3 = _RES_RE.sub(r"res<\1, \2>", rest)
    return f"fn {fname}({params}) -> {rest_v3}"


def make_lir3_user_prompt(task: Task) -> str:
    extra = f"\n{task.extra_ir_spec}" if task.extra_ir_spec else ""
    return (
        f"Task: {task.description}\n"
        f"Signature: {to_v3_signature(task.ir_signature)}{extra}\n"
        f"Output ONLY the llm-ir-v0.3 program."
    )


def eval_lir3(code: str, task: Task) -> tuple[bool, bool, bool, str | None, list[str], str]:
    try:
        v2_code = compile_v3(code, verify_backend=True)
    except V3ParseError as exc:
        return False, False, False, "parse", ["PARSE"], str(exc)
    except V3CompileError as exc:
        codes = [d.code for d in exc.diagnostics]
        msg = "\n".join(str(d) for d in exc.diagnostics)
        return True, False, False, "verify", codes, msg
    except (IRParseError, IRVerifyError) as exc:
        return True, False, False, "verify", ["BACKEND_BUG"], f"v0.2-Backend-Fehler:\n{exc}"

    prog = parse(v2_code)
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