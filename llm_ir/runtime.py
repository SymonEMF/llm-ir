from __future__ import annotations

from dataclasses import dataclass
import math
import sys
from typing import Any, Callable, Iterable, Union

from llm_ir.parser import (
    ArgRef,
    BinOpExpr,
    Block,
    BoolLit,
    BrTerm,
    CallExpr,
    CastExpr,
    ExprNode,
    ExtCallExpr,
    FloatLit,
    FnType,
    FuncDef,
    FuncRef,
    GetExpr,
    IntLit,
    JmpTerm,
    ListCtor,
    ListLit,
    MapCtor,
    MapLit,
    MatchTerm,
    NewExpr,
    OptCtor,
    PrimType,
    Program,
    RegRef,
    ResCtor,
    RetTerm,
    Span,
    StdCallExpr,
    StrLit,
    StructCtor,
    SumCtor,
    UnitLit,
    UnOpExpr,
    ValExpr,
    ValNode,
    parse,
)
from llm_ir.verifier import verify_or_raise


# =============================================================================
# 1. Runtime-Fehler & Wert-Repräsentation
# =============================================================================

class IRRuntimeError(Exception):
    def __init__(self, message: str, span: Span | None = None) -> None:
        prefix = f"[{span}] " if span is not None else ""
        super().__init__(f"{prefix}{message}")
        self.message = message
        self.span = span


@dataclass(frozen=True)
class UnitVal:
    def __repr__(self) -> str:
        return "()"


UNIT = UnitVal()


@dataclass(frozen=True)
class StructVal:
    type_name: str
    fields: tuple[IRValue, ...]

    def __repr__(self) -> str:
        inner = " ".join(repr(f) for f in self.fields)
        return f"{self.type_name}({inner})"


@dataclass(frozen=True)
class SumVal:
    type_name: str  # "opt" | "res" | "tN"
    tag: int
    fields: tuple[IRValue, ...]

    def __repr__(self) -> str:
        inner = " ".join(repr(f) for f in self.fields)
        return f"{self.type_name}.{self.tag}({inner})"


@dataclass(frozen=True)
class FuncVal:
    name: str

    def __repr__(self) -> str:
        return self.name


class IRMap:
    """Logisch unveränderliche Map (Copy-on-Write für Referenz-Semantik)."""

    __slots__ = ("_data",)

    def __init__(self, data: dict[Any, IRValue]) -> None:
        self._data = data

    @classmethod
    def empty(cls) -> IRMap:
        return cls({})

    @classmethod
    def from_pairs(cls, pairs: Iterable[tuple[Any, IRValue]]) -> IRMap:
        return cls(dict(pairs))

    def get(self, key: Any) -> SumVal:
        if key in self._data:
            return SumVal("opt", 1, (self._data[key],))
        return SumVal("opt", 0, ())

    def set(self, key: Any, val: IRValue) -> IRMap:
        nxt = dict(self._data)
        nxt[key] = val
        return IRMap(nxt)

    def delete(self, key: Any) -> IRMap:
        if key not in self._data:
            return self
        nxt = dict(self._data)
        del nxt[key]
        return IRMap(nxt)

    def keys(self) -> tuple[Any, ...]:
        return tuple(self._data.keys())

    def __len__(self) -> int:
        return len(self._data)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, IRMap) and self._data == other._data

    def __repr__(self) -> str:
        inner = " ".join(f"{k!r}:{v!r}" for k, v in self._data.items())
        return f"{{{inner}}}"


IRValue = Union[
    UnitVal, int, float, bool, str,
    tuple["IRValue", ...], IRMap, StructVal, SumVal, FuncVal,
]
ExtHandler = Callable[..., IRValue]


# --- Konstruktor-Helfer für Host-Code & Tests ---

def ok(val: IRValue) -> SumVal:
    return SumVal("res", 0, (val,))

def err(val: IRValue) -> SumVal:
    return SumVal("res", 1, (val,))

def some(val: IRValue) -> SumVal:
    return SumVal("opt", 1, (val,))

def none() -> SumVal:
    return SumVal("opt", 0, ())


# =============================================================================
# 2. Host-Umgebungen (Standard-I/O & isolierter Test-Puffer)
# =============================================================================

@dataclass
class HostBuffer:
    stdout: list[str]
    stderr: list[str]
    stdin_lines: list[str]
    files: dict[str, str]


def make_stdio_ext() -> dict[str, ExtHandler]:
    def io_print(s: str) -> UnitVal:
        print(s)
        return UNIT

    def io_eprint(s: str) -> UnitVal:
        print(s, file=sys.stderr)
        return UNIT

    def io_read_line() -> SumVal:
        line = sys.stdin.readline()
        if line == "":
            return err("EOF")
        return ok(line.rstrip("\r\n"))

    def io_read_file(path: str) -> SumVal:
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return ok(fh.read())
        except OSError as exc:
            return err(str(exc))

    def io_write_file(path: str, content: str) -> SumVal:
        try:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(content)
            return ok(UNIT)
        except OSError as exc:
            return err(str(exc))

    return {
        "io.print": io_print,
        "io.eprint": io_eprint,
        "io.read_line": io_read_line,
        "io.read_file": io_read_file,
        "io.write_file": io_write_file,
    }


def make_buffered_ext(
    stdin_lines: list[str] | None = None,
    files: dict[str, str] | None = None,
) -> tuple[dict[str, ExtHandler], HostBuffer]:
    buf = HostBuffer(
        stdout=[],
        stderr=[],
        stdin_lines=list(stdin_lines or []),
        files=dict(files or {}),
    )

    def io_print(s: str) -> UnitVal:
        buf.stdout.append(s)
        return UNIT

    def io_eprint(s: str) -> UnitVal:
        buf.stderr.append(s)
        return UNIT

    def io_read_line() -> SumVal:
        if not buf.stdin_lines:
            return err("EOF")
        return ok(buf.stdin_lines.pop(0))

    def io_read_file(path: str) -> SumVal:
        if path not in buf.files:
            return err(f"file not found: {path}")
        return ok(buf.files[path])

    def io_write_file(path: str, content: str) -> SumVal:
        buf.files[path] = content
        return ok(UNIT)

    handlers: dict[str, ExtHandler] = {
        "io.print": io_print,
        "io.eprint": io_eprint,
        "io.read_line": io_read_line,
        "io.read_file": io_read_file,
        "io.write_file": io_write_file,
    }
    return handlers, buf


# =============================================================================
# 3. Interpreter
# =============================================================================

def _trunc_div(a: int, b: int, span: Span) -> int:
    if b == 0:
        raise IRRuntimeError("Ganzzahldivision durch 0", span)
    q = abs(a) // abs(b)
    return -q if (a < 0) ^ (b < 0) else q


def _trunc_rem(a: int, b: int, span: Span) -> int:
    if b == 0:
        raise IRRuntimeError("Ganzzahl-Modulo durch 0", span)
    q = _trunc_div(a, b, span)
    return a - q * b


def _clamp_slice(length: int, start: int, end: int) -> tuple[int, int]:
    s = max(0, min(start, length))
    e = max(s, min(end, length))
    return s, e


class Interpreter:
    def __init__(
        self,
        program: Program,
        ext_handlers: dict[str, ExtHandler] | None = None,
        ext_registry: dict[str, FnType] | None = None,
        *,
        verify: bool = True,
        max_steps: int = 1_000_000,
        max_depth: int = 256,
    ) -> None:
        if verify:
            verify_or_raise(program, ext_registry)
        self.program = program
        self.funcs: dict[str, FuncDef] = {fn.name: fn for fn in program.funcs}
        self.blocks: dict[str, dict[str, Block]] = {
            fn.name: {b.name: b for b in fn.blocks} for fn in program.funcs
        }
        self.ext_handlers = make_stdio_ext() if ext_handlers is None else ext_handlers
        self.max_steps = max_steps
        self.max_depth = max_depth
        self.steps = 0

    def call(self, func_name: str, *args: IRValue) -> IRValue:
        self.steps = 0
        return self._exec_func(func_name, args, depth=0, call_span=None)

    def _tick(self, span: Span) -> None:
        self.steps += 1
        if self.steps > self.max_steps:
            raise IRRuntimeError(f"Ausführungslimit ({self.max_steps} Schritte) überschritten", span)

    def _exec_func(
        self,
        func_name: str,
        args: tuple[IRValue, ...],
        depth: int,
        call_span: Span | None,
    ) -> IRValue:
        if depth > self.max_depth:
            raise IRRuntimeError(f"Rekursionstiefe ({self.max_depth}) überschritten", call_span)
        if func_name not in self.funcs:
            raise IRRuntimeError(f"Unbekannte Funktion '{func_name}'", call_span)

        fn = self.funcs[func_name]
        if len(args) != len(fn.params):
            raise IRRuntimeError(
                f"Funktion '{func_name}' erwartet {len(fn.params)} Argument(e), erhalten {len(args)}",
                call_span,
            )

        arg_env: dict[str, IRValue] = {
            p.name: val for p, val in zip(fn.params, args)
        }
        reg_env: dict[str, IRValue] = {}
        block_map = self.blocks[func_name]
        cur_block = fn.blocks[0]

        while True:
            for instr in cur_block.instrs:
                self._tick(instr.span)
                reg_env[instr.target] = self._eval_expr(
                    instr.expr, instr.span, arg_env, reg_env, depth
                )

            term = cur_block.terminator
            self._tick(term.span)

            if isinstance(term, RetTerm):
                return self._eval_val(term.value, arg_env, reg_env)

            if isinstance(term, JmpTerm):
                next_args = tuple(
                    self._eval_val(a, arg_env, reg_env) for a in (term.target.args or ())
                )
                cur_block = self._transition(block_map[term.target.block], next_args, reg_env)
                continue

            if isinstance(term, BrTerm):
                cond = self._eval_val(term.cond, arg_env, reg_env)
                tgt = term.if_true if cond else term.if_false
                next_args = tuple(
                    self._eval_val(a, arg_env, reg_env) for a in (tgt.args or ())
                )
                cur_block = self._transition(block_map[tgt.block], next_args, reg_env)
                continue

            if isinstance(term, MatchTerm):
                scrut = self._eval_val(term.scrutinee, arg_env, reg_env)
                if not isinstance(scrut, SumVal):
                    raise IRRuntimeError(f"match erhielt Nicht-SumVal: {scrut!r}", term.span)

                chosen = next((a for a in term.arms if a.tag == scrut.tag), None)
                if chosen is None:
                    chosen = next((a for a in term.arms if a.tag is None), None)
                if chosen is None:
                    raise IRRuntimeError(f"Kein match-Arm für Tag {scrut.tag}", term.span)

                if chosen.tag is not None and chosen.target.args is None:
                    next_args = scrut.fields
                else:
                    next_args = tuple(
                        self._eval_val(a, arg_env, reg_env)
                        for a in (chosen.target.args or ())
                    )
                cur_block = self._transition(block_map[chosen.target.block], next_args, reg_env)
                continue

            raise IRRuntimeError(f"Unbekannter Terminator: {term!r}", cur_block.span)

    @staticmethod
    def _transition(
        dst: Block,
        next_args: tuple[IRValue, ...],
        reg_env: dict[str, IRValue],
    ) -> Block:
        for param, val in zip(dst.params, next_args):
            reg_env[param.name] = val
        return dst

    # --- Auswertung von Werten & Ausdrücken ---

    def _eval_val(
        self,
        val: ValNode,
        arg_env: dict[str, IRValue],
        reg_env: dict[str, IRValue],
    ) -> IRValue:
        if isinstance(val, RegRef):
            return reg_env[val.name]
        if isinstance(val, ArgRef):
            return arg_env[val.name]
        if isinstance(val, FuncRef):
            return FuncVal(val.name)
        if isinstance(val, (IntLit, FloatLit, BoolLit, StrLit)):
            return val.value
        if isinstance(val, UnitLit):
            return UNIT
        if isinstance(val, ListLit):
            return tuple(self._eval_val(item, arg_env, reg_env) for item in val.items)
        if isinstance(val, MapLit):
            return IRMap.from_pairs(
                (self._eval_val(k, arg_env, reg_env), self._eval_val(v, arg_env, reg_env))
                for k, v in val.entries
            )
        raise IRRuntimeError(f"Unbekannter Wert-Knoten: {val!r}")

    def _eval_expr(
        self,
        expr: ExprNode,
        span: Span,
        arg_env: dict[str, IRValue],
        reg_env: dict[str, IRValue],
        depth: int,
    ) -> IRValue:
        if isinstance(expr, ValExpr):
            return self._eval_val(expr.value, arg_env, reg_env)

        if isinstance(expr, BinOpExpr):
            l: Any = self._eval_val(expr.left, arg_env, reg_env)
            r: Any = self._eval_val(expr.right, arg_env, reg_env)
            return self._eval_binop(expr.op, l, r, span)

        if isinstance(expr, UnOpExpr):
            v: Any = self._eval_val(expr.operand, arg_env, reg_env)
            if expr.op == "negi":
                return -int(v)
            if expr.op == "negf":
                return -float(v)
            if expr.op == "not":
                return not bool(v)
            raise IRRuntimeError(f"Unbekannter unärer Operator '{expr.op}'", span)

        if isinstance(expr, CastExpr):
            v = self._eval_val(expr.value, arg_env, reg_env)
            return self._eval_cast(expr.target_type, v, span)

        if isinstance(expr, CallExpr):
            callee = self._eval_val(expr.callee, arg_env, reg_env)
            if not isinstance(callee, FuncVal):
                raise IRRuntimeError(f"call auf Nicht-Funktion: {callee!r}", span)
            args = tuple(self._eval_val(a, arg_env, reg_env) for a in expr.args)
            return self._exec_func(callee.name, args, depth + 1, span)

        if isinstance(expr, StdCallExpr):
            args = tuple(self._eval_val(a, arg_env, reg_env) for a in expr.args)
            return self._eval_std(expr.name, args, depth, span)

        if isinstance(expr, ExtCallExpr):
            fqn = f"{expr.namespace}.{expr.name}"
            if fqn not in self.ext_handlers:
                raise IRRuntimeError(f"Kein Host-Handler registriert für 'ext {fqn}'", span)
            args = tuple(self._eval_val(a, arg_env, reg_env) for a in expr.args)
            return self.ext_handlers[fqn](*args)

        if isinstance(expr, NewExpr):
            args = tuple(self._eval_val(a, arg_env, reg_env) for a in expr.args)
            ctor = expr.ctor
            if isinstance(ctor, StructCtor):
                return StructVal(ctor.type_name, args)
            if isinstance(ctor, SumCtor):
                return SumVal(ctor.type_name, ctor.tag, args)
            if isinstance(ctor, OptCtor):
                return SumVal("opt", ctor.tag, args)
            if isinstance(ctor, ResCtor):
                return SumVal("res", ctor.tag, args)
            if isinstance(ctor, ListCtor):
                return args
            if isinstance(ctor, MapCtor):
                return IRMap.empty()
            raise IRRuntimeError(f"Unbekannter Konstruktor: {ctor!r}", span)

        if isinstance(expr, GetExpr):
            tgt = self._eval_val(expr.target, arg_env, reg_env)
            if not isinstance(tgt, StructVal):
                raise IRRuntimeError(f"get auf Nicht-Struct: {tgt!r}", span)
            return tgt.fields[expr.index]

        raise IRRuntimeError(f"Unbekannter Ausdruck: {expr!r}", span)

    @staticmethod
    def _eval_binop(op: str, l: Any, r: Any, span: Span) -> IRValue:
        if op == "+i": return l + r
        if op == "-i": return l - r
        if op == "*i": return l * r
        if op == "/i": return _trunc_div(l, r, span)
        if op == "%i": return _trunc_rem(l, r, span)

        if op == "+f": return l + r
        if op == "-f": return l - r
        if op == "*f": return l * r
        if op == "/f":
            if r == 0.0:
                raise IRRuntimeError("Gleitkommadivision durch 0.0", span)
            return l / r

        if op in ("==i", "==f", "==s", "==b"): return l == r
        if op in ("!=i", "!=f", "!=s", "!=b"): return l != r
        if op in ("<i", "<f"): return l < r
        if op in ("<=i", "<=f"): return l <= r
        if op in (">i", ">f"): return l > r
        if op in (">=i", ">=f"): return l >= r

        if op == "&&": return l and r
        if op == "||": return l or r
        raise IRRuntimeError(f"Unbekannter binärer Operator '{op}'", span)

    @staticmethod
    def _eval_cast(target: object, val: IRValue, span: Span) -> IRValue:
        if not isinstance(target, PrimType):
            return val  # Identitäts-Cast
        if target.name == "i":
            if isinstance(val, bool):
                return 1 if val else 0
            if isinstance(val, float):
                if not math.isfinite(val):
                    raise IRRuntimeError(f"cast i auf nicht-endlichen Float: {val}", span)
                return int(val)
            return int(val)  # type: ignore[arg-type]
        if target.name == "f":
            return float(val)  # type: ignore[arg-type]
        if target.name == "b":
            return bool(val)
        if target.name == "s":
            if isinstance(val, bool):
                return "true" if val else "false"
            return str(val)
        return val

    def _eval_std(
        self,
        name: str,
        args: tuple[Any, ...],
        depth: int,
        span: Span,
    ) -> IRValue:
        # --- Strings ---
        if name == "str_cat":
            return args[0] + args[1]
        if name == "str_split":
            s, sep = args
            return tuple(s) if sep == "" else tuple(s.split(sep))
        if name == "str_slice":
            s, start, end = args
            lo, hi = _clamp_slice(len(s), start, end)
            return s[lo:hi]
        if name == "str_cmp":
            a, b = args
            return -1 if a < b else (1 if a > b else 0)
        if name == "parse_int":
            raw: str = args[0]
            if "_" in raw:
                return err(f"invalid int: {raw!r}")
            try:
                return ok(int(raw))
            except ValueError:
                return err(f"invalid int: {raw!r}")
        if name == "parse_float":
            raw = args[0]
            if "_" in raw:
                return err(f"invalid float: {raw!r}")
            try:
                fval = float(raw)
            except ValueError:
                return err(f"invalid float: {raw!r}")
            if not math.isfinite(fval):
                return err(f"non-finite float: {raw!r}")
            return ok(fval)

        # --- Bitwise ---
        if name == "band": return args[0] & args[1]
        if name == "bor":  return args[0] | args[1]
        if name == "bxor": return args[0] ^ args[1]
        if name == "shl":
            if args[1] < 0 or args[1] > 63:
                raise IRRuntimeError(f"Ungültige Shift-Weite: {args[1]}", span)
            return args[0] << args[1]
        if name == "shr":
            if args[1] < 0 or args[1] > 63:
                raise IRRuntimeError(f"Ungültige Shift-Weite: {args[1]}", span)
            return args[0] >> args[1]

        # --- Collections ---
        if name == "len":
            return len(args[0])
        if name == "list_get":
            xs, idx = args
            if 0 <= idx < len(xs):
                return some(xs[idx])
            return none()
        if name == "list_push":
            xs, item = args
            return xs + (item,)
        if name == "list_slice":
            xs, start, end = args
            lo, hi = _clamp_slice(len(xs), start, end)
            return xs[lo:hi]
        if name == "map_get":
            return args[0].get(args[1])
        if name == "map_set":
            return args[0].set(args[1], args[2])
        if name == "map_del":
            return args[0].delete(args[1])
        if name == "map_keys":
            return args[0].keys()

        # --- Higher-Order ---
        if name == "map":
            fn_val, xs = args
            return tuple(
                self._exec_func(fn_val.name, (item,), depth + 1, span) for item in xs
            )
        if name == "fil":
            fn_val, xs = args
            return tuple(
                item for item in xs
                if self._exec_func(fn_val.name, (item,), depth + 1, span)
            )
        if name == "red":
            fn_val, xs, acc = args
            for item in xs:
                acc = self._exec_func(fn_val.name, (acc, item), depth + 1, span)
            return acc

        raise IRRuntimeError(f"Unbekannte Standardfunktion 'std.{name}'", span)


def run_source(
    source: str,
    entry: str,
    *args: IRValue,
    ext_handlers: dict[str, ExtHandler] | None = None,
    max_steps: int = 1_000_000,
) -> IRValue:
    prog = parse(source)
    interp = Interpreter(prog, ext_handlers=ext_handlers, max_steps=max_steps)
    return interp.call(entry, *args)


# =============================================================================
# 4. End-to-End-Tests (Pipeline, Schleife, Budget-Schutz)
# =============================================================================

if __name__ == "__main__":
    PRICE_PIPELINE = """\
T t0 { s f }
E t1 { 0:() 1:(f) 2:(f) }
F f0 (a0:t0) -> b {
b0:
r0 = get a0.1
r1 = >f r0 10.0
ret r1
}
F f1 (a0:t0) -> f {
b0:
r0 = get a0.1
r1 = *f r0 1.19
ret r1
}
F f2 (a0:f a1:f) -> f {
b0:
r0 = +f a0 a1
ret r0
}
F f3 (a0:[t0] a1:t1) -> res<f s> {
b0:
r0 = std.fil(f0 a0)
r1 = std.map(f1 r0)
r2 = std.red(f2 r1 0.0)
match a1 { 0:b1 1:b2 2:b3 }
b1:
r3 = new res<f s>.0(r2)
ret r3
b2(r4:f):
r5 = -f r2 r4
jmp b4(r5)
b3(r6:f):
r7 = *f r2 r6
jmp b4(r7)
b4(r8:f):
r9 = <f r8 0.0
br r9 b5 b6
b5:
r10 = new res<f s>.1("negative total")
ret r10
b6:
r11 = new res<f s>.0(r8)
ret r11
}
F f4 (a0:[t0] a1:t1) -> u {
b0:
r0 = call f3(a0 a1)
match r0 { 0:b1 1:b2 }
b1(r1:f):
r2 = cast s r1
r3 = ext io.print(r2)
ret ()
b2(r4:s):
r5 = ext io.eprint(r4)
ret ()
}
"""

    LOOP_FACTORIAL = """\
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
}
"""

    INFINITE_LOOP = """\
F f0 () -> i {
b0:
jmp b1(0)
b1(r0:i):
r1 = +i r0 1
jmp b1(r1)
}
"""

    # Test 1: Vollständige Preis-Pipeline mit allen 3 Discount-Varianten
    handlers, buf = make_buffered_ext()
    interp = Interpreter(parse(PRICE_PIPELINE), ext_handlers=handlers)
    items = (
        StructVal("t0", ("Kaffee", 5.0)),   # gefiltert
        StructVal("t0", ("Buch", 20.0)),    # 23.8
        StructVal("t0", ("Lampe", 30.0)),   # 35.7 -> Summe 59.5
    )

    interp.call("f4", items, SumVal("t1", 0, ()))          # kein Rabatt -> 59.5
    interp.call("f4", items, SumVal("t1", 1, (100.0,)))    # Fixrabatt -> Fehler
    interp.call("f4", items, SumVal("t1", 2, (0.5,)))      # 50 % -> 29.75

    assert len(buf.stdout) == 2 and math.isclose(float(buf.stdout[0]), 59.5)
    assert math.isclose(float(buf.stdout[1]), 29.75)
    assert buf.stderr == ["negative total"]
    print(f"PASS: PRICE_PIPELINE -> stdout={buf.stdout}, stderr={buf.stderr}")

    # Test 2: Schleife über Block-Parameter (5! = 120)
    res = run_source(LOOP_FACTORIAL, "f0", 5)
    assert res == 120, f"Erwartet 120, erhalten {res}"
    print(f"PASS: LOOP_FACTORIAL(5) = {res}")

    # Test 3: Budget-Schutz gegen Endlosschleifen
    try:
        run_source(INFINITE_LOOP, "f0", max_steps=1000)
        raise AssertionError("Endlosschleife wurde nicht abgebrochen")
    except IRRuntimeError as exc:
        print(f"PASS: INFINITE_LOOP gestoppt -> {exc}")