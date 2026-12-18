from __future__ import annotations

from llm_ir.parser import (
    FnType,
    ListType,
    MapType,
    NamedType,
    OptType,
    PrimType,
    ResType,
    TypeNode,
)
from llm_ir.v3_compiler import _escape_v2_str, _fmt_v2_float
from llm_ir.v3_parser import (
    V3AssignStmt,
    V3AttrExpr,
    V3BinaryExpr,
    V3BoolLit,
    V3BreakStmt,
    V3CallExpr,
    V3ContinueStmt,
    V3DeclNode,
    V3ErrExpr,
    V3Expr,
    V3ExprStmt,
    V3FieldExpr,
    V3FloatLit,
    V3ForIterStmt,
    V3ForRangeStmt,
    V3FuncDef,
    V3IfStmt,
    V3IndexExpr,
    V3IntLit,
    V3ListLit,
    V3MapLit,
    V3MatchStmt,
    V3NoneLit,
    V3OkExpr,
    V3Pattern,
    V3Program,
    V3RetStmt,
    V3SliceExpr,
    V3SomeExpr,
    V3Stmt,
    V3StrLit,
    V3StructDef,
    V3SumDef,
    V3TryExpr,
    V3UnaryExpr,
    V3UnitLit,
    V3VarExpr,
    V3WhileStmt,
    parse_v3,
)

_SIMPLE_STMTS = (V3AssignStmt, V3RetStmt, V3BreakStmt, V3ContinueStmt, V3ExprStmt)

_BIN_PREC: dict[str, int] = {
    "??": 0,
    "||": 1,
    "&&": 2,
    "==": 3, "!=": 3, "<": 3, "<=": 3, ">": 3, ">=": 3,
    "+": 4, "-": 4,
    "*": 5, "/": 5, "%": 5,
}


def fmt_v3_type(t: TypeNode) -> str:
    if isinstance(t, PrimType):
        return t.name
    if isinstance(t, NamedType):
        return t.name
    if isinstance(t, ListType):
        return f"[{fmt_v3_type(t.elem)}]"
    if isinstance(t, MapType):
        return f"{{{fmt_v3_type(t.key)}:{fmt_v3_type(t.val)}}}"
    if isinstance(t, OptType):
        return f"opt<{fmt_v3_type(t.inner)}>"
    if isinstance(t, ResType):
        return f"res<{fmt_v3_type(t.ok)}, {fmt_v3_type(t.err)}>"
    if isinstance(t, FnType):
        if t.params:
            ps = ", ".join(fmt_v3_type(p) for p in t.params)
            return f"fn({ps} -> {fmt_v3_type(t.ret)})"
        return f"fn(-> {fmt_v3_type(t.ret)})"
    raise TypeError(f"Unbekannter Typ: {t!r}")


def _expr_prec(expr: V3Expr) -> int:
    if isinstance(expr, V3BinaryExpr):
        return _BIN_PREC[expr.op]
    if isinstance(expr, V3UnaryExpr):
        return 6
    if isinstance(expr, (V3CallExpr, V3IndexExpr, V3SliceExpr, V3FieldExpr, V3AttrExpr, V3TryExpr)):
        return 7
    return 8


def fmt_v3_expr(expr: V3Expr, min_prec: int = 0) -> str:
    prec = _expr_prec(expr)
    if isinstance(expr, V3IntLit):
        s = str(expr.value)
    elif isinstance(expr, V3FloatLit):
        s = _fmt_v2_float(expr.value)
    elif isinstance(expr, V3BoolLit):
        s = "true" if expr.value else "false"
    elif isinstance(expr, V3StrLit):
        s = _escape_v2_str(expr.value)
    elif isinstance(expr, V3UnitLit):
        s = "()"
    elif isinstance(expr, V3NoneLit):
        s = "none"
    elif isinstance(expr, V3VarExpr):
        s = expr.name
    elif isinstance(expr, V3OkExpr):
        s = f"ok({fmt_v3_expr(expr.value)})"
    elif isinstance(expr, V3ErrExpr):
        s = f"err({fmt_v3_expr(expr.value)})"
    elif isinstance(expr, V3SomeExpr):
        s = f"some({fmt_v3_expr(expr.value)})"
    elif isinstance(expr, V3ListLit):
        s = "[" + ", ".join(fmt_v3_expr(it) for it in expr.items) + "]"
    elif isinstance(expr, V3MapLit):
        s = "{" + ", ".join(f"{fmt_v3_expr(k)}: {fmt_v3_expr(v)}" for k, v in expr.entries) + "}"
    elif isinstance(expr, V3UnaryExpr):
        s = f"{expr.op}{fmt_v3_expr(expr.operand, 6)}"
    elif isinstance(expr, V3BinaryExpr):
        p = _BIN_PREC[expr.op]
        l_min = p + 1 if p == 3 else p
        r_min = p + 1
        s = f"{fmt_v3_expr(expr.left, l_min)} {expr.op} {fmt_v3_expr(expr.right, r_min)}"
    elif isinstance(expr, V3CallExpr):
        args = ", ".join(fmt_v3_expr(a) for a in expr.args)
        s = f"{fmt_v3_expr(expr.callee, 7)}({args})"
    elif isinstance(expr, V3IndexExpr):
        s = f"{fmt_v3_expr(expr.target, 7)}[{fmt_v3_expr(expr.index)}]"
    elif isinstance(expr, V3SliceExpr):
        s = f"{fmt_v3_expr(expr.target, 7)}[{fmt_v3_expr(expr.start)}..{fmt_v3_expr(expr.end)}]"
    elif isinstance(expr, V3FieldExpr):
        s = f"{fmt_v3_expr(expr.target, 7)}.{expr.index}"
    elif isinstance(expr, V3AttrExpr):
        s = f"{fmt_v3_expr(expr.target, 7)}.{expr.attr}"
    elif isinstance(expr, V3TryExpr):
        s = f"{fmt_v3_expr(expr.operand, 7)}?"
    else:
        raise TypeError(f"Unbekannter Ausdruck: {expr!r}")

    return f"({s})" if prec < min_prec else s


def _fmt_pattern(pat: V3Pattern) -> str:
    if pat.kind == "wild":
        return "_"
    if pat.kind == "none":
        return "none"
    if pat.kind in ("ok", "err", "some"):
        return f"{pat.kind}({pat.bindings[0]})"
    assert pat.tag is not None
    if pat.bindings:
        return f"{pat.tag}({', '.join(pat.bindings)})"
    return str(pat.tag)


def _fmt_simple(st: V3Stmt) -> str:
    if isinstance(st, V3RetStmt):
        return f"ret {fmt_v3_expr(st.value)}"
    if isinstance(st, V3BreakStmt):
        return "break"
    if isinstance(st, V3ContinueStmt):
        return "continue"
    if isinstance(st, V3AssignStmt):
        if st.typ is not None:
            return f"{st.name}: {fmt_v3_type(st.typ)} = {fmt_v3_expr(st.value)}"
        return f"{st.name} = {fmt_v3_expr(st.value)}"
    if isinstance(st, V3ExprStmt):
        return fmt_v3_expr(st.expr)
    raise TypeError(f"Kein Simple-Stmt: {st!r}")


def _fmt_block(stmts: tuple[V3Stmt, ...]) -> str:
    if not stmts:
        return "{}"
    if len(stmts) == 1 and isinstance(stmts[0], _SIMPLE_STMTS):
        return f"{{ {_fmt_simple(stmts[0])} }}"
    lines = "\n".join(_fmt_stmt(s) for s in stmts)
    return f"{{\n{lines}\n}}"


def _fmt_stmt(st: V3Stmt) -> str:
    if isinstance(st, _SIMPLE_STMTS):
        return _fmt_simple(st)
    if isinstance(st, V3IfStmt):
        base = f"if {fmt_v3_expr(st.cond)} {_fmt_block(st.then_body)}"
        if not st.else_body:
            return base
        if len(st.else_body) == 1 and isinstance(st.else_body[0], V3IfStmt):
            return f"{base} else {_fmt_stmt(st.else_body[0])}"
        return f"{base} else {_fmt_block(st.else_body)}"
    if isinstance(st, V3WhileStmt):
        return f"while {fmt_v3_expr(st.cond)} {_fmt_block(st.body)}"
    if isinstance(st, V3ForRangeStmt):
        return f"for {st.var} in {fmt_v3_expr(st.start)}..{fmt_v3_expr(st.end)} {_fmt_block(st.body)}"
    if isinstance(st, V3ForIterStmt):
        return f"for {st.var} in {fmt_v3_expr(st.iterable)} {_fmt_block(st.body)}"
    if isinstance(st, V3MatchStmt):
        arms: list[str] = []
        for arm in st.arms:
            p = _fmt_pattern(arm.pattern)
            if len(arm.body) == 1 and isinstance(arm.body[0], _SIMPLE_STMTS):
                arms.append(f"{p} => {_fmt_simple(arm.body[0])}")
            else:
                arms.append(f"{p} => {_fmt_block(arm.body)}")
        return f"match {fmt_v3_expr(st.scrutinee)} {{\n" + "\n".join(arms) + "\n}"
    raise TypeError(f"Unbekanntes Statement: {st!r}")


def _fmt_decl(decl: V3DeclNode) -> str:
    if isinstance(decl, V3StructDef):
        if not decl.fields:
            return f"T {decl.name} {{ }}"
        return f"T {decl.name} {{ {', '.join(fmt_v3_type(f) for f in decl.fields)} }}"
    assert isinstance(decl, V3SumDef)
    vs = ", ".join(
        f"{v.tag}:({', '.join(fmt_v3_type(f) for f in v.fields)})"
        for v in decl.variants
    )
    return f"E {decl.name} {{ {vs} }}"


def _fmt_func(fn: V3FuncDef) -> str:
    ps = ", ".join(f"{p.name}:{fmt_v3_type(p.typ)}" for p in fn.params)
    return f"fn {fn.name}({ps}) -> {fmt_v3_type(fn.ret_type)} {_fmt_block(fn.body)}"


def format_v3_program(prog: V3Program) -> str:
    lines: list[str] = []
    for d in prog.decls:
        lines.append(_fmt_decl(d))
    for fn in prog.funcs:
        lines.append(_fmt_func(fn))
    return "\n".join(lines) + "\n"


def format_v3(source: str) -> str:
    return format_v3_program(parse_v3(source))


if __name__ == "__main__":
    from llm_ir.v3_compiler import compile_v3

    SAMPLE = """\
T t0 { i i }
E t1 { 0:(i) 1:() }

fn f1(x: i) -> i {
  ret x + 1
}

fn f0(a0: [i]) -> res<i, s> {
  acc = 0
  for v in a0 {
    if v > 0 {
      acc = acc + f1(v)
    }
  }
  ret ok(acc)
}
"""
    canon = format_v3(SAMPLE)
    assert format_v3(canon) == canon, "Formatter nicht idempotent"
    compile_v3(canon, verify_backend=True)
    print("PASS: format_v3 idempotent & compile_v3 ok\n---\n" + canon)