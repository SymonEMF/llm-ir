from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from llm_ir.parser import (
    FnType,
    ListType,
    MapType,
    NamedType,
    OptType,
    PrimType,
    ResType,
    Span,
    TypeNode,
    parse as parse_v2,
)
from llm_ir.v3_parser import (
    V3AssignStmt,
    V3AttrExpr,
    V3BinaryExpr,
    V3BoolLit,
    V3BreakStmt,
    V3CallExpr,
    V3ContinueStmt,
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
from llm_ir.verifier import (
    DEFAULT_EXT_REGISTRY,
    Diagnostic,
    fmt_type,
    verify_or_raise,
)


class V3CompileError(Exception):
    def __init__(self, diagnostics: list[Diagnostic]) -> None:
        self.diagnostics = diagnostics
        summary = "\n".join(str(d) for d in diagnostics)
        super().__init__(f"{len(diagnostics)} v0.3-Kompilierfehler:\n{summary}")


_U = PrimType("u")
_I = PrimType("i")
_F = PrimType("f")
_B = PrimType("b")
_S = PrimType("s")

_VALID_MAP_KEYS = frozenset({_I, _S, _B})
_EQ_TYPES = frozenset({_I, _F, _S, _B})
_ORD_TYPES = frozenset({_I, _F, _S})
_ALLOWED_CASTS: frozenset[tuple[TypeNode, TypeNode]] = frozenset({
    (_I, _F), (_F, _I),
    (_I, _B), (_B, _I),
    (_I, _S), (_F, _S), (_B, _S),
})
_CAST_BUILTINS: dict[str, TypeNode] = {"int": _I, "float": _F, "bool": _B, "str": _S}

_MONO_BUILTINS: dict[str, tuple[str, tuple[TypeNode, ...], TypeNode]] = {
    "split":   ("str_split",   (_S, _S), ListType(_S)),
    "cmp":     ("str_cmp",     (_S, _S), _I),
    "parse_i": ("parse_int",   (_S,),    ResType(_I, _S)),
    "parse_f": ("parse_float", (_S,),    ResType(_F, _S)),
    "band":    ("band",        (_I, _I), _I),
    "bor":     ("bor",         (_I, _I), _I),
    "bxor":    ("bxor",        (_I, _I), _I),
    "shl":     ("shl",         (_I, _I), _I),
    "shr":     ("shr",         (_I, _I), _I),
}


# =============================================================================
# 1. Hilfsfunktionen (Formatierung & Kontrollfluss-Analyse)
# =============================================================================

def _escape_v2_str(value: str) -> str:
    out = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\t", "\\t")
        .replace("\r", "\\r")
    )
    return f'"{out}"'


def _fmt_v2_float(value: float) -> str:
    s = repr(value)
    if "e" in s or "E" in s:
        s = f"{value:.15f}".rstrip("0")
    if s.endswith("."):
        s += "0"
    if "." not in s:
        s += ".0"
    return s


def _has_direct_break(stmts: tuple[V3Stmt, ...]) -> bool:
    for st in stmts:
        if isinstance(st, V3BreakStmt):
            return True
        if isinstance(st, V3IfStmt):
            if _has_direct_break(st.then_body) or _has_direct_break(st.else_body):
                return True
        elif isinstance(st, V3MatchStmt):
            if any(_has_direct_break(arm.body) for arm in st.arms):
                return True
    return False


def _always_returns(stmts: tuple[V3Stmt, ...]) -> bool:
    for st in stmts:
        if isinstance(st, V3RetStmt):
            return True
        if isinstance(st, V3IfStmt):
            if st.else_body and _always_returns(st.then_body) and _always_returns(st.else_body):
                return True
        elif isinstance(st, V3MatchStmt):
            if st.arms and all(_always_returns(arm.body) for arm in st.arms):
                return True
        elif isinstance(st, V3WhileStmt):
            if isinstance(st.cond, V3BoolLit) and st.cond.value and not _has_direct_break(st.body):
                return True
    return False


def _collect_mutations(stmts: tuple[V3Stmt, ...], outer_vars: set[str]) -> list[str]:
    mutated: set[str] = set()

    def walk(seq: tuple[V3Stmt, ...], visible_outer: set[str]) -> None:
        locals_here: set[str] = set()
        for st in seq:
            if isinstance(st, V3AssignStmt):
                if st.name in visible_outer and st.name not in locals_here:
                    mutated.add(st.name)
                else:
                    locals_here.add(st.name)
            elif isinstance(st, V3IfStmt):
                walk(st.then_body, visible_outer)
                walk(st.else_body, visible_outer)
            elif isinstance(st, V3WhileStmt):
                walk(st.body, visible_outer)
            elif isinstance(st, (V3ForRangeStmt, V3ForIterStmt)):
                walk(st.body, visible_outer - {st.var})
            elif isinstance(st, V3MatchStmt):
                for arm in st.arms:
                    bound = {b for b in arm.pattern.bindings if b != "_"}
                    walk(arm.body, visible_outer - bound)

    walk(stmts, outer_vars)
    return sorted(mutated)


# =============================================================================
# 2. Bidirektionaler Typechecker
# =============================================================================

class V3TypeChecker:
    def __init__(
        self,
        program: V3Program,
        ext_registry: dict[str, FnType] | None = None,
    ) -> None:
        self.program = program
        self.ext_registry = DEFAULT_EXT_REGISTRY if ext_registry is None else ext_registry
        self.diagnostics: list[Diagnostic] = []

        self.structs: dict[str, V3StructDef] = {}
        self.sums: dict[str, V3SumDef] = {}
        self.func_sigs: dict[str, FnType] = {}

        # Typ-Cache für den Lowerer (keyed by id(node))
        self.expr_types: dict[int, TypeNode] = {}
        self.stmt_var_types: dict[int, TypeNode] = {}
        self.var_types_per_func: dict[str, dict[str, TypeNode]] = {}

        self._cur_ret: TypeNode = _U
        self._loop_depth = 0

    def error(self, span: Span, code: str, message: str) -> None:
        self.diagnostics.append(Diagnostic(span, code, message))

    def check(self) -> list[Diagnostic]:
        self._index_globals()
        self._check_decl_types()
        for fn in self.program.funcs:
            self._check_func(fn)
        return self.diagnostics

    def _index_globals(self) -> None:
        for decl in self.program.decls:
            if decl.name in self.structs or decl.name in self.sums:
                self.error(decl.span, "V001", f"Doppelte Typ-Deklaration '{decl.name}'")
                continue
            if isinstance(decl, V3StructDef):
                self.structs[decl.name] = decl
            else:
                self.sums[decl.name] = decl
                seen: set[int] = set()
                for v in decl.variants:
                    if v.tag in seen:
                        self.error(v.span, "V002", f"Doppelter Variant-Tag {v.tag} in '{decl.name}'")
                    seen.add(v.tag)
                if seen != set(range(len(decl.variants))):
                    self.error(
                        decl.span,
                        "V003",
                        f"Variant-Tags in '{decl.name}' müssen lückenlos 0..{len(decl.variants) - 1} sein",
                    )

        for fn in self.program.funcs:
            if fn.name in self.func_sigs:
                self.error(fn.span, "V004", f"Doppelte Funktion '{fn.name}'")
                continue
            self.func_sigs[fn.name] = FnType(tuple(p.typ for p in fn.params), fn.ret_type)

    def _check_type_wf(self, t: TypeNode, span: Span) -> bool:
        if isinstance(t, PrimType):
            return True
        if isinstance(t, NamedType):
            if t.name not in self.structs and t.name not in self.sums:
                self.error(span, "V005", f"Unbekannter Typ '{t.name}'")
                return False
            return True
        if isinstance(t, ListType):
            return self._check_type_wf(t.elem, span)
        if isinstance(t, MapType):
            ok_k = self._check_type_wf(t.key, span)
            ok_v = self._check_type_wf(t.val, span)
            if ok_k and t.key not in _VALID_MAP_KEYS:
                self.error(span, "V006", f"Ungültiger Map-Key-Typ '{fmt_type(t.key)}' (erlaubt: i, s, b)")
                return False
            return ok_k and ok_v
        if isinstance(t, OptType):
            return self._check_type_wf(t.inner, span)
        if isinstance(t, ResType):
            return self._check_type_wf(t.ok, span) and self._check_type_wf(t.err, span)
        if isinstance(t, FnType):
            ok = True
            for p in t.params:
                ok = self._check_type_wf(p, span) and ok
            return self._check_type_wf(t.ret, span) and ok
        return False

    def _check_decl_types(self) -> None:
        for s in self.structs.values():
            for f in s.fields:
                self._check_type_wf(f, s.span)
        for e in self.sums.values():
            for v in e.variants:
                for f in v.fields:
                    self._check_type_wf(f, v.span)
        for fn in self.program.funcs:
            for p in fn.params:
                self._check_type_wf(p.typ, p.span)
            self._check_type_wf(fn.ret_type, fn.span)

    def _check_func(self, fn: V3FuncDef) -> None:
        self._cur_ret = fn.ret_type
        self._loop_depth = 0
        env: dict[str, TypeNode] = {}
        for p in fn.params:
            if p.name in env:
                self.error(p.span, "V101", f"Doppelter Parameter '{p.name}' in '{fn.name}'")
            else:
                env[p.name] = p.typ

        all_vars = dict(env)
        self._check_block(fn.body, env, all_vars)
        self.var_types_per_func[fn.name] = all_vars

        if fn.ret_type != _U and not _always_returns(fn.body):
            self.error(
                fn.span,
                "V102",
                f"Funktion '{fn.name}' gibt nicht auf allen Pfaden einen Wert vom Typ '{fmt_type(fn.ret_type)}' zurück",
            )

    def _check_block(
        self,
        stmts: tuple[V3Stmt, ...],
        env: dict[str, TypeNode],
        all_vars: dict[str, TypeNode],
    ) -> None:
        local_env = dict(env)
        for st in stmts:
            self._check_stmt(st, local_env, all_vars)

    def _check_stmt(
        self,
        st: V3Stmt,
        env: dict[str, TypeNode],
        all_vars: dict[str, TypeNode],
    ) -> None:
        if isinstance(st, V3AssignStmt):
            if st.typ is not None:
                if st.name in env:
                    self.error(st.span, "V103", f"Variable '{st.name}' ist bereits im Scope definiert (kein Shadowing)")
                    return
                if not self._check_type_wf(st.typ, st.span):
                    return
                vt = self._check_expr(st.value, env, st.typ)
                if vt is not None and vt != st.typ:
                    self.error(
                        st.span,
                        "V201",
                        f"Zuweisung an '{st.name}': erwartet '{fmt_type(st.typ)}', gefunden '{fmt_type(vt)}'",
                    )
                env[st.name] = st.typ
                all_vars[st.name] = st.typ
                self.stmt_var_types[id(st)] = st.typ
                return

            if st.name in env:
                expected = env[st.name]
                vt = self._check_expr(st.value, env, expected)
                if vt is not None and vt != expected:
                    self.error(
                        st.span,
                        "V201",
                        f"Neuzuweisung an '{st.name}': erwartet '{fmt_type(expected)}', gefunden '{fmt_type(vt)}'",
                    )
                self.stmt_var_types[id(st)] = expected
            else:
                vt = self._check_expr(st.value, env, None)
                if vt is not None:
                    env[st.name] = vt
                    all_vars[st.name] = vt
                    self.stmt_var_types[id(st)] = vt
            return

        if isinstance(st, V3RetStmt):
            vt = self._check_expr(st.value, env, self._cur_ret)
            if vt is not None and vt != self._cur_ret:
                self.error(
                    st.span,
                    "V202",
                    f"ret liefert '{fmt_type(vt)}', Funktion erwartet '{fmt_type(self._cur_ret)}'",
                )
            return

        if isinstance(st, V3BreakStmt):
            if self._loop_depth <= 0:
                self.error(st.span, "V104", "'break' außerhalb einer Schleife")
            return

        if isinstance(st, V3ContinueStmt):
            if self._loop_depth <= 0:
                self.error(st.span, "V104", "'continue' außerhalb einer Schleife")
            return

        if isinstance(st, V3ExprStmt):
            self._check_expr(st.expr, env, None)
            return

        if isinstance(st, V3IfStmt):
            ct = self._check_expr(st.cond, env, _B)
            if ct is not None and ct != _B:
                self.error(st.cond.span, "V203", f"if-Bedingung erwartet 'b', gefunden '{fmt_type(ct)}'")
            self._check_block(st.then_body, env, all_vars)
            self._check_block(st.else_body, env, all_vars)
            return

        if isinstance(st, V3WhileStmt):
            ct = self._check_expr(st.cond, env, _B)
            if ct is not None and ct != _B:
                self.error(st.cond.span, "V203", f"while-Bedingung erwartet 'b', gefunden '{fmt_type(ct)}'")
            self._loop_depth += 1
            self._check_block(st.body, env, all_vars)
            self._loop_depth -= 1
            return

        if isinstance(st, V3ForRangeStmt):
            st_t = self._check_expr(st.start, env, _I)
            en_t = self._check_expr(st.end, env, _I)
            if st_t is not None and st_t != _I:
                self.error(st.start.span, "V204", f"for-Range-Start erwartet 'i', gefunden '{fmt_type(st_t)}'")
            if en_t is not None and en_t != _I:
                self.error(st.end.span, "V204", f"for-Range-Ende erwartet 'i', gefunden '{fmt_type(en_t)}'")
            if st.var in env:
                self.error(st.span, "V103", f"Schleifenvariable '{st.var}' überschattet existierende Variable")
            inner = dict(env)
            inner[st.var] = _I
            all_vars[st.var] = _I
            self._loop_depth += 1
            self._check_block(st.body, inner, all_vars)
            self._loop_depth -= 1
            return

        if isinstance(st, V3ForIterStmt):
            it_t = self._check_expr(st.iterable, env, None)
            elem_t: TypeNode | None = None
            if it_t == _S:
                elem_t = _S
            elif isinstance(it_t, ListType):
                elem_t = it_t.elem
            elif it_t is not None:
                self.error(st.iterable.span, "V204", f"for-in unterstützt '[T]' oder 's', nicht '{fmt_type(it_t)}'")
            if st.var in env:
                self.error(st.span, "V103", f"Schleifenvariable '{st.var}' überschattet existierende Variable")
            inner = dict(env)
            if elem_t is not None:
                inner[st.var] = elem_t
                all_vars[st.var] = elem_t
                self.stmt_var_types[id(st)] = elem_t
            self._loop_depth += 1
            self._check_block(st.body, inner, all_vars)
            self._loop_depth -= 1
            return

        if isinstance(st, V3MatchStmt):
            self._check_match(st, env, all_vars)

    def _check_match(
        self,
        st: V3MatchStmt,
        env: dict[str, TypeNode],
        all_vars: dict[str, TypeNode],
    ) -> None:
        sc_t = self._check_expr(st.scrutinee, env, None)
        if sc_t is None:
            return
        if isinstance(sc_t, OptType):
            payloads: dict[int, tuple[TypeNode, ...]] = {0: (), 1: (sc_t.inner,)}
            allowed_kind = "opt"
        elif isinstance(sc_t, ResType):
            payloads = {0: (sc_t.ok,), 1: (sc_t.err,)}
            allowed_kind = "res"
        elif isinstance(sc_t, NamedType) and sc_t.name in self.sums:
            payloads = {v.tag: v.fields for v in self.sums[sc_t.name].variants}
            allowed_kind = "sum"
        else:
            self.error(st.scrutinee.span, "V205", f"match erfordert opt<>, res<> oder E-Typ, gefunden '{fmt_type(sc_t)}'")
            return

        seen_tags: set[int] = set()
        has_wild = False
        for idx, arm in enumerate(st.arms):
            pat = arm.pattern
            arm_env = dict(env)
            if pat.kind == "wild":
                if has_wild:
                    self.error(pat.span, "V206", "Doppelter Wildcard-Arm '_' in match")
                if idx != len(st.arms) - 1:
                    self.error(pat.span, "V206", "Wildcard '_' muss der letzte Arm in match sein")
                has_wild = True
            else:
                if allowed_kind == "opt" and pat.kind not in ("some", "none"):
                    self.error(pat.span, "V207", f"match auf opt<> erwartet 'some(x)' oder 'none', nicht '{pat.kind}'")
                    continue
                if allowed_kind == "res" and pat.kind not in ("ok", "err"):
                    self.error(pat.span, "V207", f"match auf res<> erwartet 'ok(x)' oder 'err(e)', nicht '{pat.kind}'")
                    continue
                if allowed_kind == "sum" and pat.kind != "tag":
                    self.error(pat.span, "V207", f"match auf '{fmt_type(sc_t)}' erwartet numerischen Tag, nicht '{pat.kind}'")
                    continue

                assert pat.tag is not None
                if pat.tag not in payloads:
                    self.error(pat.span, "V207", f"Ungültiger Variant-Tag {pat.tag} für '{fmt_type(sc_t)}'")
                    continue
                if pat.tag in seen_tags:
                    self.error(pat.span, "V207", f"Doppelter match-Arm für Tag {pat.tag}")
                    continue
                seen_tags.add(pat.tag)

                p_fields = payloads[pat.tag]
                if pat.has_parens:
                    if len(pat.bindings) != len(p_fields):
                        self.error(
                            pat.span,
                            "V208",
                            f"Pattern für Tag {pat.tag} bindet {len(pat.bindings)} Feld(er), Variante hat {len(p_fields)}",
                        )
                    else:
                        for b_name, f_t in zip(pat.bindings, p_fields):
                            if b_name != "_":
                                if b_name in env:
                                    self.error(pat.span, "V103", f"Pattern-Binding '{b_name}' überschattet existierende Variable")
                                arm_env[b_name] = f_t
                                all_vars[b_name] = f_t

            self._check_block(arm.body, arm_env, all_vars)

        if not has_wild:
            missing = sorted(set(payloads.keys()) - seen_tags)
            if missing:
                self.error(st.span, "V209", f"Nicht-exhaustives match für '{fmt_type(sc_t)}': fehlende Tags {missing}")

    # --- Ausdrücke (bidirektional) ---
    def _check_expr(
        self,
        expr: V3Expr,
        env: dict[str, TypeNode],
        expected: TypeNode | None,
    ) -> TypeNode | None:
        t = self._infer_expr(expr, env, expected)
        if t is not None:
            self.expr_types[id(expr)] = t
        return t

    def _infer_expr(
        self,
        expr: V3Expr,
        env: dict[str, TypeNode],
        expected: TypeNode | None,
    ) -> TypeNode | None:
        if isinstance(expr, V3IntLit):
            return _I
        if isinstance(expr, V3FloatLit):
            return _F
        if isinstance(expr, V3BoolLit):
            return _B
        if isinstance(expr, V3StrLit):
            return _S
        if isinstance(expr, V3UnitLit):
            return _U

        if isinstance(expr, V3NoneLit):
            if isinstance(expected, OptType):
                return expected
            self.error(expr.span, "V301", "'none' benötigt Typkontext (opt<T>)")
            return None

        if isinstance(expr, V3SomeExpr):
            exp_inner = expected.inner if isinstance(expected, OptType) else None
            ti = self._check_expr(expr.value, env, exp_inner)
            return OptType(ti) if ti is not None else None

        if isinstance(expr, V3OkExpr):
            if not isinstance(expected, ResType):
                self.error(expr.span, "V301", "'ok(...)' benötigt res<T, E>-Typkontext")
                return None
            vt = self._check_expr(expr.value, env, expected.ok)
            if vt is not None and vt != expected.ok:
                self.error(expr.value.span, "V302", f"ok() erwartet '{fmt_type(expected.ok)}', gefunden '{fmt_type(vt)}'")
            return expected

        if isinstance(expr, V3ErrExpr):
            if not isinstance(expected, ResType):
                self.error(expr.span, "V301", "'err(...)' benötigt res<T, E>-Typkontext")
                return None
            vt = self._check_expr(expr.value, env, expected.err)
            if vt is not None and vt != expected.err:
                self.error(expr.value.span, "V302", f"err() erwartet '{fmt_type(expected.err)}', gefunden '{fmt_type(vt)}'")
            return expected

        if isinstance(expr, V3VarExpr):
            if expr.name in env:
                return env[expr.name]
            if expr.name in self.func_sigs:
                return self.func_sigs[expr.name]
            self.error(expr.span, "V303", f"Unbekannter Bezeichner '{expr.name}'")
            return None

        if isinstance(expr, V3ListLit):
            if not expr.items:
                if isinstance(expected, ListType):
                    return expected
                self.error(expr.span, "V301", "Leeres Listenliteral '[]' benötigt Typkontext (z. B. xs: [i] = [])")
                return None
            exp_elem = expected.elem if isinstance(expected, ListType) else None
            first = self._check_expr(expr.items[0], env, exp_elem)
            for item in expr.items[1:]:
                ti = self._check_expr(item, env, first)
                if first is not None and ti is not None and ti != first:
                    self.error(item.span, "V304", f"Homogene Liste erwartet '{fmt_type(first)}', gefunden '{fmt_type(ti)}'")
            return ListType(first) if first is not None else None

        if isinstance(expr, V3MapLit):
            if not expr.entries:
                if isinstance(expected, MapType):
                    return expected
                self.error(expr.span, "V301", "Leeres Map-Literal '{}' benötigt Typkontext (z. B. m: {s:i} = {})")
                return None
            exp_k = expected.key if isinstance(expected, MapType) else None
            exp_v = expected.val if isinstance(expected, MapType) else None
            fk = self._check_expr(expr.entries[0][0], env, exp_k)
            fv = self._check_expr(expr.entries[0][1], env, exp_v)
            if fk is not None and fk not in _VALID_MAP_KEYS:
                self.error(expr.entries[0][0].span, "V006", f"Ungültiger Map-Key-Typ '{fmt_type(fk)}'")
            for k, v in expr.entries[1:]:
                tk = self._check_expr(k, env, fk)
                tv = self._check_expr(v, env, fv)
                if fk is not None and tk is not None and tk != fk:
                    self.error(k.span, "V304", f"Map-Key erwartet '{fmt_type(fk)}', gefunden '{fmt_type(tk)}'")
                if fv is not None and tv is not None and tv != fv:
                    self.error(v.span, "V304", f"Map-Wert erwartet '{fmt_type(fv)}', gefunden '{fmt_type(tv)}'")
            return MapType(fk, fv) if (fk and fv) else None

        if isinstance(expr, V3UnaryExpr):
            ot = self._check_expr(expr.operand, env, expected)
            if ot is None:
                return None
            if expr.op == "-":
                if ot in (_I, _F):
                    return ot
                self.error(expr.span, "V305", f"Unäres '-' erfordert i oder f, gefunden '{fmt_type(ot)}'")
                return None
            if expr.op == "!":
                if ot == _B:
                    return _B
                self.error(expr.span, "V305", f"'!' erfordert b, gefunden '{fmt_type(ot)}'")
                return None

        if isinstance(expr, V3BinaryExpr):
            return self._check_binary(expr, env, expected)

        if isinstance(expr, V3IndexExpr):
            tt = self._check_expr(expr.target, env, None)
            if tt is None:
                return None
            if tt == _S:
                it = self._check_expr(expr.index, env, _I)
                if it is not None and it != _I:
                    self.error(expr.index.span, "V306", f"String-Index erwartet 'i', gefunden '{fmt_type(it)}'")
                return _S
            if isinstance(tt, ListType):
                it = self._check_expr(expr.index, env, _I)
                if it is not None and it != _I:
                    self.error(expr.index.span, "V306", f"Listen-Index erwartet 'i', gefunden '{fmt_type(it)}'")
                return OptType(tt.elem)
            if isinstance(tt, MapType):
                kt = self._check_expr(expr.index, env, tt.key)
                if kt is not None and kt != tt.key:
                    self.error(expr.index.span, "V306", f"Map-Key erwartet '{fmt_type(tt.key)}', gefunden '{fmt_type(kt)}'")
                return OptType(tt.val)
            self.error(expr.span, "V306", f"Indexierung nicht unterstützt für '{fmt_type(tt)}'")
            return None

        if isinstance(expr, V3SliceExpr):
            tt = self._check_expr(expr.target, env, None)
            st_t = self._check_expr(expr.start, env, _I)
            en_t = self._check_expr(expr.end, env, _I)
            if st_t is not None and st_t != _I:
                self.error(expr.start.span, "V306", f"Slice-Start erwartet 'i', gefunden '{fmt_type(st_t)}'")
            if en_t is not None and en_t != _I:
                self.error(expr.end.span, "V306", f"Slice-Ende erwartet 'i', gefunden '{fmt_type(en_t)}'")
            if tt is None:
                return None
            if tt == _S or isinstance(tt, ListType):
                return tt
            self.error(expr.span, "V306", f"Slicing erfordert 's' oder '[T]', nicht '{fmt_type(tt)}'")
            return None

        if isinstance(expr, V3FieldExpr):
            # Sonderfall: 0-Feld-Sum-Konstruktor ohne Klammern (z. B. t0.1)
            if isinstance(expr.target, V3VarExpr) and expr.target.name in self.sums and expr.target.name not in env:
                sdef = self.sums[expr.target.name]
                var = next((v for v in sdef.variants if v.tag == expr.index), None)
                if var is None:
                    self.error(expr.span, "V307", f"Unbekannter Tag .{expr.index} in '{sdef.name}'")
                    return None
                if var.fields:
                    self.error(expr.span, "V307", f"Variante '{sdef.name}.{expr.index}' erwartet {len(var.fields)} Argument(e)")
                    return None
                return NamedType(sdef.name)

            tt = self._check_expr(expr.target, env, None)
            if tt is None:
                return None
            if not isinstance(tt, NamedType) or tt.name not in self.structs:
                self.error(expr.span, "V308", f"Feldzugriff '.{expr.index}' erfordert Struct-Typ, gefunden '{fmt_type(tt)}'")
                return None
            sdef = self.structs[tt.name]
            if expr.index >= len(sdef.fields):
                self.error(expr.span, "V308", f"Feldindex .{expr.index} außerhalb von '{sdef.name}' ({len(sdef.fields)} Felder)")
                return None
            return sdef.fields[expr.index]

        if isinstance(expr, V3TryExpr):
            ot = self._check_expr(expr.operand, env, None)
            if ot is None:
                return None
            if isinstance(ot, ResType):
                if not isinstance(self._cur_ret, ResType) or self._cur_ret.err != ot.err:
                    self.error(
                        expr.span,
                        "V309",
                        f"'?' auf '{fmt_type(ot)}' passt nicht zu Funktions-Rückgabetyp '{fmt_type(self._cur_ret)}'",
                    )
                    return None
                return ot.ok
            if isinstance(ot, OptType):
                if not isinstance(self._cur_ret, OptType):
                    self.error(
                        expr.span,
                        "V309",
                        f"'?' auf '{fmt_type(ot)}' erfordert Rückgabetyp opt<...>, gefunden '{fmt_type(self._cur_ret)}'",
                    )
                    return None
                return ot.inner
            self.error(expr.span, "V309", f"'?' erfordert res<> oder opt<>, gefunden '{fmt_type(ot)}'")
            return None

        if isinstance(expr, V3CallExpr):
            return self._check_call(expr, env, expected)

        if isinstance(expr, V3AttrExpr):
            self.error(expr.span, "V310", f"Attribut '.{expr.attr}' ist nur als Aufruf (z. B. io.print(...)) zulässig")
            return None

        return None

    def _check_binary(
        self,
        expr: V3BinaryExpr,
        env: dict[str, TypeNode],
        expected: TypeNode | None,
    ) -> TypeNode | None:
        op = expr.op
        if op == "??":
            lt = self._check_expr(expr.left, env, OptType(expected) if expected else None)
            if lt is None:
                return None
            if not isinstance(lt, OptType):
                self.error(expr.left.span, "V305", f"'??' erwartet links opt<T>, gefunden '{fmt_type(lt)}'")
                return None
            rt = self._check_expr(expr.right, env, lt.inner)
            if rt is not None and rt != lt.inner:
                self.error(expr.right.span, "V305", f"'??' erwartet rechts '{fmt_type(lt.inner)}', gefunden '{fmt_type(rt)}'")
            return lt.inner

        if op in ("&&", "||"):
            lt = self._check_expr(expr.left, env, _B)
            rt = self._check_expr(expr.right, env, _B)
            if lt is not None and lt != _B:
                self.error(expr.left.span, "V305", f"'{op}' erwartet links 'b', gefunden '{fmt_type(lt)}'")
            if rt is not None and rt != _B:
                self.error(expr.right.span, "V305", f"'{op}' erwartet rechts 'b', gefunden '{fmt_type(rt)}'")
            return _B

        lt = self._check_expr(expr.left, env, None)
        rt = self._check_expr(expr.right, env, lt)
        if lt is None or rt is None:
            return None
        if lt != rt:
            self.error(expr.span, "V305", f"Operator '{op}': Typkonflikt '{fmt_type(lt)}' vs '{fmt_type(rt)}'")
            return None

        if op in ("==", "!="):
            if lt not in _EQ_TYPES:
                self.error(expr.span, "V305", f"'{op}' nur für i, f, s, b erlaubt (für '{fmt_type(lt)}' nutze match)")
                return None
            return _B
        if op in ("<", "<=", ">", ">="):
            if lt not in _ORD_TYPES:
                self.error(expr.span, "V305", f"'{op}' nur für i, f, s erlaubt, nicht '{fmt_type(lt)}'")
                return None
            return _B
        if op == "+":
            if lt in (_I, _F, _S):
                return lt
            self.error(expr.span, "V305", f"'+' nur für i, f, s erlaubt, nicht '{fmt_type(lt)}'")
            return None
        if op in ("-", "*", "/"):
            if lt in (_I, _F):
                return lt
            self.error(expr.span, "V305", f"'{op}' nur für i, f erlaubt, nicht '{fmt_type(lt)}'")
            return None
        if op == "%":
            if lt == _I:
                return _I
            self.error(expr.span, "V305", f"'%' nur für i erlaubt, nicht '{fmt_type(lt)}'")
            return None
        return None

    def _check_call(
        self,
        expr: V3CallExpr,
        env: dict[str, TypeNode],
        expected: TypeNode | None,
    ) -> TypeNode | None:
        callee = expr.callee

        # 1. Host-Call: io.print(...)
        if isinstance(callee, V3AttrExpr) and isinstance(callee.target, V3VarExpr):
            fqn = f"{callee.target.name}.{callee.attr}"
            if fqn not in self.ext_registry:
                self.error(expr.span, "V311", f"Unbekannte Host-Funktion '{fqn}'")
                return None
            sig = self.ext_registry[fqn]
            self._check_arg_list(expr.args, sig.params, env, expr.span, fqn)
            return sig.ret

        # 2. Summen-Konstruktor: t0.1(args)
        if isinstance(callee, V3FieldExpr) and isinstance(callee.target, V3VarExpr) and callee.target.name not in env:
            sname = callee.target.name
            if sname not in self.sums:
                self.error(expr.span, "V312", f"'{sname}' ist kein Summen-Typ (E)")
                return None
            sdef = self.sums[sname]
            var = next((v for v in sdef.variants if v.tag == callee.index), None)
            if var is None:
                self.error(expr.span, "V312", f"Unbekannter Variant-Tag .{callee.index} in '{sname}'")
                return None
            self._check_arg_list(expr.args, var.fields, env, expr.span, f"{sname}.{callee.index}")
            return NamedType(sname)

        # 3. Benannter Aufruf: Variable(FnType), User-Funktion, Struct-Konstruktor oder Builtin
        if isinstance(callee, V3VarExpr):
            name = callee.name
            if name in env:
                ft = env[name]
                if not isinstance(ft, FnType):
                    self.error(callee.span, "V313", f"'{name}' (Typ '{fmt_type(ft)}') ist nicht aufrufbar")
                    return None
                self._check_arg_list(expr.args, ft.params, env, expr.span, name)
                return ft.ret
            if name in self.func_sigs:
                ft = self.func_sigs[name]
                self._check_arg_list(expr.args, ft.params, env, expr.span, name)
                return ft.ret
            if name in self.structs:
                sdef = self.structs[name]
                self._check_arg_list(expr.args, sdef.fields, env, expr.span, name)
                return NamedType(name)
            return self._check_builtin(name, expr.args, env, expr.span)

        # 4. Allgemeiner indirekter Funktionsausdruck
        ft = self._check_expr(callee, env, None)
        if ft is None:
            return None
        if not isinstance(ft, FnType):
            self.error(callee.span, "V313", f"Aufruf erfordert Funktionstyp, gefunden '{fmt_type(ft)}'")
            return None
        self._check_arg_list(expr.args, ft.params, env, expr.span, "call")
        return ft.ret

    def _check_arg_list(
        self,
        args: tuple[V3Expr, ...],
        params: tuple[TypeNode, ...],
        env: dict[str, TypeNode],
        span: Span,
        ctx: str,
    ) -> None:
        if len(args) != len(params):
            self.error(span, "V314", f"{ctx}: erwartet {len(params)} Argument(e), erhalten {len(args)}")
            return
        for idx, (arg, pt) in enumerate(zip(args, params)):
            at = self._check_expr(arg, env, pt)
            if at is not None and at != pt:
                self.error(arg.span, "V315", f"{ctx} Argument #{idx}: erwartet '{fmt_type(pt)}', gefunden '{fmt_type(at)}'")

    def _check_builtin(
        self,
        name: str,
        args: tuple[V3Expr, ...],
        env: dict[str, TypeNode],
        span: Span,
    ) -> TypeNode | None:
        if name in _CAST_BUILTINS:
            target = _CAST_BUILTINS[name]
            if len(args) != 1:
                self.error(span, "V314", f"{name}() erwartet 1 Argument")
                return None
            vt = self._check_expr(args[0], env, None)
            if vt is not None and vt != target and (vt, target) not in _ALLOWED_CASTS:
                self.error(span, "V316", f"Ungültiger Cast {name}('{fmt_type(vt)}')")
            return target

        if name in _MONO_BUILTINS:
            _, params, ret = _MONO_BUILTINS[name]
            self._check_arg_list(args, params, env, span, name)
            return ret

        if name == "is_digit":
            self._check_arg_list(args, (_S,), env, span, "is_digit")
            return _B

        if name == "starts_with":
            self._check_arg_list(args, (_S, _S), env, span, "starts_with")
            return _B

        if name == "len":
            if len(args) != 1:
                self.error(span, "V314", "len() erwartet 1 Argument")
                return None
            t0 = self._check_expr(args[0], env, None)
            if t0 is None:
                return None
            if t0 == _S or isinstance(t0, (ListType, MapType)):
                return _I
            self.error(span, "V315", f"len() unterstützt '[T]', '{{K:V}}' oder 's', nicht '{fmt_type(t0)}'")
            return None

        if name == "push":
            if len(args) != 2:
                self.error(span, "V314", "push() erwartet 2 Argumente (xs, val)")
                return None
            t0 = self._check_expr(args[0], env, None)
            if t0 is None:
                return None
            if not isinstance(t0, ListType):
                self.error(args[0].span, "V315", f"push() erwartet '[T]', gefunden '{fmt_type(t0)}'")
                return None
            t1 = self._check_expr(args[1], env, t0.elem)
            if t1 is not None and t1 != t0.elem:
                self.error(args[1].span, "V315", f"push() Wert erwartet '{fmt_type(t0.elem)}', gefunden '{fmt_type(t1)}'")
            return t0

        if name == "set":
            if len(args) != 3:
                self.error(span, "V314", "set() erwartet 3 Argumente (m, k, v)")
                return None
            t0 = self._check_expr(args[0], env, None)
            if t0 is None:
                return None
            if not isinstance(t0, MapType):
                self.error(args[0].span, "V315", f"set() erwartet '{{K:V}}', gefunden '{fmt_type(t0)}'")
                return None
            tk = self._check_expr(args[1], env, t0.key)
            tv = self._check_expr(args[2], env, t0.val)
            if tk is not None and tk != t0.key:
                self.error(args[1].span, "V315", f"set() Key erwartet '{fmt_type(t0.key)}', gefunden '{fmt_type(tk)}'")
            if tv is not None and tv != t0.val:
                self.error(args[2].span, "V315", f"set() Wert erwartet '{fmt_type(t0.val)}', gefunden '{fmt_type(tv)}'")
            return t0

        if name in ("del", "has"):
            if len(args) != 2:
                self.error(span, "V314", f"{name}() erwartet 2 Argumente (m, k)")
                return None
            t0 = self._check_expr(args[0], env, None)
            if t0 is None:
                return None
            if not isinstance(t0, MapType):
                self.error(args[0].span, "V315", f"{name}() erwartet '{{K:V}}', gefunden '{fmt_type(t0)}'")
                return None
            tk = self._check_expr(args[1], env, t0.key)
            if tk is not None and tk != t0.key:
                self.error(args[1].span, "V315", f"{name}() Key erwartet '{fmt_type(t0.key)}', gefunden '{fmt_type(tk)}'")
            return _B if name == "has" else t0

        if name == "keys":
            if len(args) != 1:
                self.error(span, "V314", "keys() erwartet 1 Argument (m)")
                return None
            t0 = self._check_expr(args[0], env, None)
            if t0 is None:
                return None
            if not isinstance(t0, MapType):
                self.error(args[0].span, "V315", f"keys() erwartet '{{K:V}}', gefunden '{fmt_type(t0)}'")
                return None
            return ListType(t0.key)

        if name == "ok_or":
            if len(args) != 2:
                self.error(span, "V314", "ok_or() erwartet 2 Argumente (opt, err)")
                return None
            t0 = self._check_expr(args[0], env, None)
            if t0 is None:
                return None
            if not isinstance(t0, OptType):
                self.error(args[0].span, "V315", f"ok_or() erstes Argument erwartet 'opt<T>', gefunden '{fmt_type(t0)}'")
                return None
            t1 = self._check_expr(args[1], env, None)
            if t1 is None:
                return None
            return ResType(t0.inner, t1)

        if name in ("last", "pop"):
            if len(args) != 1:
                self.error(span, "V314", f"{name}() erwartet 1 Argument (xs)")
                return None
            t0 = self._check_expr(args[0], env, None)
            if t0 is None:
                return None
            if not isinstance(t0, ListType):
                self.error(args[0].span, "V315", f"{name}() erwartet '[T]', gefunden '{fmt_type(t0)}'")
                return None
            return OptType(t0.elem) if name == "last" else t0

        if name == "remove":
            if len(args) != 2:
                self.error(span, "V314", "remove() erwartet 2 Argumente (xs, val)")
                return None
            t0 = self._check_expr(args[0], env, None)
            if t0 is None:
                return None
            if not isinstance(t0, ListType) or t0.elem not in _EQ_TYPES:
                self.error(args[0].span, "V315", f"remove() erfordert '[i|f|s|b]', gefunden '{fmt_type(t0)}'")
                return None
            t1 = self._check_expr(args[1], env, t0.elem)
            if t1 is not None and t1 != t0.elem:
                self.error(args[1].span, "V315", f"remove() Wert erwartet '{fmt_type(t0.elem)}', gefunden '{fmt_type(t1)}'")
            return t0

        if name == "map":
            if len(args) != 2:
                self.error(span, "V314", "map() erwartet 2 Argumente (fn, xs)")
                return None
            tf = self._check_expr(args[0], env, None)
            tx = self._check_expr(args[1], env, None)
            if tf is None or tx is None:
                return None
            if not isinstance(tf, FnType) or len(tf.params) != 1 or not isinstance(tx, ListType) or tf.params[0] != tx.elem:
                self.error(span, "V315", f"map() erwartet (fn(A -> B), [A]), gefunden ('{fmt_type(tf)}', '{fmt_type(tx)}')")
                return None
            return ListType(tf.ret)

        if name == "fil":
            if len(args) != 2:
                self.error(span, "V314", "fil() erwartet 2 Argumente (fn, xs)")
                return None
            tf = self._check_expr(args[0], env, None)
            tx = self._check_expr(args[1], env, None)
            if tf is None or tx is None:
                return None
            if not isinstance(tf, FnType) or len(tf.params) != 1 or tf.ret != _B or not isinstance(tx, ListType) or tf.params[0] != tx.elem:
                self.error(span, "V315", f"fil() erwartet (fn(A -> b), [A]), gefunden ('{fmt_type(tf)}', '{fmt_type(tx)}')")
                return None
            return tx

        if name == "red":
            if len(args) != 3:
                self.error(span, "V314", "red() erwartet 3 Argumente (fn, xs, init)")
                return None
            tf = self._check_expr(args[0], env, None)
            tx = self._check_expr(args[1], env, None)
            exp_init = tf.params[0] if isinstance(tf, FnType) and len(tf.params) == 2 else None
            ti = self._check_expr(args[2], env, exp_init)
            if tf is None or tx is None or ti is None:
                return None
            if (
                not isinstance(tf, FnType)
                or len(tf.params) != 2
                or not isinstance(tx, ListType)
                or tf.params[0] != ti
                or tf.ret != ti
                or tf.params[1] != tx.elem
            ):
                self.error(span, "V315", f"red() Typkonflikt: '{fmt_type(tf)}' mit '{fmt_type(tx)}' und '{fmt_type(ti)}'")
                return None
            return ti

        self.error(span, "V317", f"Unbekannte Funktion '{name}'")
        return None


# =============================================================================
# 3. Strukturiertes SSA-Lowering (v0.3 -> v0.2)
# =============================================================================

@dataclass
class _BB:
    name: str
    params: list[tuple[str, str]] = field(default_factory=list)
    instrs: list[str] = field(default_factory=list)
    terminator: str | None = None

    def render(self) -> str:
        if self.params:
            p_str = " ".join(f"{r}:{t}" for r, t in self.params)
            header = f"{self.name}({p_str}):"
        else:
            header = f"{self.name}:"
        assert self.terminator is not None, f"Block {self.name} hat keinen Terminator"
        lines = [header, *self.instrs, self.terminator]
        return "\n".join(lines)


@dataclass
class _LoopCtx:
    continue_block: str
    break_block: str
    loop_mut: list[str]
    continue_used: bool = False
    break_used: bool = False


class _FuncLowerer:
    def __init__(self, compiler: V3Compiler, fn: V3FuncDef) -> None:
        self.c = compiler
        self.fn = fn
        self.reg_counter = 0
        self.blk_counter = 0
        self.blocks: list[_BB] = []
        self.cur: _BB | None = None
        self.var_types: dict[str, TypeNode] = dict(compiler.tc.var_types_per_func[fn.name])
        self.loop_stack: list[_LoopCtx] = []

    def new_reg(self) -> str:
        r = f"r{self.reg_counter}"
        self.reg_counter += 1
        return r

    def new_block(self, params: list[tuple[str, str]] | None = None, *, attach: bool = True) -> _BB:
        bb = _BB(f"b{self.blk_counter}", list(params or []))
        self.blk_counter += 1
        if attach:
            self.blocks.append(bb)
        return bb

    def emit(self, rhs: str) -> str:
        assert self.cur is not None
        r = self.new_reg()
        self.cur.instrs.append(f"{r} = {rhs}")
        return r

    def finish(self, term: str) -> None:
        assert self.cur is not None
        self.cur.terminator = term
        self.cur = None

    @staticmethod
    def fmt_jmp(target: str, args: list[str]) -> str:
        return f"jmp {target}({' '.join(args)})" if args else f"jmp {target}"

    @staticmethod
    def fmt_tgt(target: str, args: list[str]) -> str:
        return f"{target}({' '.join(args)})" if args else target

    def lower(self) -> str:
        entry = self.new_block()
        self.cur = entry

        env: dict[str, str] = {}
        param_strs: list[str] = []
        for idx, p in enumerate(self.fn.params):
            aid = f"a{idx}"
            env[p.name] = aid
            param_strs.append(f"{aid}:{self.c.fmt_v2_type(p.typ)}")

        self._lower_stmts(self.fn.body, env)
        if self.cur is not None:
            # Nur erreichbar bei Rückgabetyp 'u'
            self.finish("ret ()")

        fid = self.c.func_id_map[self.fn.name]
        ret_s = self.c.fmt_v2_type(self.fn.ret_type)
        p_s = " ".join(param_strs)
        body_s = "\n".join(bb.render() for bb in self.blocks)
        return f"F {fid} ({p_s}) -> {ret_s} {{\n{body_s}\n}}"

    # --- Statements ---
    def _lower_stmts(self, stmts: tuple[V3Stmt, ...], env: dict[str, str]) -> None:
        for st in stmts:
            if self.cur is None:
                break
            self._lower_stmt(st, env)

    def _lower_stmt(self, st: V3Stmt, env: dict[str, str]) -> None:
        if isinstance(st, V3AssignStmt):
            val = self._lower_expr(st.value, env)
            env[st.name] = val
            return

        if isinstance(st, V3RetStmt):
            val = self._lower_expr(st.value, env)
            self.finish(f"ret {val}")
            return

        if isinstance(st, V3ExprStmt):
            self._lower_expr(st.expr, env)
            return

        if isinstance(st, V3BreakStmt):
            ctx = self.loop_stack[-1]
            ctx.break_used = True
            args = [env[v] for v in ctx.loop_mut]
            self.finish(self.fmt_jmp(ctx.break_block, args))
            return

        if isinstance(st, V3ContinueStmt):
            ctx = self.loop_stack[-1]
            ctx.continue_used = True
            args = [env[v] for v in ctx.loop_mut]
            self.finish(self.fmt_jmp(ctx.continue_block, args))
            return

        if isinstance(st, V3IfStmt):
            self._lower_if(st, env)
            return

        if isinstance(st, V3WhileStmt):
            self._lower_while(st, env)
            return

        if isinstance(st, V3ForRangeStmt):
            self._lower_for_range(st, env)
            return

        if isinstance(st, V3ForIterStmt):
            self._lower_for_iter(st, env)
            return

        if isinstance(st, V3MatchStmt):
            self._lower_match(st, env)

    def _merge_exits(
        self,
        exits: list[tuple[_BB, dict[str, str]]],
        mut_vars: list[str],
        env: dict[str, str],
    ) -> None:
        if not exits:
            self.cur = None
            return
        if len(exits) == 1:
            blk, branch_env = exits[0]
            self.cur = blk
            for v in mut_vars:
                env[v] = branch_env[v]
            return

        join_params = [(self.new_reg(), self.c.fmt_v2_type(self.var_types[v])) for v in mut_vars]
        b_join = self.new_block(join_params)
        for blk, branch_env in exits:
            args = [branch_env[v] for v in mut_vars]
            blk.terminator = self.fmt_jmp(b_join.name, args)
        self.cur = b_join
        for v, (r, _) in zip(mut_vars, join_params):
            env[v] = r

    def _lower_if(self, st: V3IfStmt, env: dict[str, str]) -> None:
        r_cond = self._lower_expr(st.cond, env)
        b_cond = self.cur
        assert b_cond is not None

        mut_vars = _collect_mutations(st.then_body + st.else_body, set(env.keys()))
        b_then = self.new_block()
        b_else = self.new_block()
        b_cond.terminator = f"br {r_cond} {b_then.name} {b_else.name}"

        exits: list[tuple[_BB, dict[str, str]]] = []

        then_env = dict(env)
        self.cur = b_then
        self._lower_stmts(st.then_body, then_env)
        if self.cur is not None:
            exits.append((self.cur, then_env))

        else_env = dict(env)
        self.cur = b_else
        self._lower_stmts(st.else_body, else_env)
        if self.cur is not None:
            exits.append((self.cur, else_env))

        self._merge_exits(exits, mut_vars, env)

    def _lower_while(self, st: V3WhileStmt, env: dict[str, str]) -> None:
        loop_mut = _collect_mutations(st.body, set(env.keys()))
        is_inf = isinstance(st.cond, V3BoolLit) and st.cond.value

        hdr_params = [(self.new_reg(), self.c.fmt_v2_type(self.var_types[v])) for v in loop_mut]
        b_hdr = self.new_block(hdr_params)
        exit_params = [(self.new_reg(), self.c.fmt_v2_type(self.var_types[v])) for v in loop_mut]
        b_exit = self.new_block(exit_params, attach=False)

        init_args = [env[v] for v in loop_mut]
        self.finish(self.fmt_jmp(b_hdr.name, init_args))

        hdr_env = dict(env)
        for v, (r, _) in zip(loop_mut, hdr_params):
            hdr_env[v] = r

        ctx = _LoopCtx(b_hdr.name, b_exit.name, loop_mut)
        self.loop_stack.append(ctx)

        if is_inf:
            body_env = dict(hdr_env)
            self.cur = b_hdr
            self._lower_stmts(st.body, body_env)
            if self.cur is not None:
                self.finish(self.fmt_jmp(b_hdr.name, [body_env[v] for v in loop_mut]))
            self.loop_stack.pop()
            if ctx.break_used:
                self.blocks.append(b_exit)
                self.cur = b_exit
                for v, (r, _) in zip(loop_mut, exit_params):
                    env[v] = r
            else:
                self.cur = None
            return

        self.cur = b_hdr
        r_cond = self._lower_expr(st.cond, hdr_env)
        b_body = self.new_block()
        exit_args = [r for r, _ in hdr_params]
        self.finish(f"br {r_cond} {b_body.name} {self.fmt_tgt(b_exit.name, exit_args)}")

        body_env = dict(hdr_env)
        self.cur = b_body
        self._lower_stmts(st.body, body_env)
        if self.cur is not None:
            self.finish(self.fmt_jmp(b_hdr.name, [body_env[v] for v in loop_mut]))

        self.loop_stack.pop()
        self.blocks.append(b_exit)
        self.cur = b_exit
        for v, (r, _) in zip(loop_mut, exit_params):
            env[v] = r

    def _lower_for_range(self, st: V3ForRangeStmt, env: dict[str, str]) -> None:
        r_start = self._lower_expr(st.start, env)
        r_end = self._lower_expr(st.end, env)

        loop_mut = _collect_mutations(st.body, set(env.keys()) - {st.var})
        r_idx = self.new_reg()
        hdr_mut = [(self.new_reg(), self.c.fmt_v2_type(self.var_types[v])) for v in loop_mut]
        b_hdr = self.new_block([(r_idx, "i"), *hdr_mut])

        step_mut = [(self.new_reg(), self.c.fmt_v2_type(self.var_types[v])) for v in loop_mut]
        b_step = self.new_block(step_mut, attach=False)

        exit_mut = [(self.new_reg(), self.c.fmt_v2_type(self.var_types[v])) for v in loop_mut]
        b_exit = self.new_block(exit_mut, attach=False)

        self.finish(self.fmt_jmp(b_hdr.name, [r_start, *(env[v] for v in loop_mut)]))

        self.cur = b_hdr
        r_cmp = self.emit(f"<i {r_idx} {r_end}")
        b_body = self.new_block()
        self.finish(f"br {r_cmp} {b_body.name} {self.fmt_tgt(b_exit.name, [r for r, _ in hdr_mut])}")

        body_env = dict(env)
        for v, (r, _) in zip(loop_mut, hdr_mut):
            body_env[v] = r
        body_env[st.var] = r_idx

        ctx = _LoopCtx(b_step.name, b_exit.name, loop_mut)
        self.loop_stack.append(ctx)

        self.cur = b_body
        self._lower_stmts(st.body, body_env)
        if self.cur is not None:
            ctx.continue_used = True
            self.finish(self.fmt_jmp(b_step.name, [body_env[v] for v in loop_mut]))

        self.loop_stack.pop()
        if ctx.continue_used:
            self.blocks.append(b_step)
            self.cur = b_step
            r_next = self.emit(f"+i {r_idx} 1")
            self.finish(self.fmt_jmp(b_hdr.name, [r_next, *(r for r, _ in step_mut)]))

        self.blocks.append(b_exit)
        self.cur = b_exit
        for v, (r, _) in zip(loop_mut, exit_mut):
            env[v] = r

    def _lower_for_iter(self, st: V3ForIterStmt, env: dict[str, str]) -> None:
        it_t = self.c.tc.expr_types[id(st.iterable)]
        r_seq = self._lower_expr(st.iterable, env)
        r_len = self.emit(f"std.len({r_seq})")

        loop_mut = _collect_mutations(st.body, set(env.keys()) - {st.var})
        r_idx = self.new_reg()
        hdr_mut = [(self.new_reg(), self.c.fmt_v2_type(self.var_types[v])) for v in loop_mut]
        b_hdr = self.new_block([(r_idx, "i"), *hdr_mut])

        step_mut = [(self.new_reg(), self.c.fmt_v2_type(self.var_types[v])) for v in loop_mut]
        b_step = self.new_block(step_mut, attach=False)

        exit_mut = [(self.new_reg(), self.c.fmt_v2_type(self.var_types[v])) for v in loop_mut]
        b_exit = self.new_block(exit_mut, attach=False)

        self.finish(self.fmt_jmp(b_hdr.name, ["0", *(env[v] for v in loop_mut)]))

        self.cur = b_hdr
        r_cmp = self.emit(f"<i {r_idx} {r_len}")
        b_body = self.new_block()
        hdr_exit_args = [r for r, _ in hdr_mut]
        self.finish(f"br {r_cmp} {b_body.name} {self.fmt_tgt(b_exit.name, hdr_exit_args)}")

        body_env = dict(env)
        for v, (r, _) in zip(loop_mut, hdr_mut):
            body_env[v] = r

        self.cur = b_body
        if it_t == _S:
            r_i1 = self.emit(f"+i {r_idx} 1")
            r_elem = self.emit(f"std.str_slice({r_seq} {r_idx} {r_i1})")
            body_env[st.var] = r_elem
        else:
            assert isinstance(it_t, ListType)
            r_opt = self.emit(f"std.list_get({r_seq} {r_idx})")
            r_elem = self.new_reg()
            b_elem = self.new_block([(r_elem, self.c.fmt_v2_type(it_t.elem))])
            self.finish(f"match {r_opt} {{ 0:{self.fmt_tgt(b_exit.name, hdr_exit_args)} 1:{b_elem.name} }}")
            self.cur = b_elem
            body_env[st.var] = r_elem

        ctx = _LoopCtx(b_step.name, b_exit.name, loop_mut)
        self.loop_stack.append(ctx)

        self._lower_stmts(st.body, body_env)
        if self.cur is not None:
            ctx.continue_used = True
            self.finish(self.fmt_jmp(b_step.name, [body_env[v] for v in loop_mut]))

        self.loop_stack.pop()
        if ctx.continue_used:
            self.blocks.append(b_step)
            self.cur = b_step
            r_next = self.emit(f"+i {r_idx} 1")
            self.finish(self.fmt_jmp(b_hdr.name, [r_next, *(r for r, _ in step_mut)]))

        self.blocks.append(b_exit)
        self.cur = b_exit
        for v, (r, _) in zip(loop_mut, exit_mut):
            env[v] = r

    def _lower_match(self, st: V3MatchStmt, env: dict[str, str]) -> None:
        sc_t = self.c.tc.expr_types[id(st.scrutinee)]
        r_scrut = self._lower_expr(st.scrutinee, env)
        b_match = self.cur
        assert b_match is not None

        if isinstance(sc_t, OptType):
            payloads: dict[int, tuple[TypeNode, ...]] = {0: (), 1: (sc_t.inner,)}
        elif isinstance(sc_t, ResType):
            payloads = {0: (sc_t.ok,), 1: (sc_t.err,)}
        else:
            assert isinstance(sc_t, NamedType)
            payloads = {v.tag: v.fields for v in self.c.tc.sums[sc_t.name].variants}

        all_arm_stmts = tuple(s for arm in st.arms for s in arm.body)
        mut_vars = _collect_mutations(all_arm_stmts, set(env.keys()))

        arm_specs: list[str] = []
        arm_blocks: list[tuple[_BB, dict[str, str], tuple[V3Stmt, ...]]] = []

        for arm in st.arms:
            pat = arm.pattern
            arm_env = dict(env)
            if pat.kind == "wild":
                b_arm = self.new_block()
                arm_specs.append(f"_:{b_arm.name}")
            else:
                assert pat.tag is not None
                p_fields = payloads[pat.tag]
                b_params: list[tuple[str, str]] = []
                for idx, ft in enumerate(p_fields):
                    r_p = self.new_reg()
                    b_params.append((r_p, self.c.fmt_v2_type(ft)))
                    if pat.has_parens and pat.bindings[idx] != "_":
                        arm_env[pat.bindings[idx]] = r_p
                b_arm = self.new_block(b_params)
                arm_specs.append(f"{pat.tag}:{b_arm.name}")
            arm_blocks.append((b_arm, arm_env, arm.body))

        b_match.terminator = f"match {r_scrut} {{ {' '.join(arm_specs)} }}"

        exits: list[tuple[_BB, dict[str, str]]] = []
        for b_arm, arm_env, body in arm_blocks:
            self.cur = b_arm
            self._lower_stmts(body, arm_env)
            if self.cur is not None:
                exits.append((self.cur, arm_env))

        self._merge_exits(exits, mut_vars, env)

    # --- Ausdrücke ---
    def _lower_expr(self, expr: V3Expr, env: dict[str, str]) -> str:
        if isinstance(expr, V3IntLit):
            return str(expr.value)
        if isinstance(expr, V3FloatLit):
            return _fmt_v2_float(expr.value)
        if isinstance(expr, V3BoolLit):
            return "true" if expr.value else "false"
        if isinstance(expr, V3StrLit):
            return _escape_v2_str(expr.value)
        if isinstance(expr, V3UnitLit):
            return "()"

        if isinstance(expr, V3NoneLit):
            t = self.c.tc.expr_types[id(expr)]
            assert isinstance(t, OptType)
            return self.emit(f"new opt<{self.c.fmt_v2_type(t.inner)}>.0()")

        if isinstance(expr, V3SomeExpr):
            t = self.c.tc.expr_types[id(expr)]
            assert isinstance(t, OptType)
            v = self._lower_expr(expr.value, env)
            return self.emit(f"new opt<{self.c.fmt_v2_type(t.inner)}>.1({v})")

        if isinstance(expr, V3OkExpr):
            t = self.c.tc.expr_types[id(expr)]
            assert isinstance(t, ResType)
            v = self._lower_expr(expr.value, env)
            return self.emit(f"new res<{self.c.fmt_v2_type(t.ok)} {self.c.fmt_v2_type(t.err)}>.0({v})")

        if isinstance(expr, V3ErrExpr):
            t = self.c.tc.expr_types[id(expr)]
            assert isinstance(t, ResType)
            v = self._lower_expr(expr.value, env)
            return self.emit(f"new res<{self.c.fmt_v2_type(t.ok)} {self.c.fmt_v2_type(t.err)}>.1({v})")

        if isinstance(expr, V3VarExpr):
            if expr.name in env:
                return env[expr.name]
            return self.c.func_id_map[expr.name]

        if isinstance(expr, V3ListLit):
            t = self.c.tc.expr_types[id(expr)]
            assert isinstance(t, ListType)
            vals = [self._lower_expr(it, env) for it in expr.items]
            return self.emit(f"new [{self.c.fmt_v2_type(t.elem)}]({' '.join(vals)})")

        if isinstance(expr, V3MapLit):
            t = self.c.tc.expr_types[id(expr)]
            assert isinstance(t, MapType)
            m = self.emit(f"new {{{self.c.fmt_v2_type(t.key)}:{self.c.fmt_v2_type(t.val)}}}()")
            for k, v in expr.entries:
                rk = self._lower_expr(k, env)
                rv = self._lower_expr(v, env)
                m = self.emit(f"std.map_set({m} {rk} {rv})")
            return m

        if isinstance(expr, V3UnaryExpr):
            ot = self.c.tc.expr_types[id(expr.operand)]
            v = self._lower_expr(expr.operand, env)
            if expr.op == "!":
                return self.emit(f"not {v}")
            return self.emit(f"{'negi' if ot == _I else 'negf'} {v}")

        if isinstance(expr, V3BinaryExpr):
            return self._lower_binary(expr, env)

        if isinstance(expr, V3IndexExpr):
            tt = self.c.tc.expr_types[id(expr.target)]
            rt = self._lower_expr(expr.target, env)
            ri = self._lower_expr(expr.index, env)
            if tt == _S:
                ri1 = self.emit(f"+i {ri} 1")
                return self.emit(f"std.str_slice({rt} {ri} {ri1})")
            if isinstance(tt, ListType):
                return self.emit(f"std.list_get({rt} {ri})")
            return self.emit(f"std.map_get({rt} {ri})")

        if isinstance(expr, V3SliceExpr):
            tt = self.c.tc.expr_types[id(expr.target)]
            rt = self._lower_expr(expr.target, env)
            rs = self._lower_expr(expr.start, env)
            re_ = self._lower_expr(expr.end, env)
            fn_name = "str_slice" if tt == _S else "list_slice"
            return self.emit(f"std.{fn_name}({rt} {rs} {re_})")

        if isinstance(expr, V3FieldExpr):
            if isinstance(expr.target, V3VarExpr) and expr.target.name in self.c.tc.sums and expr.target.name not in env:
                tid = self.c.type_id_map[expr.target.name]
                return self.emit(f"new {tid}.{expr.index}()")
            rt = self._lower_expr(expr.target, env)
            return self.emit(f"get {rt}.{expr.index}")

        if isinstance(expr, V3TryExpr):
            ot = self.c.tc.expr_types[id(expr.operand)]
            r_val = self._lower_expr(expr.operand, env)
            if isinstance(ot, ResType):
                fn_ret = self.fn.ret_type
                assert isinstance(fn_ret, ResType)
                r_ok = self.new_reg()
                r_err = self.new_reg()
                b_ok = self.new_block([(r_ok, self.c.fmt_v2_type(ot.ok))])
                b_err = self.new_block([(r_err, self.c.fmt_v2_type(ot.err))])
                self.finish(f"match {r_val} {{ 0:{b_ok.name} 1:{b_err.name} }}")
                self.cur = b_err
                r_ret = self.emit(
                    f"new res<{self.c.fmt_v2_type(fn_ret.ok)} {self.c.fmt_v2_type(fn_ret.err)}>.1({r_err})"
                )
                self.finish(f"ret {r_ret}")
                self.cur = b_ok
                return r_ok
            assert isinstance(ot, OptType)
            fn_ret = self.fn.ret_type
            assert isinstance(fn_ret, OptType)
            r_some = self.new_reg()
            b_none = self.new_block()
            b_some = self.new_block([(r_some, self.c.fmt_v2_type(ot.inner))])
            self.finish(f"match {r_val} {{ 0:{b_none.name} 1:{b_some.name} }}")
            self.cur = b_none
            r_ret = self.emit(f"new opt<{self.c.fmt_v2_type(fn_ret.inner)}>.0()")
            self.finish(f"ret {r_ret}")
            self.cur = b_some
            return r_some

        if isinstance(expr, V3CallExpr):
            return self._lower_call(expr, env)

        raise AssertionError(f"Nicht unterstützter Ausdruck: {expr!r}")

    def _lower_binary(self, expr: V3BinaryExpr, env: dict[str, str]) -> str:
        op = expr.op
        if op == "??":
            lt = self.c.tc.expr_types[id(expr.left)]
            assert isinstance(lt, OptType)
            r_opt = self._lower_expr(expr.left, env)
            r_res = self.new_reg()
            b_fb = self.new_block()
            b_join = self.new_block([(r_res, self.c.fmt_v2_type(lt.inner))])
            self.finish(f"match {r_opt} {{ 0:{b_fb.name} 1:{b_join.name} }}")
            self.cur = b_fb
            r_rhs = self._lower_expr(expr.right, env)
            self.finish(f"jmp {b_join.name}({r_rhs})")
            self.cur = b_join
            return r_res

        if op in ("&&", "||"):
            r_l = self._lower_expr(expr.left, env)
            r_res = self.new_reg()
            b_rhs = self.new_block()
            b_join = self.new_block([(r_res, "b")])
            if op == "&&":
                self.finish(f"br {r_l} {b_rhs.name} {b_join.name}(false)")
            else:
                self.finish(f"br {r_l} {b_join.name}(true) {b_rhs.name}")
            self.cur = b_rhs
            r_r = self._lower_expr(expr.right, env)
            self.finish(f"jmp {b_join.name}({r_r})")
            self.cur = b_join
            return r_res

        lt = self.c.tc.expr_types[id(expr.left)]
        r_l = self._lower_expr(expr.left, env)
        r_r = self._lower_expr(expr.right, env)

        if op == "+" and lt == _S:
            return self.emit(f"std.str_cat({r_l} {r_r})")
        if op in ("<", "<=", ">", ">=") and lt == _S:
            r_cmp = self.emit(f"std.str_cmp({r_l} {r_r})")
            return self.emit(f"{op}i {r_cmp} 0")

        assert isinstance(lt, PrimType)
        return self.emit(f"{op}{lt.name} {r_l} {r_r}")

    def _lower_call(self, expr: V3CallExpr, env: dict[str, str]) -> str:
        callee = expr.callee

        # 1. Host-Call
        if isinstance(callee, V3AttrExpr) and isinstance(callee.target, V3VarExpr):
            args = [self._lower_expr(a, env) for a in expr.args]
            return self.emit(f"ext {callee.target.name}.{callee.attr}({' '.join(args)})")

        # 2. Summen-Konstruktor
        if isinstance(callee, V3FieldExpr) and isinstance(callee.target, V3VarExpr) and callee.target.name not in env:
            tid = self.c.type_id_map[callee.target.name]
            args = [self._lower_expr(a, env) for a in expr.args]
            return self.emit(f"new {tid}.{callee.index}({' '.join(args)})")

        # 3. Benannte Aufrufe
        if isinstance(callee, V3VarExpr):
            name = callee.name
            if name in env:
                args = [self._lower_expr(a, env) for a in expr.args]
                return self.emit(f"call {env[name]}({' '.join(args)})")
            if name in self.c.func_id_map:
                args = [self._lower_expr(a, env) for a in expr.args]
                return self.emit(f"call {self.c.func_id_map[name]}({' '.join(args)})")
            if name in self.c.tc.structs:
                tid = self.c.type_id_map[name]
                args = [self._lower_expr(a, env) for a in expr.args]
                return self.emit(f"new {tid}({' '.join(args)})")
            return self._lower_builtin(name, expr.args, env)

        # 4. Indirekter Aufruf
        r_fn = self._lower_expr(callee, env)
        args = [self._lower_expr(a, env) for a in expr.args]
        return self.emit(f"call {r_fn}({' '.join(args)})")

    def _lower_builtin(self, name: str, args: tuple[V3Expr, ...], env: dict[str, str]) -> str:
        if name in _CAST_BUILTINS:
            target = _CAST_BUILTINS[name]
            src_t = self.c.tc.expr_types[id(args[0])]
            v = self._lower_expr(args[0], env)
            if src_t == target:
                return v
            return self.emit(f"cast {self.c.fmt_v2_type(target)} {v}")

        if name in _MONO_BUILTINS:
            std_name = _MONO_BUILTINS[name][0]
            vals = [self._lower_expr(a, env) for a in args]
            return self.emit(f"std.{std_name}({' '.join(vals)})")

        if name == "len":
            return self.emit(f"std.len({self._lower_expr(args[0], env)})")
        if name == "push":
            a0 = self._lower_expr(args[0], env)
            a1 = self._lower_expr(args[1], env)
            return self.emit(f"std.list_push({a0} {a1})")
        if name == "set":
            a0 = self._lower_expr(args[0], env)
            a1 = self._lower_expr(args[1], env)
            a2 = self._lower_expr(args[2], env)
            return self.emit(f"std.map_set({a0} {a1} {a2})")
        if name == "del":
            a0 = self._lower_expr(args[0], env)
            a1 = self._lower_expr(args[1], env)
            return self.emit(f"std.map_del({a0} {a1})")
        if name == "keys":
            return self.emit(f"std.map_keys({self._lower_expr(args[0], env)})")
        if name in ("map", "fil", "red"):
            vals = [self._lower_expr(a, env) for a in args]
            return self.emit(f"std.{name}({' '.join(vals)})")

        if name == "is_digit":
            c = self._lower_expr(args[0], env)
            r_len = self.emit(f"std.len({c})")
            r_is1 = self.emit(f"==i {r_len} 1")
            r_c0 = self.emit(f'std.str_cmp({c} "0")')
            r_ge = self.emit(f">=i {r_c0} 0")
            r_c9 = self.emit(f'std.str_cmp({c} "9")')
            r_le = self.emit(f"<=i {r_c9} 0")
            r_rng = self.emit(f"&& {r_ge} {r_le}")
            return self.emit(f"&& {r_is1} {r_rng}")

        if name == "starts_with":
            s = self._lower_expr(args[0], env)
            p = self._lower_expr(args[1], env)
            r_lp = self.emit(f"std.len({p})")
            r_ls = self.emit(f"std.len({s})")
            r_oklen = self.emit(f">=i {r_ls} {r_lp}")
            r_sl = self.emit(f"std.str_slice({s} 0 {r_lp})")
            r_eq = self.emit(f"==s {r_sl} {p}")
            return self.emit(f"&& {r_oklen} {r_eq}")

        if name == "ok_or":
            r_opt = self._lower_expr(args[0], env)
            r_err = self._lower_expr(args[1], env)
            ot = self.c.tc.expr_types[id(args[0])]
            assert isinstance(ot, OptType)
            et = self.c.tc.expr_types[id(args[1])]
            res_t_str = f"res<{self.c.fmt_v2_type(ot.inner)} {self.c.fmt_v2_type(et)}>"
            r_some = self.new_reg()
            r_res = self.new_reg()
            b_none = self.new_block()
            b_some = self.new_block([(r_some, self.c.fmt_v2_type(ot.inner))])
            b_join = self.new_block([(r_res, res_t_str)])
            self.finish(f"match {r_opt} {{ 0:{b_none.name} 1:{b_some.name} }}")
            self.cur = b_none
            r_err_res = self.emit(f"new {res_t_str}.1({r_err})")
            self.finish(f"jmp {b_join.name}({r_err_res})")
            self.cur = b_some
            r_ok_res = self.emit(f"new {res_t_str}.0({r_some})")
            self.finish(f"jmp {b_join.name}({r_ok_res})")
            self.cur = b_join
            return r_res

        if name == "has":
            m = self._lower_expr(args[0], env)
            k = self._lower_expr(args[1], env)
            r_opt = self.emit(f"std.map_get({m} {k})")
            r_res = self.new_reg()
            b_join = self.new_block([(r_res, "b")])
            self.finish(f"match {r_opt} {{ 0:{b_join.name}(false) 1:{b_join.name}(true) }}")
            self.cur = b_join
            return r_res

        if name == "last":
            xs = self._lower_expr(args[0], env)
            r_n = self.emit(f"std.len({xs})")
            r_i = self.emit(f"-i {r_n} 1")
            return self.emit(f"std.list_get({xs} {r_i})")

        if name == "pop":
            xs = self._lower_expr(args[0], env)
            r_n = self.emit(f"std.len({xs})")
            r_i = self.emit(f"-i {r_n} 1")
            return self.emit(f"std.list_slice({xs} 0 {r_i})")

        if name == "remove":
            lt = self.c.tc.expr_types[id(args[0])]
            assert isinstance(lt, ListType) and isinstance(lt.elem, PrimType)
            helper_fid = self.c.ensure_remove_helper(lt.elem.name)
            xs = self._lower_expr(args[0], env)
            v = self._lower_expr(args[1], env)
            return self.emit(f"call {helper_fid}({xs} {v})")

        raise AssertionError(f"Unbekanntes Builtin '{name}'")


class V3Compiler:
    def __init__(
        self,
        program: V3Program,
        ext_registry: dict[str, FnType] | None = None,
    ) -> None:
        self.program = program
        self.ext_registry = DEFAULT_EXT_REGISTRY if ext_registry is None else ext_registry
        self.tc = V3TypeChecker(program, self.ext_registry)

        self.type_id_map: dict[str, str] = {
            decl.name: f"t{idx}" for idx, decl in enumerate(program.decls)
        }
        self.func_id_map: dict[str, str] = {}
        for idx, fn in enumerate(program.funcs):
            fid = f"f{idx}"
            self.func_id_map[fn.name] = fid
        if program.funcs and "f0" not in self.func_id_map:
            self.func_id_map["f0"] = "f0"
        self._next_helper_idx = len(program.funcs)
        self._remove_helpers: dict[str, tuple[str, str]] = {}

    def map_type(self, t: TypeNode) -> TypeNode:
        if isinstance(t, PrimType):
            return t
        if isinstance(t, NamedType):
            return NamedType(self.type_id_map[t.name])
        if isinstance(t, ListType):
            return ListType(self.map_type(t.elem))
        if isinstance(t, MapType):
            return MapType(self.map_type(t.key), self.map_type(t.val))
        if isinstance(t, OptType):
            return OptType(self.map_type(t.inner))
        if isinstance(t, ResType):
            return ResType(self.map_type(t.ok), self.map_type(t.err))
        if isinstance(t, FnType):
            return FnType(tuple(self.map_type(p) for p in t.params), self.map_type(t.ret))
        raise TypeError(f"Unbekannter Typ: {t!r}")

    def fmt_v2_type(self, t: TypeNode) -> str:
        return fmt_type(self.map_type(t))

    def ensure_remove_helper(self, prim: str) -> str:
        if prim in self._remove_helpers:
            return self._remove_helpers[prim][0]
        fid = f"f{self._next_helper_idx}"
        self._next_helper_idx += 1
        code = (
            f"F {fid} (a0:[{prim}] a1:{prim}) -> [{prim}] {{\n"
            f"b0:\n"
            f"r0 = new [{prim}]()\n"
            f"r1 = std.len(a0)\n"
            f"jmp b1(0 r0)\n"
            f"b1(r2:i r3:[{prim}]):\n"
            f"r4 = <i r2 r1\n"
            f"br r4 b2 b3\n"
            f"b2:\n"
            f"r5 = std.list_get(a0 r2)\n"
            f"match r5 {{ 0:b3 1:b4 }}\n"
            f"b4(r6:{prim}):\n"
            f"r7 = !={prim} r6 a1\n"
            f"r8 = +i r2 1\n"
            f"br r7 b5 b1(r8 r3)\n"
            f"b5:\n"
            f"r9 = std.list_push(r3 r6)\n"
            f"jmp b1(r8 r9)\n"
            f"b3:\n"
            f"ret r3\n"
            f"}}"
        )
        self._remove_helpers[prim] = (fid, code)
        return fid

    def compile(self, *, verify_backend: bool = True) -> str:
        diags = self.tc.check()
        if diags:
            raise V3CompileError(diags)

        out: list[str] = []
        for decl in self.program.decls:
            tid = self.type_id_map[decl.name]
            if isinstance(decl, V3StructDef):
                fields = " ".join(self.fmt_v2_type(f) for f in decl.fields)
                out.append(f"T {tid} {{ {fields} }}" if fields else f"T {tid} {{ }}")
            else:
                variants = " ".join(
                    f"{v.tag}:({' '.join(self.fmt_v2_type(f) for f in v.fields)})"
                    for v in decl.variants
                )
                out.append(f"E {tid} {{ {variants} }}")

        for fn in self.program.funcs:
            out.append(_FuncLowerer(self, fn).lower())

        for _, helper_code in self._remove_helpers.values():
            out.append(helper_code)

        v2_source = "\n".join(out) + "\n"
        if verify_backend:
            verify_or_raise(parse_v2(v2_source), self.ext_registry)
        return v2_source


def compile_v3(
    source: str,
    ext_registry: dict[str, FnType] | None = None,
    *,
    verify_backend: bool = True,
) -> str:
    return V3Compiler(parse_v3(source), ext_registry).compile(verify_backend=verify_backend)


# =============================================================================
# 4. End-to-End-Smoke-Tests (h02, h04, alle Kontrollfluss- & Builtin-Konstrukte)
# =============================================================================

if __name__ == "__main__":
    from llm_ir.runtime import Interpreter, ok, run_source

    H02_V3 = """\
fn f0(s: s) -> res<[s], s> {
if s == "" { ret ok([]) }
fields: [s] = []
cur = ""
st = 0
for c in s {
if st == 0 {
if c == "\\"" { st = 2 } else if c == "," { fields = push(fields, "") } else {
cur = c
st = 1
}
} else if st == 1 {
if c == "," {
fields = push(fields, cur)
cur = ""
st = 0
} else if c == "\\"" { ret err("quote") } else { cur = cur + c }
} else if st == 2 {
if c == "\\"" { st = 3 } else { cur = cur + c }
} else {
if c == "\\"" {
cur = cur + "\\""
st = 2
} else if c == "," {
fields = push(fields, cur)
cur = ""
st = 0
} else { ret err("after quote") }
}
}
if st == 2 { ret err("unclosed") }
ret ok(push(fields, cur))
}
"""

    H04_V3 = """\
T t0 { i, i }
fn f0(s: s) -> res<i, s> {
p = f2(s, 0)?
end = f1(s, p.1)
if end != len(s) { ret err("trailing") }
ret ok(p.0)
}
fn f1(s: s, pos: i) -> i {
i = pos
while i < len(s) && s[i] == " " { i = i + 1 }
ret i
}
fn f2(s: s, pos: i) -> res<t0, s> {
p = f3(s, pos)?
val = p.0
cur = p.1
while true {
cur = f1(s, cur)
c = s[cur]
if c == "+" || c == "-" {
q = f3(s, cur + 1)?
if c == "+" { val = val + q.0 } else { val = val - q.0 }
cur = q.1
} else { ret ok(t0(val, cur)) }
}
}
fn f3(s: s, pos: i) -> res<t0, s> {
p = f4(s, pos)?
val = p.0
cur = p.1
while true {
cur = f1(s, cur)
c = s[cur]
if c == "*" || c == "/" {
q = f4(s, cur + 1)?
if c == "*" { val = val * q.0 } else {
if q.0 == 0 { ret err("div_zero") }
val = val / q.0
}
cur = q.1
} else { ret ok(t0(val, cur)) }
}
}
fn f4(s: s, pos: i) -> res<t0, s> {
cur = f1(s, pos)
if cur >= len(s) { ret err("eof") }
if s[cur] == "-" {
p = f4(s, cur + 1)?
ret ok(t0(-p.0, p.1))
}
ret f5(s, cur)
}
fn f5(s: s, pos: i) -> res<t0, s> {
if pos >= len(s) { ret err("eof") }
if s[pos] == "(" {
p = f2(s, pos + 1)?
cur = f1(s, p.1)
if cur >= len(s) || s[cur] != ")" { ret err("missing )") }
ret ok(t0(p.0, cur + 1))
}
end = pos
while end < len(s) && is_digit(s[end]) { end = end + 1 }
if end == pos { ret err("bad token") }
v = parse_i(s[pos..end])?
ret ok(t0(v, end))
}
"""

    FEATURES_V3 = """\
fn f0(xs: [i]) -> i {
acc = 0
for i in 0..len(xs) {
v = xs[i] ?? 0
if v < 0 { continue }
if v == 99 { break }
acc = acc + v
}
cleaned = remove(xs, 99)
m = {"a": 10, "b": 20}
bonus = 0
if has(m, "a") && starts_with("hello", "he") {
bonus = (m["a"] ?? 0) + (last(pop(cleaned)) ?? 0)
}
ret acc + bonus
}
"""

    # Test 1: h02 (CSV-Parser)
    h02_v2 = compile_v3(H02_V3)
    h02_interp = Interpreter(parse_v2(h02_v2))
    assert h02_interp.call("f0", "") == ok(())
    assert h02_interp.call("f0", 'a,"b,c","d""e",') == ok(("a", "b,c", 'd"e', ""))
    assert h02_interp.call("f0", '""""') == ok(('"',))
    assert h02_interp.call("f0", 'a"b,c').tag == 1
    assert h02_interp.call("f0", '"a""').tag == 1
    print(f"PASS: h02_csv_quote_parser (v3={len(H02_V3)} chars -> v2={len(h02_v2)} chars)")

    # Test 2: h04 (Arithmetik-Parser)
    h04_v2 = compile_v3(H04_V3)
    h04_interp = Interpreter(parse_v2(h04_v2))
    assert h04_interp.call("f0", "10 - 3 - 2") == ok(5)
    assert h04_interp.call("f0", "--5 + -2 * -3") == ok(11)
    assert h04_interp.call("f0", "-7 / 2") == ok(-3)
    assert h04_interp.call("f0", "-(10 - (3 + 2))") == ok(-5)
    assert h04_interp.call("f0", "+5").tag == 1
    assert h04_interp.call("f0", "1 2").tag == 1
    assert h04_interp.call("f0", "1 / (2 - 2)").tag == 1
    print(f"PASS: h04_expr_calc_precedence (v3={len(H04_V3)} chars -> v2={len(h04_v2)} chars)")

    # Test 3: for-range, continue, break, ??, remove, has, starts_with, last, pop
    feat_v2 = compile_v3(FEATURES_V3)
    # xs = (5, -2, 3, 99, 4): acc = 5+3 = 8; cleaned = (5,-2,3,4); pop = (5,-2,3); last = 3; bonus = 10+3 = 13 -> 21
    res = run_source(feat_v2, "f0", (5, -2, 3, 99, 4))
    assert res == 21, f"Erwartet 21, erhalten {res}"
    print(f"PASS: FEATURES_V3 = {res}")

    # Test 4: Negativ-Test (Typechecker)
    try:
        compile_v3("fn f0(x: i) -> i {\ny = []\nret x\n}\n")
        raise AssertionError("Typfehler wurde nicht erkannt")
    except V3CompileError as exc:
        print(f"PASS: Negativ-Test erkannt -> {exc.diagnostics[0]}")