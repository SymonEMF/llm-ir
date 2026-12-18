from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable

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
    JumpTarget,
    ListCtor,
    ListLit,
    ListType,
    MapCtor,
    MapLit,
    MapType,
    MatchTerm,
    NamedType,
    NewExpr,
    OptCtor,
    OptType,
    PrimType,
    Program,
    RegRef,
    ResCtor,
    ResType,
    RetTerm,
    Span,
    StdCallExpr,
    StrLit,
    StructCtor,
    StructDef,
    SumCtor,
    SumDef,
    TypeNode,
    UnitLit,
    UnOpExpr,
    ValExpr,
    ValNode,
    parse,
)


# =============================================================================
# 1. Diagnostik, Typ-Formatierung & Tabellen
# =============================================================================

@dataclass(frozen=True)
class Diagnostic:
    span: Span
    code: str
    message: str

    def __str__(self) -> str:
        return f"[{self.span}] {self.code}: {self.message}"


class IRVerifyError(Exception):
    def __init__(self, diagnostics: list[Diagnostic]) -> None:
        self.diagnostics = diagnostics
        summary = "\n".join(str(d) for d in diagnostics)
        super().__init__(f"{len(diagnostics)} Verifikationsfehler:\n{summary}")


def fmt_type(t: TypeNode) -> str:
    if isinstance(t, PrimType):
        return t.name
    if isinstance(t, NamedType):
        return t.name
    if isinstance(t, ListType):
        return f"[{fmt_type(t.elem)}]"
    if isinstance(t, MapType):
        return f"{{{fmt_type(t.key)}:{fmt_type(t.val)}}}"
    if isinstance(t, OptType):
        return f"opt<{fmt_type(t.inner)}>"
    if isinstance(t, ResType):
        return f"res<{fmt_type(t.ok)} {fmt_type(t.err)}>"
    if isinstance(t, FnType):
        params = " ".join(fmt_type(p) for p in t.params)
        sep = " " if params else ""
        return f"fn({params}{sep}->{fmt_type(t.ret)})"
    raise TypeError(f"Unbekannter Typ-Knoten: {t!r}")


_U = PrimType("u")
_I = PrimType("i")
_F = PrimType("f")
_B = PrimType("b")
_S = PrimType("s")

_VALID_MAP_KEYS = frozenset({_I, _S, _B})

_BINOP_SIGS: dict[str, tuple[TypeNode, TypeNode, TypeNode]] = {
    "+i": (_I, _I, _I), "-i": (_I, _I, _I), "*i": (_I, _I, _I),
    "/i": (_I, _I, _I), "%i": (_I, _I, _I),
    "+f": (_F, _F, _F), "-f": (_F, _F, _F), "*f": (_F, _F, _F), "/f": (_F, _F, _F),
    "==i": (_I, _I, _B), "!=i": (_I, _I, _B), "<i": (_I, _I, _B),
    "<=i": (_I, _I, _B), ">i": (_I, _I, _B), ">=i": (_I, _I, _B),
    "==f": (_F, _F, _B), "!=f": (_F, _F, _B), "<f": (_F, _F, _B),
    "<=f": (_F, _F, _B), ">f": (_F, _F, _B), ">=f": (_F, _F, _B),
    "==s": (_S, _S, _B), "!=s": (_S, _S, _B),
    "==b": (_B, _B, _B), "!=b": (_B, _B, _B),
    "&&": (_B, _B, _B), "||": (_B, _B, _B),
}

_UNOP_SIGS: dict[str, tuple[TypeNode, TypeNode]] = {
    "negi": (_I, _I),
    "negf": (_F, _F),
    "not": (_B, _B),
}

# Infallible Casts; fehlbare Konvertierungen (z. B. s -> i) laufen über std.parse_*
_ALLOWED_CASTS: frozenset[tuple[TypeNode, TypeNode]] = frozenset({
    (_I, _F), (_F, _I),
    (_I, _B), (_B, _I),
    (_I, _S), (_F, _S), (_B, _S),
})

DEFAULT_EXT_REGISTRY: dict[str, FnType] = {
    "io.print": FnType((_S,), _U),
    "io.eprint": FnType((_S,), _U),
    "io.read_line": FnType((), ResType(_S, _S)),
    "io.read_file": FnType((_S,), ResType(_S, _S)),
    "io.write_file": FnType((_S, _S), ResType(_U, _S)),
}


# =============================================================================
# 2. Verifier
# =============================================================================

class Verifier:
    def __init__(
        self,
        program: Program,
        ext_registry: dict[str, FnType] | None = None,
    ) -> None:
        self.program = program
        self.ext_registry = (
            DEFAULT_EXT_REGISTRY if ext_registry is None else ext_registry
        )
        self.diagnostics: list[Diagnostic] = []

        self.structs: dict[str, StructDef] = {}
        self.sums: dict[str, SumDef] = {}
        self.func_sigs: dict[str, FnType] = {}

    def error(self, span: Span, code: str, message: str) -> None:
        self.diagnostics.append(Diagnostic(span, code, message))

    def run(self) -> list[Diagnostic]:
        self._index_globals()
        self._check_decl_types()
        self._check_struct_cycles()
        for fn in self.program.funcs:
            self._verify_func(fn)
        return self.diagnostics

    # --- Stufe 1: Globale Symbole & Typen ---

    def _index_globals(self) -> None:
        for decl in self.program.decls:
            if decl.name in self.structs or decl.name in self.sums:
                self.error(decl.span, "E001", f"Doppelte Typ-Deklaration '{decl.name}'")
                continue
            if isinstance(decl, StructDef):
                self.structs[decl.name] = decl
            else:
                self.sums[decl.name] = decl
                self._check_sum_tags(decl)

        for fn in self.program.funcs:
            if fn.name in self.func_sigs:
                self.error(fn.span, "E002", f"Doppelte Funktions-Deklaration '{fn.name}'")
                continue
            self.func_sigs[fn.name] = FnType(
                tuple(p.typ for p in fn.params), fn.ret_type
            )

    def _check_sum_tags(self, decl: SumDef) -> None:
        seen: set[int] = set()
        for v in decl.variants:
            if v.tag in seen:
                self.error(v.span, "E003", f"Doppelter Variant-Tag {v.tag} in '{decl.name}'")
            seen.add(v.tag)
        expected = set(range(len(decl.variants)))
        if seen != expected:
            self.error(
                decl.span,
                "E004",
                f"Variant-Tags in '{decl.name}' müssen lückenlos 0..{len(decl.variants) - 1} sein",
            )

    def _check_type_wf(self, t: TypeNode, span: Span) -> bool:
        if isinstance(t, PrimType):
            return True
        if isinstance(t, NamedType):
            if t.name not in self.structs and t.name not in self.sums:
                self.error(span, "E005", f"Unbekannter Typ '{t.name}'")
                return False
            return True
        if isinstance(t, ListType):
            return self._check_type_wf(t.elem, span)
        if isinstance(t, MapType):
            ok_k = self._check_type_wf(t.key, span)
            ok_v = self._check_type_wf(t.val, span)
            if ok_k and t.key not in _VALID_MAP_KEYS:
                self.error(
                    span,
                    "E006",
                    f"Ungültiger Map-Key-Typ '{fmt_type(t.key)}' (erlaubt: i, s, b)",
                )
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

    def _check_struct_cycles(self) -> None:
        # 0 = unbesucht, 1 = aktiv, 2 = fertig
        state: dict[str, int] = {name: 0 for name in self.structs}

        def dfs(name: str, stack: list[str]) -> None:
            state[name] = 1
            for field in self.structs[name].fields:
                if isinstance(field, NamedType) and field.name in self.structs:
                    nxt = field.name
                    if state[nxt] == 1:
                        cycle = " -> ".join(stack[stack.index(nxt) :] + [nxt])
                        self.error(
                            self.structs[name].span,
                            "E007",
                            f"Direkter Wert-Zyklus in Struct-Definition: {cycle}",
                        )
                    elif state[nxt] == 0:
                        dfs(nxt, stack + [nxt])
            state[name] = 2

        for name in self.structs:
            if state[name] == 0:
                dfs(name, [name])

    # --- Stufe 2–4: Funktionsprüfung ---

    def _verify_func(self, fn: FuncDef) -> None:
        arg_types: dict[str, TypeNode] = {}
        for p in fn.params:
            if p.name in arg_types:
                self.error(p.span, "E101", f"Doppelter Funktionsparameter '{p.name}' in {fn.name}")
            else:
                arg_types[p.name] = p.typ

        blocks_by_name: dict[str, Block] = {}
        for blk in fn.blocks:
            if blk.name in blocks_by_name:
                self.error(blk.span, "E102", f"Doppelter Block '{blk.name}' in {fn.name}")
            else:
                blocks_by_name[blk.name] = blk

        entry = fn.blocks[0]
        if entry.params:
            self.error(
                entry.span,
                "E103",
                f"Einstiegsblock '{entry.name}' in {fn.name} darf keine Block-Parameter haben",
            )

        # SSA: Jedes Register rN darf je Funktion höchstens einmal definiert werden
        def_loc: dict[str, tuple[str, int, Span]] = {}
        for blk in fn.blocks:
            for p in blk.params:
                self._check_type_wf(p.typ, p.span)
                if p.name in def_loc:
                    prev_span = def_loc[p.name][2]
                    self.error(
                        p.span,
                        "E201",
                        f"SSA-Verletzung: '{p.name}' bereits definiert bei {prev_span}",
                    )
                else:
                    def_loc[p.name] = (blk.name, -1, p.span)

            for idx, instr in enumerate(blk.instrs):
                if instr.target in def_loc:
                    prev_span = def_loc[instr.target][2]
                    self.error(
                        instr.span,
                        "E201",
                        f"SSA-Verletzung: '{instr.target}' bereits definiert bei {prev_span}",
                    )
                else:
                    def_loc[instr.target] = (blk.name, idx, instr.span)

        # CFG aufbauen & Sprungziele prüfen
        succs: dict[str, list[str]] = {b.name: [] for b in blocks_by_name.values()}
        preds: dict[str, list[str]] = {b.name: [] for b in blocks_by_name.values()}

        for blk in blocks_by_name.values():
            for tgt in self._iter_jump_targets(blk.terminator):
                if tgt.block not in blocks_by_name:
                    self.error(
                        tgt.span,
                        "E104",
                        f"Unbekanntes Sprungziel '{tgt.block}' in {fn.name}.{blk.name}",
                    )
                else:
                    succs[blk.name].append(tgt.block)
                    preds[tgt.block].append(blk.name)

        # Erreichbarkeit ab Einstiegsblock
        reachable: set[str] = set()
        queue: deque[str] = deque([entry.name])
        while queue:
            cur = queue.popleft()
            if cur in reachable:
                continue
            reachable.add(cur)
            for nxt in succs[cur]:
                if nxt not in reachable:
                    queue.append(nxt)

        for blk in blocks_by_name.values():
            if blk.name not in reachable:
                self.error(
                    blk.span,
                    "E105",
                    f"Unerreichbarer Block '{blk.name}' in {fn.name}",
                )

        # Dominator-Mengen (Fixpunkt) & Dominator-Baum
        dom = self._compute_dominators(entry.name, reachable, preds)
        dom_order = self._dominator_preorder(entry.name, reachable, dom)

        # Register-Typen in Dominator-Preorder bestimmen und Def-before-Use + Typen prüfen
        reg_types: dict[str, TypeNode] = {}

        # Zuerst Block-Parameter aller erreichbaren Blöcke registrieren
        for bname in dom_order:
            for p in blocks_by_name[bname].params:
                reg_types[p.name] = p.typ

        # Instruktionen in Dominator-Preorder prüfen (jeder Dominator wird vor seinen Nutzern typisiert)
        for bname in dom_order:
            blk = blocks_by_name[bname]
            for idx, instr in enumerate(blk.instrs):
                self._check_expr_dominance(instr.expr, bname, idx, def_loc, dom)
                res_type = self._typecheck_expr(
                    instr.expr, instr.span, arg_types, reg_types
                )
                if res_type is not None:
                    reg_types[instr.target] = res_type

        # Terminatoren prüfen (nachdem alle Register-Typen bekannt sind, inkl. Rücksprünge in Schleifen)
        for bname in dom_order:
            blk = blocks_by_name[bname]
            term_pos = len(blk.instrs)
            self._check_term_dominance(blk.terminator, bname, term_pos, def_loc, dom)
            self._typecheck_terminator(
                fn, blk, blocks_by_name, arg_types, reg_types
            )

    @staticmethod
    def _iter_jump_targets(term: object) -> list[JumpTarget]:
        if isinstance(term, JmpTerm):
            return [term.target]
        if isinstance(term, BrTerm):
            return [term.if_true, term.if_false]
        if isinstance(term, MatchTerm):
            return [arm.target for arm in term.arms]
        return []

    @staticmethod
    def _compute_dominators(
        entry: str,
        reachable: set[str],
        preds: dict[str, list[str]],
    ) -> dict[str, set[str]]:
        dom: dict[str, set[str]] = {
            b: ({entry} if b == entry else set(reachable)) for b in reachable
        }
        changed = True
        while changed:
            changed = False
            for b in reachable:
                if b == entry:
                    continue
                reach_preds = [p for p in preds[b] if p in reachable]
                new_dom = {b} | set.intersection(*(dom[p] for p in reach_preds))
                if new_dom != dom[b]:
                    dom[b] = new_dom
                    changed = True
        return dom

    @staticmethod
    def _dominator_preorder(
        entry: str,
        reachable: set[str],
        dom: dict[str, set[str]],
    ) -> list[str]:
        children: dict[str, list[str]] = {b: [] for b in reachable}
        for b in reachable:
            if b == entry:
                continue
            strict_len = len(dom[b]) - 1
            for candidate in dom[b]:
                if candidate != b and len(dom[candidate]) == strict_len:
                    children[candidate].append(b)
                    break

        order: list[str] = []
        stack = [entry]
        while stack:
            cur = stack.pop()
            order.append(cur)
            for child in reversed(children[cur]):
                stack.append(child)
        return order

    # --- Stufe 3: Dominanz- / Def-before-Use-Prüfung ---

    def _check_val_dominance(
        self,
        val: ValNode,
        cur_block: str,
        cur_pos: int,
        def_loc: dict[str, tuple[str, int, Span]],
        dom: dict[str, set[str]],
    ) -> None:
        if isinstance(val, RegRef):
            if val.name not in def_loc:
                self.error(val.span, "E202", f"Undefiniertes Register '{val.name}'")
                return
            def_block, def_pos, _ = def_loc[val.name]
            if def_block == cur_block:
                if def_pos >= cur_pos:
                    self.error(
                        val.span,
                        "E203",
                        f"Register '{val.name}' wird vor seiner Definition in '{cur_block}' verwendet",
                    )
            elif def_block not in dom[cur_block]:
                self.error(
                    val.span,
                    "E204",
                    f"Dominanz-Verletzung: '{val.name}' (aus '{def_block}') dominiert '{cur_block}' nicht",
                )
        elif isinstance(val, ListLit):
            for item in val.items:
                self._check_val_dominance(item, cur_block, cur_pos, def_loc, dom)
        elif isinstance(val, MapLit):
            for k, v in val.entries:
                self._check_val_dominance(k, cur_block, cur_pos, def_loc, dom)
                self._check_val_dominance(v, cur_block, cur_pos, def_loc, dom)

    def _check_expr_dominance(
        self,
        expr: ExprNode,
        cur_block: str,
        cur_pos: int,
        def_loc: dict[str, tuple[str, int, Span]],
        dom: dict[str, set[str]],
    ) -> None:
        vals: list[ValNode] = []
        if isinstance(expr, BinOpExpr):
            vals = [expr.left, expr.right]
        elif isinstance(expr, UnOpExpr):
            vals = [expr.operand]
        elif isinstance(expr, CastExpr):
            vals = [expr.value]
        elif isinstance(expr, CallExpr):
            vals = [expr.callee, *expr.args]
        elif isinstance(expr, (StdCallExpr, ExtCallExpr, NewExpr)):
            vals = list(expr.args)
        elif isinstance(expr, GetExpr):
            vals = [expr.target]
        elif isinstance(expr, ValExpr):
            vals = [expr.value]

        for v in vals:
            self._check_val_dominance(v, cur_block, cur_pos, def_loc, dom)

    def _check_term_dominance(
        self,
        term: object,
        cur_block: str,
        cur_pos: int,
        def_loc: dict[str, tuple[str, int, Span]],
        dom: dict[str, set[str]],
    ) -> None:
        vals: list[ValNode] = []
        if isinstance(term, RetTerm):
            vals = [term.value]
        elif isinstance(term, JmpTerm):
            vals = list(term.target.args or ())
        elif isinstance(term, BrTerm):
            vals = [term.cond, *(term.if_true.args or ()), *(term.if_false.args or ())]
        elif isinstance(term, MatchTerm):
            vals = [term.scrutinee]
            for arm in term.arms:
                vals.extend(arm.target.args or ())

        for v in vals:
            self._check_val_dominance(v, cur_block, cur_pos, def_loc, dom)

    # --- Stufe 4: Typechecking ---

    def _type_of_val(
        self,
        val: ValNode,
        arg_types: dict[str, TypeNode],
        reg_types: dict[str, TypeNode],
    ) -> TypeNode | None:
        if isinstance(val, IntLit):
            return _I
        if isinstance(val, FloatLit):
            return _F
        if isinstance(val, BoolLit):
            return _B
        if isinstance(val, StrLit):
            return _S
        if isinstance(val, UnitLit):
            return _U
        if isinstance(val, ArgRef):
            if val.name not in arg_types:
                self.error(val.span, "E301", f"Unbekannter Funktionsparameter '{val.name}'")
                return None
            return arg_types[val.name]
        if isinstance(val, RegRef):
            return reg_types.get(val.name)
        if isinstance(val, FuncRef):
            if val.name not in self.func_sigs:
                self.error(val.span, "E302", f"Unbekannte Funktion '{val.name}'")
                return None
            return self.func_sigs[val.name]
        if isinstance(val, ListLit):
            if not val.items:
                self.error(
                    val.span,
                    "E303",
                    "Leeres Listenliteral '[]' ist nicht typisierbar – nutze 'new [T]()'",
                )
                return None
            first = self._type_of_val(val.items[0], arg_types, reg_types)
            for item in val.items[1:]:
                t = self._type_of_val(item, arg_types, reg_types)
                if first is not None and t is not None and t != first:
                    self.error(
                        item.span,
                        "E304",
                        f"Homogene Liste erwartet '{fmt_type(first)}', gefunden '{fmt_type(t)}'",
                    )
            return ListType(first) if first is not None else None
        if isinstance(val, MapLit):
            if not val.entries:
                self.error(
                    val.span,
                    "E303",
                    "Leeres Map-Literal '{}' ist nicht typisierbar – nutze 'new {K:V}()'",
                )
                return None
            first_k = self._type_of_val(val.entries[0][0], arg_types, reg_types)
            first_v = self._type_of_val(val.entries[0][1], arg_types, reg_types)
            if first_k is not None and first_k not in _VALID_MAP_KEYS:
                self.error(
                    val.entries[0][0].span,
                    "E006",
                    f"Ungültiger Map-Key-Typ '{fmt_type(first_k)}' (erlaubt: i, s, b)",
                )
            for k, v in val.entries[1:]:
                tk = self._type_of_val(k, arg_types, reg_types)
                tv = self._type_of_val(v, arg_types, reg_types)
                if first_k is not None and tk is not None and tk != first_k:
                    self.error(
                        k.span,
                        "E304",
                        f"Map-Key erwartet '{fmt_type(first_k)}', gefunden '{fmt_type(tk)}'",
                    )
                if first_v is not None and tv is not None and tv != first_v:
                    self.error(
                        v.span,
                        "E304",
                        f"Map-Wert erwartet '{fmt_type(first_v)}', gefunden '{fmt_type(tv)}'",
                    )
            return MapType(first_k, first_v) if (first_k and first_v) else None
        return None

    def _typecheck_expr(
        self,
        expr: ExprNode,
        span: Span,
        arg_types: dict[str, TypeNode],
        reg_types: dict[str, TypeNode],
    ) -> TypeNode | None:
        if isinstance(expr, BinOpExpr):
            lt = self._type_of_val(expr.left, arg_types, reg_types)
            rt = self._type_of_val(expr.right, arg_types, reg_types)
            exp_l, exp_r, ret = _BINOP_SIGS[expr.op]
            if lt is not None and lt != exp_l:
                self.error(
                    expr.left.span,
                    "E305",
                    f"Operator '{expr.op}' erwartet links '{fmt_type(exp_l)}', gefunden '{fmt_type(lt)}'",
                )
            if rt is not None and rt != exp_r:
                self.error(
                    expr.right.span,
                    "E305",
                    f"Operator '{expr.op}' erwartet rechts '{fmt_type(exp_r)}', gefunden '{fmt_type(rt)}'",
                )
            return ret

        if isinstance(expr, UnOpExpr):
            ot = self._type_of_val(expr.operand, arg_types, reg_types)
            exp_o, ret = _UNOP_SIGS[expr.op]
            if ot is not None and ot != exp_o:
                self.error(
                    expr.operand.span,
                    "E305",
                    f"Operator '{expr.op}' erwartet '{fmt_type(exp_o)}', gefunden '{fmt_type(ot)}'",
                )
            return ret

        if isinstance(expr, CastExpr):
            if not self._check_type_wf(expr.target_type, span):
                return None
            vt = self._type_of_val(expr.value, arg_types, reg_types)
            if vt is not None and vt != expr.target_type:
                if (vt, expr.target_type) not in _ALLOWED_CASTS:
                    self.error(
                        span,
                        "E306",
                        f"Ungültiger cast von '{fmt_type(vt)}' nach '{fmt_type(expr.target_type)}'",
                    )
            return expr.target_type

        if isinstance(expr, CallExpr):
            ct = self._type_of_val(expr.callee, arg_types, reg_types)
            if ct is None:
                return None
            if not isinstance(ct, FnType):
                self.error(
                    expr.callee.span,
                    "E307",
                    f"call erfordert Funktionstyp, gefunden '{fmt_type(ct)}'",
                )
                return None
            self._check_arg_types(expr.args, ct.params, span, "call", arg_types, reg_types)
            return ct.ret

        if isinstance(expr, StdCallExpr):
            return self._typecheck_std(expr, span, arg_types, reg_types)

        if isinstance(expr, ExtCallExpr):
            fqn = f"{expr.namespace}.{expr.name}"
            if fqn not in self.ext_registry:
                self.error(span, "E308", f"Unbekannte Host-Funktion 'ext {fqn}'")
                return None
            sig = self.ext_registry[fqn]
            self._check_arg_types(expr.args, sig.params, span, f"ext {fqn}", arg_types, reg_types)
            return sig.ret

        if isinstance(expr, NewExpr):
            return self._typecheck_new(expr, span, arg_types, reg_types)

        if isinstance(expr, GetExpr):
            tt = self._type_of_val(expr.target, arg_types, reg_types)
            if tt is None:
                return None
            if not isinstance(tt, NamedType) or tt.name not in self.structs:
                self.error(
                    expr.target.span,
                    "E309",
                    f"get erfordert Struct-Typ, gefunden '{fmt_type(tt)}'",
                )
                return None
            struct = self.structs[tt.name]
            if expr.index >= len(struct.fields):
                self.error(
                    span,
                    "E310",
                    f"Feldindex .{expr.index} außerhalb von Struct '{struct.name}' ({len(struct.fields)} Felder)",
                )
                return None
            return struct.fields[expr.index]

        if isinstance(expr, ValExpr):
            return self._type_of_val(expr.value, arg_types, reg_types)

        return None

    def _typecheck_new(
        self,
        expr: NewExpr,
        span: Span,
        arg_types: dict[str, TypeNode],
        reg_types: dict[str, TypeNode],
    ) -> TypeNode | None:
        ctor = expr.ctor
        if isinstance(ctor, StructCtor):
            if ctor.type_name not in self.structs:
                self.error(span, "E311", f"'{ctor.type_name}' ist kein Struct-Typ (für Summen-Typ nutze 'new {ctor.type_name}.tag(...)')")
                return None
            struct = self.structs[ctor.type_name]
            self._check_arg_types(expr.args, struct.fields, span, f"new {ctor.type_name}", arg_types, reg_types)
            return NamedType(ctor.type_name)

        if isinstance(ctor, SumCtor):
            if ctor.type_name not in self.sums:
                self.error(span, "E311", f"'{ctor.type_name}' ist kein Summen-Typ (E)")
                return None
            sdef = self.sums[ctor.type_name]
            variant = next((v for v in sdef.variants if v.tag == ctor.tag), None)
            if variant is None:
                self.error(span, "E312", f"Unbekannter Variant-Tag .{ctor.tag} in '{ctor.type_name}'")
                return None
            self._check_arg_types(expr.args, variant.fields, span, f"new {ctor.type_name}.{ctor.tag}", arg_types, reg_types)
            return NamedType(ctor.type_name)

        if isinstance(ctor, OptCtor):
            if not self._check_type_wf(ctor.inner, span):
                return None
            if ctor.tag == 0:
                self._check_arg_types(expr.args, (), span, "new opt.0 (None)", arg_types, reg_types)
            elif ctor.tag == 1:
                self._check_arg_types(expr.args, (ctor.inner,), span, "new opt.1 (Some)", arg_types, reg_types)
            else:
                self.error(span, "E312", f"opt<> erlaubt nur Tag 0 (None) oder 1 (Some), gefunden .{ctor.tag}")
            return OptType(ctor.inner)

        if isinstance(ctor, ResCtor):
            ok_wf = self._check_type_wf(ctor.ok, span)
            err_wf = self._check_type_wf(ctor.err, span)
            if not (ok_wf and err_wf):
                return None
            if ctor.tag == 0:
                self._check_arg_types(expr.args, (ctor.ok,), span, "new res.0 (Ok)", arg_types, reg_types)
            elif ctor.tag == 1:
                self._check_arg_types(expr.args, (ctor.err,), span, "new res.1 (Err)", arg_types, reg_types)
            else:
                self.error(span, "E312", f"res<> erlaubt nur Tag 0 (Ok) oder 1 (Err), gefunden .{ctor.tag}")
            return ResType(ctor.ok, ctor.err)

        if isinstance(ctor, ListCtor):
            if not self._check_type_wf(ctor.elem, span):
                return None
            for arg in expr.args:
                at = self._type_of_val(arg, arg_types, reg_types)
                if at is not None and at != ctor.elem:
                    self.error(
                        arg.span,
                        "E313",
                        f"new [{fmt_type(ctor.elem)}] erwartet '{fmt_type(ctor.elem)}', gefunden '{fmt_type(at)}'",
                    )
            return ListType(ctor.elem)

        if isinstance(ctor, MapCtor):
            mt = MapType(ctor.key, ctor.val)
            if not self._check_type_wf(mt, span):
                return None
            if expr.args:
                self.error(span, "E313", "new {K:V}() akzeptiert keine Argumente")
            return mt

        return None

    def _typecheck_std(
        self,
        expr: StdCallExpr,
        span: Span,
        arg_types: dict[str, TypeNode],
        reg_types: dict[str, TypeNode],
    ) -> TypeNode | None:
        name = expr.name
        ts = [self._type_of_val(a, arg_types, reg_types) for a in expr.args]
        if any(t is None for t in ts):
            return None
        # Narrowing für Typechecker
        arg_ts: list[TypeNode] = [t for t in ts if t is not None]

        def need_arity(n: int) -> bool:
            if len(arg_ts) != n:
                self.error(span, "E314", f"std.{name} erwartet {n} Argument(e), erhalten: {len(arg_ts)}")
                return False
            return True

        # --- Monomorphe Builtins ---
        mono_sigs: dict[str, tuple[tuple[TypeNode, ...], TypeNode]] = {
            "str_cat": ((_S, _S), _S),
            "str_split": ((_S, _S), ListType(_S)),
            "str_slice": ((_S, _I, _I), _S),
            "str_cmp": ((_S, _S), _I),
            "parse_int": ((_S,), ResType(_I, _S)),
            "parse_float": ((_S,), ResType(_F, _S)),
            "band": ((_I, _I), _I),
            "bor": ((_I, _I), _I),
            "bxor": ((_I, _I), _I),
            "shl": ((_I, _I), _I),
            "shr": ((_I, _I), _I),
        }
        if name in mono_sigs:
            exp_params, ret = mono_sigs[name]
            self._check_arg_types(expr.args, exp_params, span, f"std.{name}", arg_types, reg_types)
            return ret

        # --- Polymorphe Collection- & HOF-Builtins ---
        if name == "len":
            if not need_arity(1):
                return None
            if isinstance(arg_ts[0], (ListType, MapType)) or arg_ts[0] == _S:
                return _I
            self.error(span, "E315", f"std.len unterstützt '[T]', '{{K:V}}' oder 's', nicht '{fmt_type(arg_ts[0])}'")
            return None

        if name == "list_get":
            if not need_arity(2):
                return None
            if not isinstance(arg_ts[0], ListType) or arg_ts[1] != _I:
                self.error(span, "E315", "std.list_get erwartet ([T] i)")
                return None
            return OptType(arg_ts[0].elem)

        if name == "list_push":
            if not need_arity(2):
                return None
            if not isinstance(arg_ts[0], ListType) or arg_ts[1] != arg_ts[0].elem:
                self.error(span, "E315", "std.list_push erwartet ([T] T)")
                return None
            return arg_ts[0]

        if name == "list_slice":
            if not need_arity(3):
                return None
            if not isinstance(arg_ts[0], ListType) or arg_ts[1] != _I or arg_ts[2] != _I:
                self.error(span, "E315", "std.list_slice erwartet ([T] i i)")
                return None
            return arg_ts[0]

        if name == "map_get":
            if not need_arity(2):
                return None
            if not isinstance(arg_ts[0], MapType) or arg_ts[1] != arg_ts[0].key:
                self.error(span, "E315", "std.map_get erwartet ({K:V} K)")
                return None
            return OptType(arg_ts[0].val)

        if name == "map_set":
            if not need_arity(3):
                return None
            if not isinstance(arg_ts[0], MapType) or arg_ts[1] != arg_ts[0].key or arg_ts[2] != arg_ts[0].val:
                self.error(span, "E315", "std.map_set erwartet ({K:V} K V)")
                return None
            return arg_ts[0]

        if name == "map_del":
            if not need_arity(2):
                return None
            if not isinstance(arg_ts[0], MapType) or arg_ts[1] != arg_ts[0].key:
                self.error(span, "E315", "std.map_del erwartet ({K:V} K)")
                return None
            return arg_ts[0]

        if name == "map_keys":
            if not need_arity(1):
                return None
            if not isinstance(arg_ts[0], MapType):
                self.error(span, "E315", "std.map_keys erwartet ({K:V})")
                return None
            return ListType(arg_ts[0].key)

        if name == "map":
            if not need_arity(2):
                return None
            f_t, xs_t = arg_ts
            if not isinstance(f_t, FnType) or len(f_t.params) != 1 or not isinstance(xs_t, ListType):
                self.error(span, "E315", "std.map erwartet (fn(A -> B) [A])")
                return None
            if f_t.params[0] != xs_t.elem:
                self.error(
                    span,
                    "E315",
                    f"std.map Typkonflikt: Funktion erwartet '{fmt_type(f_t.params[0])}', Liste hat '{fmt_type(xs_t.elem)}'",
                )
                return None
            return ListType(f_t.ret)

        if name == "fil":
            if not need_arity(2):
                return None
            f_t, xs_t = arg_ts
            if not isinstance(f_t, FnType) or len(f_t.params) != 1 or f_t.ret != _B or not isinstance(xs_t, ListType):
                self.error(span, "E315", "std.fil erwartet (fn(A -> b) [A])")
                return None
            if f_t.params[0] != xs_t.elem:
                self.error(
                    span,
                    "E315",
                    f"std.fil Typkonflikt: Prädikat erwartet '{fmt_type(f_t.params[0])}', Liste hat '{fmt_type(xs_t.elem)}'",
                )
                return None
            return xs_t

        if name == "red":
            if not need_arity(3):
                return None
            f_t, xs_t, init_t = arg_ts
            if not isinstance(f_t, FnType) or len(f_t.params) != 2 or not isinstance(xs_t, ListType):
                self.error(span, "E315", "std.red erwartet (fn(Acc A -> Acc) [A] Acc)")
                return None
            acc_t, elem_t = f_t.params
            if acc_t != init_t or f_t.ret != init_t or elem_t != xs_t.elem:
                self.error(
                    span,
                    "E315",
                    f"std.red Typkonflikt: fn({fmt_type(acc_t)} {fmt_type(elem_t)} -> {fmt_type(f_t.ret)}) "
                    f"passt nicht zu [{fmt_type(xs_t.elem)}] und init '{fmt_type(init_t)}'",
                )
                return None
            return init_t

        self.error(span, "E316", f"Unbekannte Standardfunktion 'std.{name}'")
        return None

    def _typecheck_terminator(
        self,
        fn: FuncDef,
        blk: Block,
        blocks_by_name: dict[str, Block],
        arg_types: dict[str, TypeNode],
        reg_types: dict[str, TypeNode],
    ) -> None:
        term = blk.terminator
        if isinstance(term, RetTerm):
            vt = self._type_of_val(term.value, arg_types, reg_types)
            if vt is not None and vt != fn.ret_type:
                self.error(
                    term.span,
                    "E401",
                    f"ret liefert '{fmt_type(vt)}', Funktion {fn.name} erwartet '{fmt_type(fn.ret_type)}'",
                )
            return

        if isinstance(term, JmpTerm):
            self._check_jump_target(term.target, blocks_by_name, arg_types, reg_types)
            return

        if isinstance(term, BrTerm):
            ct = self._type_of_val(term.cond, arg_types, reg_types)
            if ct is not None and ct != _B:
                self.error(
                    term.cond.span,
                    "E402",
                    f"br-Bedingung muss Typ 'b' haben, gefunden '{fmt_type(ct)}'",
                )
            self._check_jump_target(term.if_true, blocks_by_name, arg_types, reg_types)
            self._check_jump_target(term.if_false, blocks_by_name, arg_types, reg_types)
            return

        if isinstance(term, MatchTerm):
            st = self._type_of_val(term.scrutinee, arg_types, reg_types)
            if st is None:
                return
            payloads = self._resolve_sum_payloads(st)
            if payloads is None:
                self.error(
                    term.scrutinee.span,
                    "E403",
                    f"match erfordert Summen-Typ (E), opt<> oder res<>, gefunden '{fmt_type(st)}'",
                )
                return

            seen_tags: set[int] = set()
            has_wildcard = False
            for idx, arm in enumerate(term.arms):
                if arm.tag is None:
                    if has_wildcard:
                        self.error(arm.span, "E404", "Doppelter Wildcard-Arm '_' in match")
                    if idx != len(term.arms) - 1:
                        self.error(arm.span, "E404", "Wildcard-Arm '_' muss der letzte Arm in match sein")
                    has_wildcard = True
                    self._check_jump_target(arm.target, blocks_by_name, arg_types, reg_types)
                else:
                    if arm.tag not in payloads:
                        self.error(
                            arm.span,
                            "E405",
                            f"Ungültiger match-Tag {arm.tag} für Typ '{fmt_type(st)}'",
                        )
                        continue
                    if arm.tag in seen_tags:
                        self.error(arm.span, "E405", f"Doppelter match-Tag {arm.tag}")
                        continue
                    seen_tags.add(arm.tag)

                    if arm.target.args is None:
                        # Implizites Entpacken der Variant-Payload in Block-Parameter
                        self._check_unpacked_target(arm.target, payloads[arm.tag], blocks_by_name)
                    else:
                        # Explizite Argumente (Payload wird verworfen)
                        self._check_jump_target(arm.target, blocks_by_name, arg_types, reg_types)

            if not has_wildcard:
                missing = sorted(set(payloads.keys()) - seen_tags)
                if missing:
                    self.error(
                        term.span,
                        "E406",
                        f"Nicht-exhaustives match für '{fmt_type(st)}': fehlende Tags {missing}",
                    )

    def _resolve_sum_payloads(self, t: TypeNode) -> dict[int, tuple[TypeNode, ...]] | None:
        if isinstance(t, OptType):
            return {0: (), 1: (t.inner,)}
        if isinstance(t, ResType):
            return {0: (t.ok,), 1: (t.err,)}
        if isinstance(t, NamedType) and t.name in self.sums:
            return {v.tag: v.fields for v in self.sums[t.name].variants}
        return None

    def _check_jump_target(
        self,
        tgt: JumpTarget,
        blocks_by_name: dict[str, Block],
        arg_types: dict[str, TypeNode],
        reg_types: dict[str, TypeNode],
    ) -> None:
        if tgt.block not in blocks_by_name:
            return
        dst = blocks_by_name[tgt.block]
        expected = tuple(p.typ for p in dst.params)
        actual_vals = tgt.args if tgt.args is not None else ()
        self._check_arg_types(
            actual_vals, expected, tgt.span, f"Sprung nach '{tgt.block}'", arg_types, reg_types
        )

    def _check_unpacked_target(
        self,
        tgt: JumpTarget,
        payload_types: tuple[TypeNode, ...],
        blocks_by_name: dict[str, Block],
    ) -> None:
        if tgt.block not in blocks_by_name:
            return
        dst = blocks_by_name[tgt.block]
        expected = tuple(p.typ for p in dst.params)
        if len(expected) != len(payload_types):
            self.error(
                tgt.span,
                "E407",
                f"match-Entpacken nach '{tgt.block}': Block hat {len(expected)} Parameter, "
                f"Variante liefert {len(payload_types)} Feld(er)",
            )
            return
        for i, (exp_t, pay_t) in enumerate(zip(expected, payload_types)):
            if exp_t != pay_t:
                self.error(
                    tgt.span,
                    "E407",
                    f"match-Entpacken nach '{tgt.block}' Parameter #{i}: "
                    f"Block erwartet '{fmt_type(exp_t)}', Variante liefert '{fmt_type(pay_t)}'",
                )

    def _check_arg_types(
        self,
        args: tuple[ValNode, ...],
        expected: tuple[TypeNode, ...],
        span: Span,
        context: str,
        arg_types: dict[str, TypeNode],
        reg_types: dict[str, TypeNode],
    ) -> None:
        if len(args) != len(expected):
            self.error(
                span,
                "E314",
                f"{context}: erwartet {len(expected)} Argument(e), erhalten {len(args)}",
            )
            return
        for idx, (arg, exp_t) in enumerate(zip(args, expected)):
            at = self._type_of_val(arg, arg_types, reg_types)
            if at is not None and at != exp_t:
                self.error(
                    arg.span,
                    "E315",
                    f"{context} Argument #{idx}: erwartet '{fmt_type(exp_t)}', gefunden '{fmt_type(at)}'",
                )


def verify(
    program: Program,
    ext_registry: dict[str, FnType] | None = None,
) -> list[Diagnostic]:
    return Verifier(program, ext_registry).run()


def verify_or_raise(
    program: Program,
    ext_registry: dict[str, FnType] | None = None,
) -> None:
    diags = verify(program, ext_registry)
    if diags:
        raise IRVerifyError(diags)


# =============================================================================
# 3. Tests (Positiv- & Negativfälle)
# =============================================================================

if __name__ == "__main__":
    VALID_SAMPLE = """\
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

    BAD_CASES: dict[str, str] = {
        "Dominanz-Verletzung (r1 aus b1 wird in b2 gelesen)": """\
F f0 (a0:b) -> i {
b0:
br a0 b1 b2
b1:
r1 = 10
jmp b3
b2:
r2 = +i r1 1
jmp b3
b3:
ret 0
}
""",
        "Nicht-exhaustives match + falscher Cast + doppeltes SSA-Register": """\
E t0 { 0:() 1:(i) 2:(s) }
F f0 (a0:t0) -> i {
b0:
r0 = cast i "123"
r0 = 42
match a0 { 0:b1 1:b2 }
b1:
ret r0
b2(r1:i):
ret r1
}
""",
    }

    diags = verify(parse(VALID_SAMPLE))
    assert not diags, f"Unerwartete Fehler im Valid-Sample: {diags}"
    print("PASS: VALID_SAMPLE (0 Fehler)")

    for label, src in BAD_CASES.items():
        errs = verify(parse(src))
        assert errs, f"Erwartete Fehler wurden nicht erkannt: {label}"
        print(f"\nPASS (Fehler korrekt erkannt) – {label}:")
        for e in errs:
            print(f"  {e}")