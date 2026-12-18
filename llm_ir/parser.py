from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Union


# =============================================================================
# 1. Positionen & Fehler
# =============================================================================

@dataclass(frozen=True)
class Span:
    line: int
    col: int

    def __str__(self) -> str:
        return f"{self.line}:{self.col}"


class IRParseError(Exception):
    def __init__(self, message: str, span: Span) -> None:
        super().__init__(f"[{span}] {message}")
        self.message = message
        self.span = span


# =============================================================================
# 2. AST-Definitionen (Abstract Syntax Tree)
# =============================================================================

# --- Typen ---
@dataclass(frozen=True)
class PrimType:
    name: str  # "u" | "i" | "f" | "b" | "s"

@dataclass(frozen=True)
class ListType:
    elem: TypeNode

@dataclass(frozen=True)
class MapType:
    key: TypeNode
    val: TypeNode

@dataclass(frozen=True)
class OptType:
    inner: TypeNode

@dataclass(frozen=True)
class ResType:
    ok: TypeNode
    err: TypeNode

@dataclass(frozen=True)
class FnType:
    params: tuple[TypeNode, ...]
    ret: TypeNode

@dataclass(frozen=True)
class NamedType:
    name: str  # z. B. "t0"

TypeNode = Union[PrimType, ListType, MapType, OptType, ResType, FnType, NamedType]


# --- Typ-Deklarationen ---
@dataclass(frozen=True)
class StructDef:
    name: str
    fields: tuple[TypeNode, ...]
    span: Span

@dataclass(frozen=True)
class VariantDef:
    tag: int
    fields: tuple[TypeNode, ...]
    span: Span

@dataclass(frozen=True)
class SumDef:
    name: str
    variants: tuple[VariantDef, ...]
    span: Span

DeclNode = Union[StructDef, SumDef]


# --- Werte & Literale ---
@dataclass(frozen=True)
class RegRef:
    name: str
    span: Span

@dataclass(frozen=True)
class ArgRef:
    name: str
    span: Span

@dataclass(frozen=True)
class FuncRef:
    name: str
    span: Span

@dataclass(frozen=True)
class IntLit:
    value: int
    span: Span

@dataclass(frozen=True)
class FloatLit:
    value: float
    span: Span

@dataclass(frozen=True)
class BoolLit:
    value: bool
    span: Span

@dataclass(frozen=True)
class StrLit:
    value: str
    span: Span

@dataclass(frozen=True)
class UnitLit:
    span: Span

@dataclass(frozen=True)
class ListLit:
    items: tuple[ValNode, ...]
    span: Span

@dataclass(frozen=True)
class MapLit:
    entries: tuple[tuple[ValNode, ValNode], ...]
    span: Span

ValNode = Union[
    RegRef, ArgRef, FuncRef,
    IntLit, FloatLit, BoolLit, StrLit, UnitLit, ListLit, MapLit,
]
CalleeNode = Union[FuncRef, RegRef, ArgRef]


# --- Konstruktor-Ziele für `new` ---
@dataclass(frozen=True)
class StructCtor:
    type_name: str

@dataclass(frozen=True)
class SumCtor:
    type_name: str
    tag: int

@dataclass(frozen=True)
class OptCtor:
    inner: TypeNode
    tag: int

@dataclass(frozen=True)
class ResCtor:
    ok: TypeNode
    err: TypeNode
    tag: int

@dataclass(frozen=True)
class ListCtor:
    elem: TypeNode

@dataclass(frozen=True)
class MapCtor:
    key: TypeNode
    val: TypeNode

CtorNode = Union[StructCtor, SumCtor, OptCtor, ResCtor, ListCtor, MapCtor]


# --- Ausdrücke (9 orthogonale Formen) ---
@dataclass(frozen=True)
class BinOpExpr:
    op: str
    left: ValNode
    right: ValNode

@dataclass(frozen=True)
class UnOpExpr:
    op: str
    operand: ValNode

@dataclass(frozen=True)
class CastExpr:
    target_type: TypeNode
    value: ValNode

@dataclass(frozen=True)
class CallExpr:
    callee: CalleeNode
    args: tuple[ValNode, ...]

@dataclass(frozen=True)
class StdCallExpr:
    name: str
    args: tuple[ValNode, ...]

@dataclass(frozen=True)
class ExtCallExpr:
    namespace: str
    name: str
    args: tuple[ValNode, ...]

@dataclass(frozen=True)
class NewExpr:
    ctor: CtorNode
    args: tuple[ValNode, ...]

@dataclass(frozen=True)
class GetExpr:
    target: ValNode
    index: int

@dataclass(frozen=True)
class ValExpr:
    value: ValNode

ExprNode = Union[
    BinOpExpr, UnOpExpr, CastExpr, CallExpr,
    StdCallExpr, ExtCallExpr, NewExpr, GetExpr, ValExpr,
]


# --- Instruktionen & Terminatoren ---
@dataclass(frozen=True)
class Instr:
    target: str  # reg-id
    expr: ExprNode
    span: Span

@dataclass(frozen=True)
class JumpTarget:
    block: str  # block-id
    args: tuple[ValNode, ...] | None  # None = ohne Klammern, (...) = explizit
    span: Span

@dataclass(frozen=True)
class MatchArm:
    tag: int | None  # None repräsentiert Wildcard "_"
    target: JumpTarget
    span: Span

@dataclass(frozen=True)
class RetTerm:
    value: ValNode
    span: Span

@dataclass(frozen=True)
class JmpTerm:
    target: JumpTarget
    span: Span

@dataclass(frozen=True)
class BrTerm:
    cond: ValNode
    if_true: JumpTarget
    if_false: JumpTarget
    span: Span

@dataclass(frozen=True)
class MatchTerm:
    scrutinee: ValNode
    arms: tuple[MatchArm, ...]
    span: Span

TermNode = Union[RetTerm, JmpTerm, BrTerm, MatchTerm]


# --- Blöcke, Funktionen, Programm ---
@dataclass(frozen=True)
class Param:
    name: str
    typ: TypeNode
    span: Span

@dataclass(frozen=True)
class Block:
    name: str
    params: tuple[Param, ...]
    instrs: tuple[Instr, ...]
    terminator: TermNode
    span: Span

@dataclass(frozen=True)
class FuncDef:
    name: str
    params: tuple[Param, ...]
    ret_type: TypeNode
    blocks: tuple[Block, ...]
    span: Span

@dataclass(frozen=True)
class Program:
    decls: tuple[DeclNode, ...]
    funcs: tuple[FuncDef, ...]


# =============================================================================
# 3. Lexer
# =============================================================================

@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    span: Span


_TOKEN_SPEC = [
    ("NEWLINE",    r"\r?\n"),
    ("WS",         r"[ \t]+"),
    ("OPT_LT",     r"opt<"),
    ("RES_LT",     r"res<"),
    ("ARROW",      r"->"),
    ("BINOP",      r"(?:==[ifsb]|!=[ifsb]|<=[if]|>=[if]|[+\-*/][if]|%i|<[if]|>[if])\b|&&|\|\|"),
    ("FLOAT",      r"-?[0-9]+\.[0-9]+"),
    ("INT",        r"-?[0-9]+"),
    ("STR",        r'"(?:[^"\\\n\r]|\\["\\ntr])*"'),
    ("UPPER",      r"[TEF]\b"),
    ("WORD",       r"[a-z][a-z0-9_]*"),
    ("UNDERSCORE", r"_"),
    ("LBRACE",     r"\{"),
    ("RBRACE",     r"\}"),
    ("LPAREN",     r"\("),
    ("RPAREN",     r"\)"),
    ("LBRACKET",   r"\["),
    ("RBRACKET",   r"\]"),
    ("GT",         r">"),
    ("COLON",      r":"),
    ("DOT",        r"\."),
    ("EQ",         r"="),
]

_MASTER_RE = re.compile("|".join(f"(?P<{name}>{pat})" for name, pat in _TOKEN_SPEC))

_NS_PATTERNS = (
    ("TYPE_ID",  re.compile(r"^t[0-9]+$")),
    ("FUNC_ID",  re.compile(r"^f[0-9]+$")),
    ("BLOCK_ID", re.compile(r"^b[0-9]+$")),
    ("ARG_ID",   re.compile(r"^a[0-9]+$")),
    ("REG_ID",   re.compile(r"^r[0-9]+$")),
)

_UNESCAPE_MAP = {'"': '"', "\\": "\\", "n": "\n", "t": "\t", "r": "\r"}
_UNESCAPE_RE = re.compile(r'\\(["\\ntr])')


def _classify_word(word: str) -> str:
    for kind, pat in _NS_PATTERNS:
        if pat.match(word):
            return kind
    return "IDENT"


def lex(source: str) -> list[Token]:
    tokens: list[Token] = []
    pos = 0
    line = 1
    line_start = 0
    n = len(source)

    while pos < n:
        match = _MASTER_RE.match(source, pos)
        if not match:
            col = pos - line_start + 1
            snippet = source[pos : pos + 12].split("\n", 1)[0]
            raise IRParseError(f"Unerwartetes Zeichen bei '{snippet}'", Span(line, col))

        kind = match.lastgroup
        assert kind is not None
        value = match.group()
        col = pos - line_start + 1
        span = Span(line, col)

        if kind == "WS":
            pass
        elif kind == "NEWLINE":
            tokens.append(Token("NEWLINE", "\n", span))
            line += 1
            line_start = match.end()
        elif kind == "WORD":
            tokens.append(Token(_classify_word(value), value, span))
        elif kind == "STR":
            unescaped = _UNESCAPE_RE.sub(lambda m: _UNESCAPE_MAP[m.group(1)], value[1:-1])
            tokens.append(Token("STR", unescaped, span))
        else:
            tokens.append(Token(kind, value, span))

        pos = match.end()

    tokens.append(Token("EOF", "", Span(line, pos - line_start + 1)))
    return tokens


# =============================================================================
# 4. Recursive-Descent-Parser
# =============================================================================

_PRIM_TYPES = frozenset({"u", "i", "f", "b", "s"})
_UN_OPS = frozenset({"negi", "negf", "not"})
_IDENT_KINDS = frozenset({"IDENT", "TYPE_ID", "FUNC_ID", "BLOCK_ID", "ARG_ID", "REG_ID"})


class Parser:
    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    # --- Token-Helfer ---
    def peek(self, offset: int = 0) -> Token:
        idx = min(self.pos + offset, len(self.tokens) - 1)
        return self.tokens[idx]

    def advance(self) -> Token:
        tok = self.tokens[self.pos]
        if tok.kind != "EOF":
            self.pos += 1
        return tok

    def check(self, kind: str, value: str | None = None) -> bool:
        tok = self.peek()
        return tok.kind == kind and (value is None or tok.value == value)

    def expect(self, kind: str, value: str | None = None) -> Token:
        tok = self.peek()
        if tok.kind != kind or (value is not None and tok.value != value):
            expected = f"{kind}('{value}')" if value is not None else kind
            raise IRParseError(f"Erwartet {expected}, gefunden {tok.kind}('{tok.value}')", tok.span)
        return self.advance()

    def expect_ident(self) -> Token:
        tok = self.peek()
        if tok.kind not in _IDENT_KINDS:
            raise IRParseError(f"Erwartet Bezeichner, gefunden {tok.kind}('{tok.value}')", tok.span)
        return self.advance()

    def expect_uint(self) -> int:
        tok = self.expect("INT")
        if tok.value.startswith("-"):
            raise IRParseError(f"Erwartet nicht-negative Ganzzahl, gefunden '{tok.value}'", tok.span)
        return int(tok.value)

    def expect_eol(self) -> None:
        if self.check("NEWLINE"):
            self.advance()
        elif not self.check("EOF"):
            tok = self.peek()
            raise IRParseError(f"Erwartet Zeilenumbruch, gefunden {tok.kind}('{tok.value}')", tok.span)

    def skip_blank_lines(self) -> None:
        while self.check("NEWLINE"):
            self.advance()

    # --- root ::= (decl "\n")* (func-def "\n")+ ---
    def parse_program(self) -> Program:
        decls: list[DeclNode] = []
        funcs: list[FuncDef] = []

        self.skip_blank_lines()
        while self.check("UPPER", "T") or self.check("UPPER", "E"):
            decls.append(self.parse_decl())
            self.expect_eol()
            self.skip_blank_lines()

        while self.check("UPPER", "F"):
            funcs.append(self.parse_func_def())
            self.expect_eol()
            self.skip_blank_lines()

        if not funcs:
            raise IRParseError("Programm muss mindestens eine Funktion (F) enthalten", self.peek().span)
        if not self.check("EOF"):
            tok = self.peek()
            raise IRParseError(f"Unerwartetes Token auf Top-Level: {tok.kind}('{tok.value}')", tok.span)

        return Program(tuple(decls), tuple(funcs))

    # --- decl ::= struct-def | sum-def ---
    def parse_decl(self) -> DeclNode:
        if self.check("UPPER", "T"):
            return self.parse_struct_def()
        return self.parse_sum_def()

    def parse_struct_def(self) -> StructDef:
        start = self.expect("UPPER", "T").span
        name = self.expect("TYPE_ID").value
        self.expect("LBRACE")
        fields: list[TypeNode] = []
        while not self.check("RBRACE"):
            fields.append(self.parse_type())
        self.expect("RBRACE")
        return StructDef(name, tuple(fields), start)

    def parse_sum_def(self) -> SumDef:
        start = self.expect("UPPER", "E").span
        name = self.expect("TYPE_ID").value
        self.expect("LBRACE")
        variants: list[VariantDef] = []
        while not self.check("RBRACE"):
            v_span = self.peek().span
            tag = self.expect_uint()
            self.expect("COLON")
            self.expect("LPAREN")
            v_fields: list[TypeNode] = []
            while not self.check("RPAREN"):
                v_fields.append(self.parse_type())
            self.expect("RPAREN")
            variants.append(VariantDef(tag, tuple(v_fields), v_span))
        if not variants:
            raise IRParseError("Summen-Typ (E) muss mindestens eine Variante enthalten", start)
        self.expect("RBRACE")
        return SumDef(name, tuple(variants), start)

    # --- type ---
    def parse_type(self) -> TypeNode:
        tok = self.peek()
        if tok.kind == "IDENT" and tok.value in _PRIM_TYPES:
            self.advance()
            return PrimType(tok.value)
        if tok.kind == "TYPE_ID":
            self.advance()
            return NamedType(tok.value)
        if tok.kind == "LBRACKET":
            self.advance()
            elem = self.parse_type()
            self.expect("RBRACKET")
            return ListType(elem)
        if tok.kind == "LBRACE":
            self.advance()
            key = self.parse_type()
            self.expect("COLON")
            val = self.parse_type()
            self.expect("RBRACE")
            return MapType(key, val)
        if tok.kind == "OPT_LT":
            self.advance()
            inner = self.parse_type()
            self.expect("GT")
            return OptType(inner)
        if tok.kind == "RES_LT":
            self.advance()
            ok = self.parse_type()
            err = self.parse_type()
            self.expect("GT")
            return ResType(ok, err)
        if tok.kind == "IDENT" and tok.value == "fn":
            self.advance()
            self.expect("LPAREN")
            params: list[TypeNode] = []
            while not self.check("ARROW"):
                params.append(self.parse_type())
            self.expect("ARROW")
            ret = self.parse_type()
            self.expect("RPAREN")
            return FnType(tuple(params), ret)
        raise IRParseError(f"Ungültiger Typ bei {tok.kind}('{tok.value}')", tok.span)

    # --- func-def ---
    def parse_func_def(self) -> FuncDef:
        start = self.expect("UPPER", "F").span
        name = self.expect("FUNC_ID").value
        self.expect("LPAREN")
        params: list[Param] = []
        while not self.check("RPAREN"):
            p_tok = self.expect("ARG_ID")
            self.expect("COLON")
            p_type = self.parse_type()
            params.append(Param(p_tok.value, p_type, p_tok.span))
        self.expect("RPAREN")
        self.expect("ARROW")
        ret_type = self.parse_type()
        self.expect("LBRACE")
        self.expect("NEWLINE")

        blocks: list[Block] = []
        while not self.check("RBRACE"):
            blocks.append(self.parse_block())
        if not blocks:
            raise IRParseError(f"Funktion {name} muss mindestens einen Basic Block enthalten", start)
        self.expect("RBRACE")
        return FuncDef(name, tuple(params), ret_type, tuple(blocks), start)

    # --- block ---
    def parse_block(self) -> Block:
        b_tok = self.expect("BLOCK_ID")
        params: list[Param] = []
        if self.check("LPAREN"):
            self.advance()
            while not self.check("RPAREN"):
                r_tok = self.expect("REG_ID")
                self.expect("COLON")
                r_type = self.parse_type()
                params.append(Param(r_tok.value, r_type, r_tok.span))
            if not params:
                raise IRParseError("Leere Block-Parameterliste '()' ist nicht zulässig", b_tok.span)
            self.expect("RPAREN")
        self.expect("COLON")
        self.expect("NEWLINE")

        instrs: list[Instr] = []
        while self.check("REG_ID"):
            instrs.append(self.parse_instr())

        term = self.parse_terminator()
        self.expect("NEWLINE")
        return Block(b_tok.value, tuple(params), tuple(instrs), term, b_tok.span)

    # --- instr & expr ---
    def parse_instr(self) -> Instr:
        r_tok = self.expect("REG_ID")
        self.expect("EQ")
        expr = self.parse_expr()
        self.expect("NEWLINE")
        return Instr(r_tok.value, expr, r_tok.span)

    def parse_expr(self) -> ExprNode:
        tok = self.peek()

        if tok.kind == "BINOP":
            self.advance()
            left = self.parse_val()
            right = self.parse_val()
            return BinOpExpr(tok.value, left, right)

        if tok.kind == "IDENT":
            if tok.value in _UN_OPS:
                self.advance()
                return UnOpExpr(tok.value, self.parse_val())
            if tok.value == "cast":
                self.advance()
                target_type = self.parse_type()
                return CastExpr(target_type, self.parse_val())
            if tok.value == "call":
                self.advance()
                callee = self.parse_callee()
                args = self.parse_arg_list()
                return CallExpr(callee, args)
            if tok.value == "std":
                self.advance()
                self.expect("DOT")
                fn_name = self.expect_ident().value
                args = self.parse_arg_list()
                return StdCallExpr(fn_name, args)
            if tok.value == "ext":
                self.advance()
                ns = self.expect_ident().value
                self.expect("DOT")
                fn_name = self.expect_ident().value
                args = self.parse_arg_list()
                return ExtCallExpr(ns, fn_name, args)
            if tok.value == "new":
                self.advance()
                ctor = self.parse_ctor_type()
                args = self.parse_arg_list()
                return NewExpr(ctor, args)
            if tok.value == "get":
                self.advance()
                target = self.parse_val()
                self.expect("DOT")
                index = self.expect_uint()
                return GetExpr(target, index)

        return ValExpr(self.parse_val())

    def parse_callee(self) -> CalleeNode:
        tok = self.peek()
        if tok.kind == "FUNC_ID":
            self.advance()
            return FuncRef(tok.value, tok.span)
        if tok.kind == "REG_ID":
            self.advance()
            return RegRef(tok.value, tok.span)
        if tok.kind == "ARG_ID":
            self.advance()
            return ArgRef(tok.value, tok.span)
        raise IRParseError(f"Ungültiges call-Ziel: {tok.kind}('{tok.value}')", tok.span)

    def parse_arg_list(self) -> tuple[ValNode, ...]:
        self.expect("LPAREN")
        args: list[ValNode] = []
        while not self.check("RPAREN"):
            args.append(self.parse_val())
        self.expect("RPAREN")
        return tuple(args)

    def parse_ctor_type(self) -> CtorNode:
        tok = self.peek()
        if tok.kind == "TYPE_ID":
            self.advance()
            if self.check("DOT"):
                self.advance()
                return SumCtor(tok.value, self.expect_uint())
            return StructCtor(tok.value)
        if tok.kind == "OPT_LT":
            self.advance()
            inner = self.parse_type()
            self.expect("GT")
            self.expect("DOT")
            return OptCtor(inner, self.expect_uint())
        if tok.kind == "RES_LT":
            self.advance()
            ok = self.parse_type()
            err = self.parse_type()
            self.expect("GT")
            self.expect("DOT")
            return ResCtor(ok, err, self.expect_uint())
        if tok.kind == "LBRACKET":
            self.advance()
            elem = self.parse_type()
            self.expect("RBRACKET")
            return ListCtor(elem)
        if tok.kind == "LBRACE":
            self.advance()
            key = self.parse_type()
            self.expect("COLON")
            val = self.parse_type()
            self.expect("RBRACE")
            return MapCtor(key, val)
        raise IRParseError(f"Ungültiger Konstruktor-Typ bei {tok.kind}('{tok.value}')", tok.span)

    # --- terminator ---
    def parse_terminator(self) -> TermNode:
        tok = self.peek()
        if tok.kind == "IDENT":
            if tok.value == "ret":
                self.advance()
                return RetTerm(self.parse_val(), tok.span)
            if tok.value == "jmp":
                self.advance()
                return JmpTerm(self.parse_jump_target(), tok.span)
            if tok.value == "br":
                self.advance()
                cond = self.parse_val()
                t_branch = self.parse_jump_target()
                f_branch = self.parse_jump_target()
                return BrTerm(cond, t_branch, f_branch, tok.span)
            if tok.value == "match":
                self.advance()
                scrutinee = self.parse_val()
                self.expect("LBRACE")
                arms: list[MatchArm] = []
                while not self.check("RBRACE"):
                    a_span = self.peek().span
                    if self.check("UNDERSCORE"):
                        self.advance()
                        tag = None
                    else:
                        tag = self.expect_uint()
                    self.expect("COLON")
                    target = self.parse_jump_target()
                    arms.append(MatchArm(tag, target, a_span))
                if not arms:
                    raise IRParseError("match benötigt mindestens einen Arm", tok.span)
                self.expect("RBRACE")
                return MatchTerm(scrutinee, tuple(arms), tok.span)
        raise IRParseError(
            f"Block muss mit ret/jmp/br/match enden, gefunden {tok.kind}('{tok.value}')",
            tok.span,
        )

    def parse_jump_target(self) -> JumpTarget:
        b_tok = self.expect("BLOCK_ID")
        args: tuple[ValNode, ...] | None = None
        if self.check("LPAREN"):
            parsed = self.parse_arg_list()
            if not parsed:
                raise IRParseError("Leere Argumentliste '()' am Sprungziel nicht zulässig", b_tok.span)
            args = parsed
        return JumpTarget(b_tok.value, args, b_tok.span)

    # --- val & literal ---
    def parse_val(self) -> ValNode:
        tok = self.peek()
        if tok.kind == "REG_ID":
            self.advance()
            return RegRef(tok.value, tok.span)
        if tok.kind == "ARG_ID":
            self.advance()
            return ArgRef(tok.value, tok.span)
        if tok.kind == "FUNC_ID":
            self.advance()
            return FuncRef(tok.value, tok.span)
        if tok.kind == "INT":
            self.advance()
            return IntLit(int(tok.value), tok.span)
        if tok.kind == "FLOAT":
            self.advance()
            return FloatLit(float(tok.value), tok.span)
        if tok.kind == "IDENT" and tok.value in ("true", "false"):
            self.advance()
            return BoolLit(tok.value == "true", tok.span)
        if tok.kind == "STR":
            self.advance()
            return StrLit(tok.value, tok.span)
        if tok.kind == "LPAREN":
            self.advance()
            self.expect("RPAREN")
            return UnitLit(tok.span)
        if tok.kind == "LBRACKET":
            self.advance()
            items: list[ValNode] = []
            while not self.check("RBRACKET"):
                items.append(self.parse_val())
            self.expect("RBRACKET")
            return ListLit(tuple(items), tok.span)
        if tok.kind == "LBRACE":
            self.advance()
            entries: list[tuple[ValNode, ValNode]] = []
            while not self.check("RBRACE"):
                k = self.parse_val()
                self.expect("COLON")
                v = self.parse_val()
                entries.append((k, v))
            self.expect("RBRACE")
            return MapLit(tuple(entries), tok.span)
        raise IRParseError(f"Ungültiger Wert bei {tok.kind}('{tok.value}')", tok.span)


def parse(source: str) -> Program:
    return Parser(lex(source)).parse_program()


# =============================================================================
# 5. Smoke-Test mit dem v0.2-Beispiel
# =============================================================================

if __name__ == "__main__":
    SAMPLE = """\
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
    prog = parse(SAMPLE)
    print(f"Parse OK: {len(prog.decls)} Typ-Deklarationen, {len(prog.funcs)} Funktionen")
    for fn in prog.funcs:
        print(f"  {fn.name}: {len(fn.blocks)} Blöcke -> {fn.ret_type}")