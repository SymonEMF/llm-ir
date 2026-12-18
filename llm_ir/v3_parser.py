from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Union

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
)


class V3ParseError(Exception):
    def __init__(self, message: str, span: Span) -> None:
        super().__init__(f"[{span}] {message}")
        self.message = message
        self.span = span


# =============================================================================
# 1. AST-Definitionen (llm-ir-v0.3)
# =============================================================================

@dataclass(frozen=True)
class V3StructDef:
    name: str
    fields: tuple[TypeNode, ...]
    span: Span

@dataclass(frozen=True)
class V3VariantDef:
    tag: int
    fields: tuple[TypeNode, ...]
    span: Span

@dataclass(frozen=True)
class V3SumDef:
    name: str
    variants: tuple[V3VariantDef, ...]
    span: Span

V3DeclNode = Union[V3StructDef, V3SumDef]


@dataclass(frozen=True)
class V3Param:
    name: str
    typ: TypeNode
    span: Span


# --- Ausdrücke ---
@dataclass(frozen=True)
class V3IntLit:
    value: int
    span: Span

@dataclass(frozen=True)
class V3FloatLit:
    value: float
    span: Span

@dataclass(frozen=True)
class V3BoolLit:
    value: bool
    span: Span

@dataclass(frozen=True)
class V3StrLit:
    value: str
    span: Span

@dataclass(frozen=True)
class V3UnitLit:
    span: Span

@dataclass(frozen=True)
class V3NoneLit:
    span: Span

@dataclass(frozen=True)
class V3VarExpr:
    name: str
    span: Span

@dataclass(frozen=True)
class V3ListLit:
    items: tuple[V3Expr, ...]
    span: Span

@dataclass(frozen=True)
class V3MapLit:
    entries: tuple[tuple[V3Expr, V3Expr], ...]
    span: Span

@dataclass(frozen=True)
class V3OkExpr:
    value: V3Expr
    span: Span

@dataclass(frozen=True)
class V3ErrExpr:
    value: V3Expr
    span: Span

@dataclass(frozen=True)
class V3SomeExpr:
    value: V3Expr
    span: Span

@dataclass(frozen=True)
class V3UnaryExpr:
    op: str  # "-" | "!"
    operand: V3Expr
    span: Span

@dataclass(frozen=True)
class V3BinaryExpr:
    op: str  # "??" | "||" | "&&" | "==" | "!=" | "<" | "<=" | ">" | ">=" | "+" | "-" | "*" | "/" | "%"
    left: V3Expr
    right: V3Expr
    span: Span

@dataclass(frozen=True)
class V3CallExpr:
    callee: V3Expr
    args: tuple[V3Expr, ...]
    span: Span

@dataclass(frozen=True)
class V3IndexExpr:
    target: V3Expr
    index: V3Expr
    span: Span

@dataclass(frozen=True)
class V3SliceExpr:
    target: V3Expr
    start: V3Expr
    end: V3Expr
    span: Span

@dataclass(frozen=True)
class V3FieldExpr:
    target: V3Expr
    index: int
    span: Span

@dataclass(frozen=True)
class V3AttrExpr:
    target: V3Expr
    attr: str
    span: Span

@dataclass(frozen=True)
class V3TryExpr:
    operand: V3Expr
    span: Span

V3Expr = Union[
    V3IntLit, V3FloatLit, V3BoolLit, V3StrLit, V3UnitLit, V3NoneLit,
    V3VarExpr, V3ListLit, V3MapLit, V3OkExpr, V3ErrExpr, V3SomeExpr,
    V3UnaryExpr, V3BinaryExpr, V3CallExpr, V3IndexExpr, V3SliceExpr,
    V3FieldExpr, V3AttrExpr, V3TryExpr,
]


# --- Patterns & Statements ---
@dataclass(frozen=True)
class V3Pattern:
    kind: str  # "ok" | "err" | "some" | "none" | "tag" | "wild"
    tag: int | None
    bindings: tuple[str, ...]
    has_parens: bool
    span: Span

@dataclass(frozen=True)
class V3MatchArm:
    pattern: V3Pattern
    body: tuple[V3Stmt, ...]
    span: Span

@dataclass(frozen=True)
class V3AssignStmt:
    name: str
    typ: TypeNode | None
    value: V3Expr
    span: Span

@dataclass(frozen=True)
class V3RetStmt:
    value: V3Expr
    span: Span

@dataclass(frozen=True)
class V3BreakStmt:
    span: Span

@dataclass(frozen=True)
class V3ContinueStmt:
    span: Span

@dataclass(frozen=True)
class V3ExprStmt:
    expr: V3Expr
    span: Span

@dataclass(frozen=True)
class V3IfStmt:
    cond: V3Expr
    then_body: tuple[V3Stmt, ...]
    else_body: tuple[V3Stmt, ...]
    span: Span

@dataclass(frozen=True)
class V3WhileStmt:
    cond: V3Expr
    body: tuple[V3Stmt, ...]
    span: Span

@dataclass(frozen=True)
class V3ForRangeStmt:
    var: str
    start: V3Expr
    end: V3Expr
    body: tuple[V3Stmt, ...]
    span: Span

@dataclass(frozen=True)
class V3ForIterStmt:
    var: str
    iterable: V3Expr
    body: tuple[V3Stmt, ...]
    span: Span

@dataclass(frozen=True)
class V3MatchStmt:
    scrutinee: V3Expr
    arms: tuple[V3MatchArm, ...]
    span: Span

V3Stmt = Union[
    V3AssignStmt, V3RetStmt, V3BreakStmt, V3ContinueStmt, V3ExprStmt,
    V3IfStmt, V3WhileStmt, V3ForRangeStmt, V3ForIterStmt, V3MatchStmt,
]


@dataclass(frozen=True)
class V3FuncDef:
    name: str
    params: tuple[V3Param, ...]
    ret_type: TypeNode
    body: tuple[V3Stmt, ...]
    span: Span

@dataclass(frozen=True)
class V3Program:
    decls: tuple[V3DeclNode, ...]
    funcs: tuple[V3FuncDef, ...]


# =============================================================================
# 2. Lexer
# =============================================================================

@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    span: Span


_TOKEN_SPEC = [
    ("NEWLINE",  r"\r?\n"),
    ("COMMENT",  r"#[^\r\n]*"),
    ("WS",       r"[ \t]+"),
    ("ARROW",    r"->"),
    ("FATARROW", r"=>"),
    ("QQ",       r"\?\?"),
    ("OR",       r"\|\|"),
    ("AND",      r"&&"),
    ("EQEQ",     r"=="),
    ("NEQ",      r"!="),
    ("LE",       r"<="),
    ("GE",       r">="),
    ("DOTDOT",   r"\.\."),
    ("FLOAT",    r"[0-9]+\.[0-9]+"),
    ("INT",      r"[0-9]+"),
    ("STR",      r'"(?:[^"\\\n\r]|\\["\\ntr])*"'),
    ("IDENT",    r"[a-zA-Z_][a-zA-Z0-9_]*"),
    ("LBRACE",   r"\{"),
    ("RBRACE",   r"\}"),
    ("LPAREN",   r"\("),
    ("RPAREN",   r"\)"),
    ("LBRACKET", r"\["),
    ("RBRACKET", r"\]"),
    ("COMMA",    r","),
    ("COLON",    r":"),
    ("DOT",      r"\."),
    ("QUESTION", r"\?"),
    ("EQ",       r"="),
    ("LT",       r"<"),
    ("GT",       r">"),
    ("PLUS",     r"\+"),
    ("MINUS",    r"-"),
    ("STAR",     r"\*"),
    ("SLASH",    r"/"),
    ("PERCENT",  r"%"),
    ("BANG",     r"!"),
]

_MASTER_RE = re.compile("|".join(f"(?P<{name}>{pat})" for name, pat in _TOKEN_SPEC))
_UNESCAPE_MAP = {'"': '"', "\\": "\\", "n": "\n", "t": "\t", "r": "\r"}
_UNESCAPE_RE = re.compile(r'\\(["\\ntr])')

_PRIM_TYPES = frozenset({"u", "i", "f", "b", "s"})
_KEYWORDS = frozenset({
    "fn", "ret", "if", "else", "while", "for", "in",
    "break", "continue", "match", "true", "false",
    "ok", "err", "some", "none",
})


def lex_v3(source: str) -> list[Token]:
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
            raise V3ParseError(f"Unerwartetes Zeichen bei '{snippet}'", Span(line, col))

        kind = match.lastgroup
        assert kind is not None
        value = match.group()
        col = pos - line_start + 1
        span = Span(line, col)

        if kind in ("WS", "COMMENT"):
            pass
        elif kind == "NEWLINE":
            tokens.append(Token("NEWLINE", "\n", span))
            line += 1
            line_start = match.end()
        elif kind == "STR":
            unescaped = _UNESCAPE_RE.sub(lambda m: _UNESCAPE_MAP[m.group(1)], value[1:-1])
            tokens.append(Token("STR", unescaped, span))
        else:
            tokens.append(Token(kind, value, span))

        pos = match.end()

    tokens.append(Token("EOF", "", Span(line, pos - line_start + 1)))
    return tokens


# =============================================================================
# 3. Recursive-Descent-Parser
# =============================================================================

class V3Parser:
    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.pos = 0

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
            raise V3ParseError(f"Erwartet {expected}, gefunden {tok.kind}('{tok.value}')", tok.span)
        return self.advance()

    def expect_name(self) -> Token:
        tok = self.expect("IDENT")
        if tok.value in _KEYWORDS or tok.value == "_":
            raise V3ParseError(f"Schlüsselwort '{tok.value}' ist hier nicht als Bezeichner erlaubt", tok.span)
        return tok

    def skip_newlines(self) -> None:
        while self.check("NEWLINE"):
            self.advance()

    def expect_stmt_end(self) -> None:
        if self.check("NEWLINE"):
            self.advance()
        elif not self.check("RBRACE") and not self.check("EOF"):
            tok = self.peek()
            raise V3ParseError(f"Erwartet Zeilenumbruch oder '}}', gefunden {tok.kind}('{tok.value}')", tok.span)

    # --- Top-Level ---
    def parse_program(self) -> V3Program:
        decls: list[V3DeclNode] = []
        funcs: list[V3FuncDef] = []

        self.skip_newlines()
        while self.check("IDENT", "T") or self.check("IDENT", "E"):
            if self.check("IDENT", "T"):
                decls.append(self.parse_struct_def())
            else:
                decls.append(self.parse_sum_def())
            self.expect_stmt_end()
            self.skip_newlines()

        while self.check("IDENT", "fn"):
            funcs.append(self.parse_func_def())
            self.expect_stmt_end()
            self.skip_newlines()

        if not self.check("EOF"):
            tok = self.peek()
            raise V3ParseError(f"Unerwartetes Token auf Top-Level: {tok.kind}('{tok.value}')", tok.span)
        if not funcs:
            raise V3ParseError("Programm muss mindestens eine Funktion (fn) enthalten", self.peek().span)

        return V3Program(tuple(decls), tuple(funcs))

    def parse_struct_def(self) -> V3StructDef:
        start = self.expect("IDENT", "T").span
        name = self.expect_name().value
        self.expect("LBRACE")
        fields: list[TypeNode] = []
        while not self.check("RBRACE"):
            fields.append(self.parse_type())
            if self.check("COMMA"):
                self.advance()
        self.expect("RBRACE")
        return V3StructDef(name, tuple(fields), start)

    def parse_sum_def(self) -> V3SumDef:
        start = self.expect("IDENT", "E").span
        name = self.expect_name().value
        self.expect("LBRACE")
        variants: list[V3VariantDef] = []
        while not self.check("RBRACE"):
            v_span = self.peek().span
            tag = int(self.expect("INT").value)
            self.expect("COLON")
            self.expect("LPAREN")
            v_fields: list[TypeNode] = []
            while not self.check("RPAREN"):
                v_fields.append(self.parse_type())
                if self.check("COMMA"):
                    self.advance()
            self.expect("RPAREN")
            variants.append(V3VariantDef(tag, tuple(v_fields), v_span))
            if self.check("COMMA"):
                self.advance()
        if not variants:
            raise V3ParseError("Summen-Typ (E) muss mindestens eine Variante enthalten", start)
        self.expect("RBRACE")
        return V3SumDef(name, tuple(variants), start)

    # --- Typen ---
    def parse_type(self) -> TypeNode:
        tok = self.peek()
        if tok.kind == "IDENT":
            if tok.value in _PRIM_TYPES:
                self.advance()
                return PrimType(tok.value)
            if tok.value == "opt" and self.peek(1).kind == "LT":
                self.advance()
                self.advance()
                inner = self.parse_type()
                self.expect("GT")
                return OptType(inner)
            if tok.value == "res" and self.peek(1).kind == "LT":
                self.advance()
                self.advance()
                ok_t = self.parse_type()
                if self.check("COMMA"):
                    self.advance()
                err_t = self.parse_type()
                self.expect("GT")
                return ResType(ok_t, err_t)
            if tok.value == "fn" and self.peek(1).kind == "LPAREN":
                self.advance()
                self.advance()
                params: list[TypeNode] = []
                while not self.check("ARROW"):
                    params.append(self.parse_type())
                    if self.check("COMMA"):
                        self.advance()
                self.expect("ARROW")
                ret = self.parse_type()
                self.expect("RPAREN")
                return FnType(tuple(params), ret)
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
        raise V3ParseError(f"Ungültiger Typ bei {tok.kind}('{tok.value}')", tok.span)

    # --- Funktionen & Blöcke ---
    def parse_func_def(self) -> V3FuncDef:
        start = self.expect("IDENT", "fn").span
        name = self.expect_name().value
        self.expect("LPAREN")
        params: list[V3Param] = []
        while not self.check("RPAREN"):
            p_tok = self.expect_name()
            self.expect("COLON")
            p_type = self.parse_type()
            params.append(V3Param(p_tok.value, p_type, p_tok.span))
            if self.check("COMMA"):
                self.advance()
        self.expect("RPAREN")
        self.expect("ARROW")
        ret_type = self.parse_type()
        body = self.parse_block()
        return V3FuncDef(name, tuple(params), ret_type, body, start)

    def parse_block(self) -> tuple[V3Stmt, ...]:
        self.expect("LBRACE")
        self.skip_newlines()
        stmts: list[V3Stmt] = []
        while not self.check("RBRACE"):
            stmts.append(self.parse_stmt())
            self.skip_newlines()
        self.expect("RBRACE")
        return tuple(stmts)

    # --- Statements ---
    def parse_stmt(self) -> V3Stmt:
        tok = self.peek()
        if tok.kind == "IDENT":
            if tok.value == "if":
                return self.parse_if_stmt()
            if tok.value == "while":
                return self.parse_while_stmt()
            if tok.value == "for":
                return self.parse_for_stmt()
            if tok.value == "match":
                return self.parse_match_stmt()
        stmt = self.parse_simple_stmt()
        self.expect_stmt_end()
        return stmt

    def parse_simple_stmt(self) -> V3Stmt:
        tok = self.peek()
        if tok.kind == "IDENT":
            if tok.value == "ret":
                self.advance()
                return V3RetStmt(self.parse_expr(), tok.span)
            if tok.value == "break":
                self.advance()
                return V3BreakStmt(tok.span)
            if tok.value == "continue":
                self.advance()
                return V3ContinueStmt(tok.span)
            if self.peek(1).kind == "EQ":
                name_tok = self.expect_name()
                self.advance()
                return V3AssignStmt(name_tok.value, None, self.parse_expr(), name_tok.span)
            if self.peek(1).kind == "COLON":
                name_tok = self.expect_name()
                self.advance()
                typ = self.parse_type()
                self.expect("EQ")
                return V3AssignStmt(name_tok.value, typ, self.parse_expr(), name_tok.span)
        expr = self.parse_expr()
        return V3ExprStmt(expr, expr.span)

    def parse_if_stmt(self) -> V3IfStmt:
        start = self.expect("IDENT", "if").span
        cond = self.parse_expr()
        then_body = self.parse_block()
        else_body: tuple[V3Stmt, ...] = ()
        if self.check("IDENT", "else"):
            self.advance()
            if self.check("IDENT", "if"):
                else_body = (self.parse_if_stmt(),)
            else:
                else_body = self.parse_block()
        return V3IfStmt(cond, then_body, else_body, start)

    def parse_while_stmt(self) -> V3WhileStmt:
        start = self.expect("IDENT", "while").span
        cond = self.parse_expr()
        body = self.parse_block()
        return V3WhileStmt(cond, body, start)

    def parse_for_stmt(self) -> V3Stmt:
        start = self.expect("IDENT", "for").span
        var = self.expect_name().value
        self.expect("IDENT", "in")
        first = self.parse_expr()
        if self.check("DOTDOT"):
            self.advance()
            end = self.parse_expr()
            body = self.parse_block()
            return V3ForRangeStmt(var, first, end, body, start)
        body = self.parse_block()
        return V3ForIterStmt(var, first, body, start)

    def parse_match_stmt(self) -> V3MatchStmt:
        start = self.expect("IDENT", "match").span
        scrutinee = self.parse_expr()
        self.expect("LBRACE")
        self.skip_newlines()
        arms: list[V3MatchArm] = []
        while not self.check("RBRACE"):
            arm_span = self.peek().span
            pat = self.parse_pattern()
            self.expect("FATARROW")
            if self.check("LBRACE"):
                body = self.parse_block()
            else:
                body = (self.parse_simple_stmt(),)
            self.expect_stmt_end()
            self.skip_newlines()
            arms.append(V3MatchArm(pat, body, arm_span))
        if not arms:
            raise V3ParseError("match benötigt mindestens einen Arm", start)
        self.expect("RBRACE")
        return V3MatchStmt(scrutinee, tuple(arms), start)

    def parse_pattern(self) -> V3Pattern:
        tok = self.peek()
        if tok.kind == "IDENT":
            if tok.value == "_":
                self.advance()
                return V3Pattern("wild", None, (), False, tok.span)
            if tok.value == "none":
                self.advance()
                return V3Pattern("none", 0, (), False, tok.span)
            if tok.value in ("ok", "err", "some"):
                kind = tok.value
                tag = 0 if kind == "ok" else 1
                self.advance()
                self.expect("LPAREN")
                b = self._parse_binding_name()
                self.expect("RPAREN")
                return V3Pattern(kind, tag, (b,), True, tok.span)
        if tok.kind == "INT":
            tag = int(self.advance().value)
            bindings: list[str] = []
            has_parens = False
            if self.check("LPAREN"):
                has_parens = True
                self.advance()
                while not self.check("RPAREN"):
                    bindings.append(self._parse_binding_name())
                    if self.check("COMMA"):
                        self.advance()
                self.expect("RPAREN")
            return V3Pattern("tag", tag, tuple(bindings), has_parens, tok.span)
        raise V3ParseError(f"Ungültiges match-Pattern bei {tok.kind}('{tok.value}')", tok.span)

    def _parse_binding_name(self) -> str:
        tok = self.expect("IDENT")
        if tok.value in _KEYWORDS:
            raise V3ParseError(f"Schlüsselwort '{tok.value}' nicht als Pattern-Binding erlaubt", tok.span)
        return tok.value

    # --- Ausdrücke (geschichtet nach Präzedenz) ---
    def parse_expr(self) -> V3Expr:
        return self.parse_coalesce()

    def parse_coalesce(self) -> V3Expr:
        left = self.parse_or()
        while self.check("QQ"):
            op_tok = self.advance()
            right = self.parse_or()
            left = V3BinaryExpr("??", left, right, op_tok.span)
        return left

    def parse_or(self) -> V3Expr:
        left = self.parse_and()
        while self.check("OR"):
            op_tok = self.advance()
            right = self.parse_and()
            left = V3BinaryExpr("||", left, right, op_tok.span)
        return left

    def parse_and(self) -> V3Expr:
        left = self.parse_cmp()
        while self.check("AND"):
            op_tok = self.advance()
            right = self.parse_cmp()
            left = V3BinaryExpr("&&", left, right, op_tok.span)
        return left

    def parse_cmp(self) -> V3Expr:
        left = self.parse_add()
        if self.peek().kind in ("EQEQ", "NEQ", "LT", "LE", "GT", "GE"):
            op_tok = self.advance()
            right = self.parse_add()
            return V3BinaryExpr(op_tok.value, left, right, op_tok.span)
        return left

    def parse_add(self) -> V3Expr:
        left = self.parse_mul()
        while self.peek().kind in ("PLUS", "MINUS"):
            op_tok = self.advance()
            right = self.parse_mul()
            left = V3BinaryExpr(op_tok.value, left, right, op_tok.span)
        return left

    def parse_mul(self) -> V3Expr:
        left = self.parse_unary()
        while self.peek().kind in ("STAR", "SLASH", "PERCENT"):
            op_tok = self.advance()
            right = self.parse_unary()
            left = V3BinaryExpr(op_tok.value, left, right, op_tok.span)
        return left

    def parse_unary(self) -> V3Expr:
        if self.peek().kind in ("MINUS", "BANG"):
            op_tok = self.advance()
            return V3UnaryExpr(op_tok.value, self.parse_unary(), op_tok.span)
        return self.parse_postfix()

    def parse_postfix(self) -> V3Expr:
        expr = self.parse_primary()
        while True:
            tok = self.peek()
            if tok.kind == "LPAREN":
                self.advance()
                args: list[V3Expr] = []
                while not self.check("RPAREN"):
                    args.append(self.parse_expr())
                    if self.check("COMMA"):
                        self.advance()
                self.expect("RPAREN")
                expr = V3CallExpr(expr, tuple(args), tok.span)
            elif tok.kind == "LBRACKET":
                self.advance()
                first = self.parse_expr()
                if self.check("DOTDOT"):
                    self.advance()
                    end = self.parse_expr()
                    self.expect("RBRACKET")
                    expr = V3SliceExpr(expr, first, end, tok.span)
                else:
                    self.expect("RBRACKET")
                    expr = V3IndexExpr(expr, first, tok.span)
            elif tok.kind == "DOT":
                self.advance()
                nxt = self.peek()
                if nxt.kind == "INT":
                    self.advance()
                    expr = V3FieldExpr(expr, int(nxt.value), tok.span)
                elif nxt.kind == "IDENT":
                    self.advance()
                    expr = V3AttrExpr(expr, nxt.value, tok.span)
                else:
                    raise V3ParseError(f"Erwartet Feldindex oder Attribut nach '.', gefunden {nxt.kind}", nxt.span)
            elif tok.kind == "QUESTION":
                self.advance()
                expr = V3TryExpr(expr, tok.span)
            else:
                break
        return expr

    def parse_primary(self) -> V3Expr:
        tok = self.peek()
        if tok.kind == "INT":
            self.advance()
            return V3IntLit(int(tok.value), tok.span)
        if tok.kind == "FLOAT":
            self.advance()
            return V3FloatLit(float(tok.value), tok.span)
        if tok.kind == "STR":
            self.advance()
            return V3StrLit(tok.value, tok.span)
        if tok.kind == "IDENT":
            if tok.value == "true":
                self.advance()
                return V3BoolLit(True, tok.span)
            if tok.value == "false":
                self.advance()
                return V3BoolLit(False, tok.span)
            if tok.value == "none":
                self.advance()
                return V3NoneLit(tok.span)
            if tok.value == "ok" and self.peek(1).kind == "LPAREN":
                self.advance()
                self.advance()
                inner = self.parse_expr()
                self.expect("RPAREN")
                return V3OkExpr(inner, tok.span)
            if tok.value == "err" and self.peek(1).kind == "LPAREN":
                self.advance()
                self.advance()
                inner = self.parse_expr()
                self.expect("RPAREN")
                return V3ErrExpr(inner, tok.span)
            if tok.value == "some" and self.peek(1).kind == "LPAREN":
                self.advance()
                self.advance()
                inner = self.parse_expr()
                self.expect("RPAREN")
                return V3SomeExpr(inner, tok.span)
            if tok.value in _KEYWORDS or tok.value == "_":
                raise V3ParseError(f"Unerwartetes Schlüsselwort '{tok.value}' im Ausdruck", tok.span)
            self.advance()
            return V3VarExpr(tok.value, tok.span)
        if tok.kind == "LPAREN":
            self.advance()
            if self.check("RPAREN"):
                self.advance()
                return V3UnitLit(tok.span)
            inner = self.parse_expr()
            self.expect("RPAREN")
            return inner
        if tok.kind == "LBRACKET":
            self.advance()
            items: list[V3Expr] = []
            while not self.check("RBRACKET"):
                items.append(self.parse_expr())
                if self.check("COMMA"):
                    self.advance()
            self.expect("RBRACKET")
            return V3ListLit(tuple(items), tok.span)
        if tok.kind == "LBRACE":
            self.advance()
            entries: list[tuple[V3Expr, V3Expr]] = []
            while not self.check("RBRACE"):
                k = self.parse_expr()
                self.expect("COLON")
                v = self.parse_expr()
                entries.append((k, v))
                if self.check("COMMA"):
                    self.advance()
            self.expect("RBRACE")
            return V3MapLit(tuple(entries), tok.span)
        raise V3ParseError(f"Ungültiger Ausdruck bei {tok.kind}('{tok.value}')", tok.span)


def parse_v3(source: str) -> V3Program:
    return V3Parser(lex_v3(source)).parse_program()