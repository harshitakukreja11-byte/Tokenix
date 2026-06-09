"""Recursive descent parser for the Tokenix teaching tool.

The parser consumes lexer output and builds a nested parse tree with the shape:
{"name": str, "children": [ ... ]}
"""

from __future__ import annotations

from typing import Dict, List, Optional

Token = Dict[str, object]
Node = Dict[str, object]

TYPE_KEYWORDS = {"int", "float"}
RELATIONAL_OPERATORS = {"==", "!=", "<", ">", "<=", ">="}


def _node(name: str, children: Optional[List[Node]] = None, line: Optional[int] = None) -> Node:
    """Build a parse tree node; line is optional metadata for semantic analysis."""
    result: Node = {"name": name, "children": children or []}
    if line is not None:
        result["line"] = line
    return result


class Parser:
    """Stateful parser that walks through token lists."""

    def __init__(self, tokens: List[Token]):
        self.tokens = tokens
        self.position = 0

    def current(self) -> Optional[Token]:
        """Return the current token or None at end-of-stream."""
        if self.position >= len(self.tokens):
            return None
        return self.tokens[self.position]

    def advance(self) -> Token:
        """Consume and return the current token, raising on unexpected EOF."""
        token = self.current()
        if token is None:
            raise SyntaxError("Unexpected end of input.")
        self.position += 1
        return token

    def expect_value(self, expected_value: str) -> Token:
        """Consume a token with an exact literal value."""
        token = self.current()
        if token is None:
            raise SyntaxError(f"Expected '{expected_value}' but found end of input.")
        if token["token"] != expected_value:
            raise SyntaxError(
                f"Expected '{expected_value}' at line {token['line']}, "
                f"found '{token['token']}'."
            )
        return self.advance()

    def expect_type(self, expected_type: str) -> Token:
        """Consume a token with an exact token classification."""
        token = self.current()
        if token is None:
            raise SyntaxError(f"Expected {expected_type} but found end of input.")
        if token["type"] != expected_type:
            raise SyntaxError(
                f"Expected {expected_type} at line {token['line']}, "
                f"found '{token['token']}' ({token['type']})."
            )
        return self.advance()

    def parse_program(self) -> Node:
        """program -> statement*"""
        statements: List[Node] = []
        while self.current() is not None:
            statements.append(self.parse_statement())
        return _node("Program", statements)

    def parse_statement(self) -> Node:
        """statement -> declaration | assignment | if_statement"""
        token = self.current()
        if token is None:
            raise SyntaxError("Unexpected end of input while parsing a statement.")

        token_value = token["token"]
        token_type = token["type"]

        if token_type == "KEYWORD" and token_value in TYPE_KEYWORDS:
            return self.parse_declaration()
        if token_type == "IDENTIFIER":
            return self.parse_assignment()
        if token_type == "KEYWORD" and token_value == "if":
            return self.parse_if_statement()

        raise SyntaxError(
            f"Unexpected token '{token_value}' at line {token['line']} while parsing statement."
        )

    def parse_declaration(self) -> Node:
        """declaration -> type IDENTIFIER ;"""
        type_token = self.expect_type("KEYWORD")
        if type_token["token"] not in TYPE_KEYWORDS:
            raise SyntaxError(
                f"Expected type keyword at line {type_token['line']}, "
                f"found '{type_token['token']}'."
            )

        identifier_token = self.expect_type("IDENTIFIER")
        self.expect_value(";")

        return _node(
            "Declaration",
            [
                _node(f"Type:{type_token['token']}", line=type_token["line"]),
                _node(f"Identifier:{identifier_token['token']}", line=identifier_token["line"]),
            ],
            line=type_token["line"],
        )

    def parse_assignment(self) -> Node:
        """assignment -> IDENTIFIER = expression ;"""
        identifier_token = self.expect_type("IDENTIFIER")
        self.expect_value("=")
        expression_node = self.parse_expression()
        self.expect_value(";")

        return _node(
            "Assignment",
            [
                _node(f"Identifier:{identifier_token['token']}", line=identifier_token["line"]),
                expression_node,
            ],
            line=identifier_token["line"],
        )

    def parse_if_statement(self) -> Node:
        """if_statement -> if ( condition ) { statement* } ( else { statement* } )?"""
        if_token = self.expect_value("if")
        self.expect_value("(")
        condition_node = self.parse_condition()
        self.expect_value(")")
        then_block = self.parse_block("ThenBlock")

        children = [condition_node, then_block]

        token = self.current()
        if token is not None and token["token"] == "else":
            self.advance()
            else_block = self.parse_block("ElseBlock")
            children.append(else_block)

        return _node("IfStatement", children, line=if_token["line"])

    def parse_block(self, block_name: str) -> Node:
        """Parse a brace-delimited sequence of statements."""
        opening = self.expect_value("{")
        statements: List[Node] = []

        while True:
            token = self.current()
            if token is None:
                raise SyntaxError(
                    f"Unclosed block starting at line {opening['line']} (missing '}}')."
                )
            if token["token"] == "}":
                break
            statements.append(self.parse_statement())

        self.expect_value("}")
        return _node(block_name, statements, line=opening["line"])

    def parse_condition(self) -> Node:
        """condition -> expression RELOP expression"""
        left = self.parse_expression()

        relop_token = self.expect_type("OPERATOR")
        if relop_token["token"] not in RELATIONAL_OPERATORS:
            raise SyntaxError(
                f"Expected relational operator at line {relop_token['line']}, "
                f"found '{relop_token['token']}'."
            )

        right = self.parse_expression()
        return _node(
            "Condition",
            [
                left,
                _node(f"RelOp:{relop_token['token']}", line=relop_token["line"]),
                right,
            ],
            line=relop_token["line"],
        )

    def parse_expression(self) -> Node:
        """expression -> term ( (+|-) term )*"""
        left = self.parse_term()
        while True:
            token = self.current()
            if token is None or token["token"] not in {"+", "-"}:
                break

            operator_token = self.advance()
            right = self.parse_term()
            left = _node(
                "BinaryExpression",
                [
                    left,
                    _node(f"Operator:{operator_token['token']}", line=operator_token["line"]),
                    right,
                ],
                line=operator_token["line"],
            )

        return left

    def parse_term(self) -> Node:
        """term -> factor ( (*|/) factor )*"""
        left = self.parse_factor()
        while True:
            token = self.current()
            if token is None or token["token"] not in {"*", "/"}:
                break

            operator_token = self.advance()
            right = self.parse_factor()
            left = _node(
                "BinaryExpression",
                [
                    left,
                    _node(f"Operator:{operator_token['token']}", line=operator_token["line"]),
                    right,
                ],
                line=operator_token["line"],
            )

        return left

    def parse_factor(self) -> Node:
        """factor -> NUMBER | IDENTIFIER | ( expression )"""
        token = self.current()
        if token is None:
            raise SyntaxError("Unexpected end of input while parsing factor.")

        if token["type"] == "NUMBER":
            number_token = self.advance()
            return _node(f"Number:{number_token['token']}", line=number_token["line"])

        if token["type"] == "IDENTIFIER":
            identifier_token = self.advance()
            return _node(f"Identifier:{identifier_token['token']}", line=identifier_token["line"])

        if token["token"] == "(":
            opening_token = self.advance()
            expression_node = self.parse_expression()
            self.expect_value(")")
            return _node("ParenthesizedExpression", [expression_node], line=opening_token["line"])

        raise SyntaxError(
            f"Unexpected token '{token['token']}' at line {token['line']} while parsing factor."
        )


def parse_tokens(tokens: List[Token]) -> Node:
    """Public parser entry point used by the Flask API."""
    parser = Parser(tokens)
    tree = parser.parse_program()
    return tree
