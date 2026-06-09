"""Lexical analyzer for the Tokenix teaching tool.

This module scans a simplified subset of C source code and produces a
structured token stream that later stages can consume.
"""

from __future__ import annotations

from typing import Dict, List

# Reserved words supported by the educational grammar.
KEYWORDS = {"int", "float", "if", "else", "return"}

# Two-character operators must be checked before single-character operators.
MULTI_CHAR_OPERATORS = {"==", "!=", "<=", ">="}
SINGLE_CHAR_OPERATORS = {"+", "-", "*", "/", "=", "<", ">"}
DELIMITERS = {";", ",", "(", ")", "{", "}"}


Token = Dict[str, object]


def _build_token(token_text: str, token_type: str, line_number: int) -> Token:
    """Create a consistent token dictionary used across the pipeline."""
    return {"token": token_text, "type": token_type, "line": line_number}


def tokenize(code: str) -> List[Token]:
    """Convert source code text into a flat list of token dictionaries.

    Raises:
        ValueError: If an unknown character or invalid number literal is found.
    """
    if not isinstance(code, str):
        raise ValueError("Input code must be a string.")

    tokens: List[Token] = []

    for line_number, line in enumerate(code.splitlines(), start=1):
        index = 0
        while index < len(line):
            current = line[index]

            # Ignore whitespace; it has no syntactic meaning in this subset.
            if current.isspace():
                index += 1
                continue

            # Parse identifiers and keywords.
            if current.isalpha() or current == "_":
                start = index
                index += 1
                while index < len(line) and (line[index].isalnum() or line[index] == "_"):
                    index += 1
                lexeme = line[start:index]
                token_type = "KEYWORD" if lexeme in KEYWORDS else "IDENTIFIER"
                tokens.append(_build_token(lexeme, token_type, line_number))
                continue

            # Parse integer and floating-point number literals.
            if current.isdigit():
                start = index
                seen_decimal_point = False
                while index < len(line):
                    char = line[index]
                    if char.isdigit():
                        index += 1
                        continue
                    if char == "." and not seen_decimal_point:
                        seen_decimal_point = True
                        index += 1
                        continue
                    break

                lexeme = line[start:index]
                if lexeme.endswith("."):
                    raise ValueError(
                        f"Invalid number literal '{lexeme}' at line {line_number}."
                    )
                tokens.append(_build_token(lexeme, "NUMBER", line_number))
                continue

            # Parse operators with precedence for two-character forms.
            two_char_candidate = line[index : index + 2]
            if two_char_candidate in MULTI_CHAR_OPERATORS:
                tokens.append(_build_token(two_char_candidate, "OPERATOR", line_number))
                index += 2
                continue

            if current in SINGLE_CHAR_OPERATORS:
                tokens.append(_build_token(current, "OPERATOR", line_number))
                index += 1
                continue

            # Parse punctuation delimiters used by the grammar.
            if current in DELIMITERS:
                tokens.append(_build_token(current, "DELIMITER", line_number))
                index += 1
                continue

            # Anything else is explicitly rejected to keep feedback educational.
            raise ValueError(
                f"Unrecognized token '{current}' at line {line_number}, column {index + 1}."
            )

    return tokens
