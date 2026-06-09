"""Semantic analyzer for the Tokenix teaching tool.

This module walks the parse tree and reports semantic findings for:
- undeclared variable usage
- redeclaration in the same scope
- int variable assigned a float expression
- literal division by zero
"""

from __future__ import annotations

from typing import Dict, List, Optional

Token = Dict[str, object]
Node = Dict[str, object]
CheckResult = Dict[str, str]
SymbolRow = Dict[str, object]


def _extract_payload(node_name: str, prefix: str) -> Optional[str]:
    """Extract the data section from names like 'Identifier:x'."""
    if node_name.startswith(prefix):
        return node_name[len(prefix) :]
    return None


def _lookup_variable_type(name: str, scopes: List[Dict[str, str]]) -> Optional[str]:
    """Resolve a variable type from inner to outer scopes."""
    for scope in reversed(scopes):
        if name in scope:
            return scope[name]
    return None


def _is_zero_number_node(node: Node) -> bool:
    """Return True if a node is a numeric literal representing zero."""
    node_name = str(node.get("name", ""))
    number_value = _extract_payload(node_name, "Number:")
    if number_value is None:
        return False
    try:
        return float(number_value) == 0.0
    except ValueError:
        return False


def analyze_semantics(tokens: List[Token], parse_tree: Node) -> List[CheckResult]:
    """Run semantic checks and return user-facing check result objects."""
    _ = tokens  # Tokens are accepted for API completeness and future extensions.

    undeclared_errors: List[str] = []
    redeclaration_errors: List[str] = []
    type_mismatch_warnings: List[str] = []
    division_warnings: List[str] = []

    scopes: List[Dict[str, str]] = [{}]

    def line_of(node: Node) -> int:
        """Safely read line metadata attached by the parser."""
        value = node.get("line", -1)
        return int(value) if isinstance(value, int) else -1

    def report_undeclared(name: str, line: int) -> None:
        undeclared_errors.append(f"Variable '{name}' used before declaration on line {line}")

    def declare_variable(name: str, var_type: str, line: int) -> None:
        """Declare a variable in the innermost scope and detect same-scope duplicates."""
        current_scope = scopes[-1]
        if name in current_scope:
            redeclaration_errors.append(f"Variable '{name}' already declared")
            return
        current_scope[name] = var_type

    def resolve_identifier_type(name: str, line: int) -> str:
        """Resolve identifier type; report undeclared usage when missing."""
        resolved_type = _lookup_variable_type(name, scopes)
        if resolved_type is None:
            report_undeclared(name, line)
            return "unknown"
        return resolved_type

    def evaluate_expression(node: Node) -> str:
        """Infer expression type and emit side-effect checks during traversal."""
        node_name = str(node.get("name", ""))
        children: List[Node] = node.get("children", [])  # type: ignore[assignment]

        identifier_name = _extract_payload(node_name, "Identifier:")
        if identifier_name is not None:
            return resolve_identifier_type(identifier_name, line_of(node))

        number_value = _extract_payload(node_name, "Number:")
        if number_value is not None:
            return "float" if "." in number_value else "int"

        if node_name == "ParenthesizedExpression" and children:
            return evaluate_expression(children[0])

        if node_name == "BinaryExpression" and len(children) == 3:
            left_node, operator_node, right_node = children
            left_type = evaluate_expression(left_node)
            right_type = evaluate_expression(right_node)

            operator_name = str(operator_node.get("name", ""))
            operator = _extract_payload(operator_name, "Operator:")

            if operator == "/" and _is_zero_number_node(right_node):
                division_warnings.append("Potential division by zero")

            if left_type == "float" or right_type == "float":
                return "float"
            if left_type == "int" and right_type == "int":
                return "int"
            return "unknown"

        # Unknown expression forms are treated conservatively.
        return "unknown"

    def process_condition(node: Node) -> None:
        """Evaluate both sides of a condition expression."""
        children: List[Node] = node.get("children", [])  # type: ignore[assignment]
        if len(children) != 3:
            return
        evaluate_expression(children[0])
        evaluate_expression(children[2])

    def process_statement(node: Node) -> None:
        """Walk statement nodes and trigger semantic checks."""
        node_name = str(node.get("name", ""))
        children: List[Node] = node.get("children", [])  # type: ignore[assignment]

        if node_name == "Declaration" and len(children) >= 2:
            var_type_node = children[0]
            identifier_node = children[1]

            var_type = _extract_payload(str(var_type_node.get("name", "")), "Type:")
            identifier = _extract_payload(str(identifier_node.get("name", "")), "Identifier:")
            if var_type and identifier:
                declare_variable(identifier, var_type, line_of(identifier_node))
            return

        if node_name == "Assignment" and len(children) >= 2:
            target_node = children[0]
            expression_node = children[1]

            target_name = _extract_payload(str(target_node.get("name", "")), "Identifier:")
            if target_name is None:
                return

            target_type = resolve_identifier_type(target_name, line_of(target_node))
            value_type = evaluate_expression(expression_node)

            if target_type == "int" and value_type == "float":
                type_mismatch_warnings.append(
                    f"Type mismatch: int variable '{target_name}' assigned float value"
                )
            return

        if node_name == "IfStatement":
            if not children:
                return

            condition_node = children[0]
            process_condition(condition_node)

            if len(children) >= 2:
                scopes.append({})
                for statement in children[1].get("children", []):
                    process_statement(statement)
                scopes.pop()

            if len(children) >= 3:
                scopes.append({})
                for statement in children[2].get("children", []):
                    process_statement(statement)
                scopes.pop()
            return

        # Program, block, and any pass-through nodes are traversed generically.
        for child in children:
            if isinstance(child, dict):
                process_statement(child)

    process_statement(parse_tree)

    results: List[CheckResult] = []

    if undeclared_errors:
        for detail in undeclared_errors:
            results.append({"check": "Undeclared Variable", "status": "FAIL", "detail": detail})
    else:
        results.append(
            {
                "check": "Undeclared Variable",
                "status": "PASS",
                "detail": "All identifiers were declared before use.",
            }
        )

    if redeclaration_errors:
        for detail in redeclaration_errors:
            results.append({"check": "Redeclaration", "status": "FAIL", "detail": detail})
    else:
        results.append(
            {
                "check": "Redeclaration",
                "status": "PASS",
                "detail": "No variable was redeclared in the same scope.",
            }
        )

    if type_mismatch_warnings:
        for detail in type_mismatch_warnings:
            results.append({"check": "Type Mismatch", "status": "WARNING", "detail": detail})
    else:
        results.append(
            {
                "check": "Type Mismatch",
                "status": "PASS",
                "detail": "No int-to-float assignment mismatches found.",
            }
        )

    if division_warnings:
        for detail in division_warnings:
            results.append({"check": "Division by Zero", "status": "WARNING", "detail": detail})
    else:
        results.append(
            {
                "check": "Division by Zero",
                "status": "PASS",
                "detail": "No literal zero divisor detected.",
            }
        )

    return results


def build_symbol_table(parse_tree: Node) -> List[SymbolRow]:
    """Build a semantic symbol table from declarations and usages in the parse tree."""
    symbol_rows: List[SymbolRow] = []
    scopes: List[Dict[str, int]] = [{}]
    scope_names: List[str] = ["global"]
    then_count = 0
    else_count = 0

    def line_of(node: Node) -> int:
        value = node.get("line", -1)
        return int(value) if isinstance(value, int) else -1

    def current_scope_name() -> str:
        return scope_names[-1]

    def lookup_symbol_index(identifier: str) -> Optional[int]:
        for scope in reversed(scopes):
            if identifier in scope:
                return scope[identifier]
        return None

    def declare_symbol(identifier: str, var_type: str, line: int) -> None:
        """Register a declaration in the current scope if it is not a duplicate."""
        current_scope = scopes[-1]
        if identifier in current_scope:
            return

        row: SymbolRow = {
            "identifier": identifier,
            "type": var_type,
            "scope": current_scope_name(),
            "declared_line": line,
            "initialized": "No",
            "used_lines": [],
        }
        symbol_rows.append(row)
        current_scope[identifier] = len(symbol_rows) - 1

    def mark_initialized(identifier: str) -> None:
        symbol_index = lookup_symbol_index(identifier)
        if symbol_index is None:
            return
        symbol_rows[symbol_index]["initialized"] = "Yes"

    def mark_used(identifier: str, line: int) -> None:
        symbol_index = lookup_symbol_index(identifier)
        if symbol_index is None:
            return
        used_lines = symbol_rows[symbol_index]["used_lines"]
        if isinstance(used_lines, list) and line not in used_lines:
            used_lines.append(line)

    def evaluate_expression_usage(node: Node) -> None:
        """Record identifier usage found inside expressions."""
        node_name = str(node.get("name", ""))
        children: List[Node] = node.get("children", [])  # type: ignore[assignment]

        identifier = _extract_payload(node_name, "Identifier:")
        if identifier is not None:
            mark_used(identifier, line_of(node))
            return

        if node_name == "ParenthesizedExpression" and children:
            evaluate_expression_usage(children[0])
            return

        if node_name == "BinaryExpression" and len(children) == 3:
            evaluate_expression_usage(children[0])
            evaluate_expression_usage(children[2])
            return

        for child in children:
            if isinstance(child, dict):
                evaluate_expression_usage(child)

    def process_condition(node: Node) -> None:
        children: List[Node] = node.get("children", [])  # type: ignore[assignment]
        if len(children) != 3:
            return
        evaluate_expression_usage(children[0])
        evaluate_expression_usage(children[2])

    def process_statement(node: Node) -> None:
        nonlocal then_count, else_count

        node_name = str(node.get("name", ""))
        children: List[Node] = node.get("children", [])  # type: ignore[assignment]

        if node_name == "Declaration" and len(children) >= 2:
            var_type_node = children[0]
            identifier_node = children[1]

            var_type = _extract_payload(str(var_type_node.get("name", "")), "Type:")
            identifier = _extract_payload(str(identifier_node.get("name", "")), "Identifier:")
            if var_type and identifier:
                declare_symbol(identifier, var_type, line_of(identifier_node))
            return

        if node_name == "Assignment" and len(children) >= 2:
            target_node = children[0]
            expression_node = children[1]

            target_identifier = _extract_payload(str(target_node.get("name", "")), "Identifier:")
            if target_identifier:
                mark_initialized(target_identifier)
            evaluate_expression_usage(expression_node)
            return

        if node_name == "IfStatement":
            if not children:
                return

            process_condition(children[0])

            if len(children) >= 2:
                then_count += 1
                scopes.append({})
                scope_names.append(f"if_then_{then_count}")
                for statement in children[1].get("children", []):
                    process_statement(statement)
                scope_names.pop()
                scopes.pop()

            if len(children) >= 3:
                else_count += 1
                scopes.append({})
                scope_names.append(f"if_else_{else_count}")
                for statement in children[2].get("children", []):
                    process_statement(statement)
                scope_names.pop()
                scopes.pop()
            return

        for child in children:
            if isinstance(child, dict):
                process_statement(child)

    process_statement(parse_tree)

    for row in symbol_rows:
        used_lines = row.get("used_lines", [])
        if isinstance(used_lines, list):
            used_lines.sort()

    return symbol_rows
