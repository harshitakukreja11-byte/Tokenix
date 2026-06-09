from flask import Flask, jsonify, render_template, request
from flask_cors import CORS

from lexer import tokenize
from parser import parse_tokens
from semantic import analyze_semantics, build_symbol_table

app = Flask(__name__)
CORS(app)


@app.get("/")
def index():    
    """Serve the single-page frontend."""
    return render_template("index.html")


@app.post("/analyze")
def analyze():
    """Run lexical, syntax, and semantic stages in sequence and return one payload."""
    payload = request.get_json(silent=True) or {}
    code = payload.get("code", "")

    if not isinstance(code, str):
        return (
            jsonify(
                {
                    "lexical": [],
                    "syntax": {"tree": None},
                    "semantic": [],
                    "symbol_table": [],
                    "error": "Field 'code' must be a string.",
                }
            ),
            400,
        )

    lexical = []
    syntax_tree = None
    semantic_results = []
    symbol_table = []

    try:
        lexical = tokenize(code)
        syntax_tree = parse_tokens(lexical)
        semantic_results = analyze_semantics(lexical, syntax_tree)
        symbol_table = build_symbol_table(syntax_tree)

        return jsonify(
            {
                "lexical": lexical,
                "syntax": {"tree": syntax_tree},
                "semantic": semantic_results,
                "symbol_table": symbol_table,
                "error": None,
            }
        )
    except (ValueError, SyntaxError) as exc:
        return (
            jsonify(
                {
                    "lexical": lexical,
                    "syntax": {"tree": syntax_tree},
                    "semantic": semantic_results,
                    "symbol_table": symbol_table,
                    "error": str(exc),
                }
            ),
            200,
        )
    except Exception:
        return (
            jsonify(
                {
                    "lexical": lexical,
                    "syntax": {"tree": syntax_tree},
                    "semantic": semantic_results,
                    "symbol_table": symbol_table,
                    "error": "Unexpected server error while analyzing code.",
                }
            ),
            500,
        )


if __name__ == "__main__":
    app.run(debug=True)
