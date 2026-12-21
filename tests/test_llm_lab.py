"""Smoke-test the browser lab without loading the portfolio's model servers."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

from flask import Flask, render_template


ROOT = Path(__file__).resolve().parents[1]


def page_app(entry):
    """Register the two entry points' page functions in isolation."""
    app = Flask(__name__, root_path=str(ROOT))
    app.testing = True
    tree = ast.parse((ROOT / entry).read_text(encoding="utf-8"))
    # app.py nests its routes in PortfolioApp.register_routes. main.py
    # declares them directly. Skip the startup code that loads other models.
    pages = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and any(
            isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute)
            and d.func.attr == "route" and not d.keywords
            for d in node.decorator_list
        )
    ]
    portfolio = SimpleNamespace(app=app, index=lambda: render_template("index.html"))
    scope = {"app": app, "self": portfolio, "render_template": render_template}
    exec(compile(ast.Module(body=pages, type_ignores=[]), entry, "exec"), scope)
    app.add_url_rule("/feedback-to-roadmap", endpoint="feedback_roadmap", build_only=True)
    return app


class LanguageModelLabTest(unittest.TestCase):
    def test_project_opens_lab_in_both_entry_points(self):
        for entry in ("app.py", "main.py"):
            with self.subTest(entry=entry):
                client = page_app(entry).test_client()
                homepage = client.get("/").get_data(as_text=True)
                projects = homepage.split('id="projects"', 1)[1].split("</section>", 1)[0]
                self.assertIn('href="/llm-lab"', projects)
                page = client.get("/llm-lab")
                self.assertEqual(page.status_code, 200)
                html = page.get_data(as_text=True)
                self.assertIn('data-noun="team"', html)
                self.assertIn('data-noun="fans"', html)
                for asset in ("transformer-lab.css", "transformer-lab.mjs"):
                    url = f"/static/{asset}"
                    self.assertIn(url, html)
                    with client.get(url) as response:
                        self.assertEqual(response.status_code, 200)


if __name__ == "__main__":
    unittest.main()
