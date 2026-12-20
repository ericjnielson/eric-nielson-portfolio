"""Export a single HTML page for static hosting. Live inference still needs a network."""

import argparse
import base64
import json
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined


ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "static"
PORTFOLIO = "https://eniel-portfolio-1048043412760.us-central1.run.app"


def data_url(filename, media_type):
    encoded = base64.b64encode((STATIC / filename).read_bytes()).decode("ascii")
    return f"data:{media_type};base64,{encoded}"


def url_for(endpoint, *, filename=None, _anchor=None, v=None):
    # The portfolio navigation still points home when this file lives on another host.
    if endpoint == "static":
        if filename == "portfolio-assets/headshot.webp":
            return data_url(filename, "image/webp")
        return f"{PORTFOLIO}/static/{filename}"
    path = {"index": "/", "work": "/work", "leadership": "/leadership"}[endpoint]
    return PORTFOLIO + path + (f"#{_anchor}" if _anchor else "")


def replace_once(source, original, replacement):
    if source.count(original) != 1:
        raise ValueError(f"Expected exactly one occurrence of {original!r} in the lab")
    return source.replace(original, replacement)


def inline_module():
    # Data URLs keep each dependency in its own module scope even on file://.
    worker = (STATIC / "diffusion-worker.mjs").read_text(encoding="utf-8")
    worker = replace_once(worker, "./diffusion-core.mjs", data_url("diffusion-core.mjs", "text/javascript"))
    main = (STATIC / "diffusion-lab.mjs").read_text(encoding="utf-8")
    main = replace_once(main, "./diffusion-example.mjs", data_url("diffusion-example.mjs", "text/javascript"))
    main = replace_once(main, "new URL('./diffusion-worker.mjs', import.meta.url)", "diffusionWorkerUrl")
    script = (
        f"const diffusionWorkerUrl = URL.createObjectURL(new Blob([{json.dumps(worker)}], "
        "{ type: 'text/javascript' }));\n" + main
    )
    return script.replace("</", r"<\/")


def build():
    env = Environment(
        loader=FileSystemLoader(ROOT / "templates"), autoescape=True, undefined=StrictUndefined
    )
    page = env.get_template("diffusion_lab.html").render(
        url_for=url_for, request={"endpoint": "diffusion_lab"}
    )
    for name in ("portfolio-detail.css", "diffusion-lab.css"):
        css = (STATIC / name).read_text(encoding="utf-8")
        if name == "portfolio-detail.css":
            for font in ("Inter", "SpaceGrotesk"):
                path = f"portfolio-assets/{font}.woff2"
                css = replace_once(css, path, data_url(path, "font/woff2"))
                license_text = (STATIC / f"portfolio-assets/{font}-OFL.txt").read_text(encoding="utf-8")
                css += f"\n/* {license_text} */\n"
        tag = f'<link rel="stylesheet" href="{url_for("static", filename=name)}">'
        page = replace_once(page, tag, f"<style>\n{css}\n</style>")
    src = url_for("static", filename="diffusion-lab.mjs")
    tag = f'<script type="module" src="{src}"></script>'
    return replace_once(page, tag, f'<script type="module">\n{inline_module()}\n</script>\n')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Output HTML path, e.g. dist/index.html")
    destination = parser.parse_args().output
    html = build()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(html, encoding="utf-8")
