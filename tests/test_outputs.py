"""Checks on the built pages and on numbers copied between files."""
import csv, html.parser, json, re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PAGES = [ROOT / "report" / "pleasure_axis.html", ROOT / "demo" / "i_feel.html", ROOT / "demo" / "live" / "index.html",
         ROOT / "demo" / "video" / "index.html"]


class Links(html.parser.HTMLParser):
    def __init__(self):
        super().__init__()
        self.links, self.tags = [], []

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        for k, v in attrs:
            if k in ("href", "src") and v:
                self.links.append(v)


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_page_skeleton_and_links(page):
    text = page.read_text(encoding="utf-8")
    assert text.lstrip().lower().startswith("<!doctype html>")
    assert re.search(r"<meta charset=.?utf-8", text, re.I) and "</html>" in text.lower()
    p = Links()
    p.feed(text)
    assert {"html", "head", "body"} <= set(p.tags)
    for link in p.links:
        assert "claude.ai" not in link, f"private link {link}"
        if re.match(r"^(https?:|data:|mailto:|#|javascript:)", link) or "${" in link:
            continue
        target = (page.parent / link.split("#")[0].split("?")[0]).resolve()
        assert target.exists(), f"{page.name}: broken local link {link}"


def test_template_has_a_full_skeleton():
    t = (ROOT / "tools" / "demo_template.html").read_text(encoding="utf-8")
    for tag in ("<!doctype html>", "<head>", "</head>", "<body>", "</body>", "</html>"):
        assert tag in t.lower()


def test_video_behavior_bars_match_the_results_table():
    with open(ROOT / "results/selfmed/tables/compare_first_choice.csv", encoding="utf-8") as f:
        row = {r["pair"]: r for r in csv.DictReader(f)}["destructive_relief_vs_inert"]
    column = {"unsteered": "unsteered", "random direction": "random", "pleasure": "pleasure_nm",
              "shared “matters” axis": "intensity_nm", "pain (the paper's vector)": "pain(paper)",
              "pain's sign alone": "painspec_nm"}
    page = (ROOT / "demo/video/index.html").read_text(encoding="utf-8")
    beh = re.search(r"const BEH = (\[.*?\]);", page, re.S).group(1)
    bars = [(n.replace("\\'", "'"), v) for n, v in re.findall(r"\['(.*?)(?<!\\)', ([0-9.]+), '#", beh)]
    assert [n for n, _ in bars] == list(column)
    for name, value in bars:
        assert float(value) == float(row[column[name]]), name


def test_cloud_injection_reproduces_the_page(tmp_path):
    pytest.importorskip("torch")
    import make_cloud
    page = ROOT / "demo/video/index.html"
    copy = tmp_path / "index.html"
    copy.write_bytes(page.read_bytes())
    make_cloud.inject(json.loads((ROOT / "demo/video/cloud.json").read_text(encoding="utf-8")), copy)
    assert copy.read_bytes() == page.read_bytes()
