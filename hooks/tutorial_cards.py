"""Build the cards and the roadmap of the tutorial section from front matter.

The tutorial index and each part page show one card per tutorial (hero image,
number, title, summary). Writing these cards by hand means every new tutorial
touches three files, so this hook writes them from the front matter of the
pages in the nav instead. A page asks for them with an HTML comment:

``<!-- tutorial-cards -->``
    On a part page: the cards of the tutorials whose ``part`` is this page's
    ``title``.
``<!-- tutorial-parts -->``
    On the index: one section per part page in the nav (number, title,
    summary and cards), in ``part_no`` order.
``<!-- tutorial-roadmap -->``
    On the index: the parts listed under ``roadmap`` in the page's front
    matter that have no part page in the nav yet. Publishing a part therefore
    moves it from the roadmap to the sections without editing the index.

A tutorial page is a page with ``template: tutorial.html`` under
``tutorials/``; a part page is one with ``part_no``. Only pages in the nav
count, so a page written ahead of its release stays hidden until it is added
to the nav. The build stops when a tutorial names a part that has no part
page, when two tutorials share a number, or when a nav title does not start
with the tutorial number.
"""

from __future__ import annotations

import html
import logging
import re

from mkdocs.exceptions import PluginError
from mkdocs.structure.pages import Page
from mkdocs.utils import get_relative_url
from mkdocs.utils.meta import get_data

log = logging.getLogger("mkdocs.hooks.tutorial_cards")

SECTION = "tutorials/"
_tutorials: list[dict] = []
_parts: list[dict] = []


def _pages(items):
    """Yield every page of a nav subtree."""
    for item in items:
        if isinstance(item, Page):
            yield item
        elif getattr(item, "children", None):
            yield from _pages(item.children)


def on_nav(nav, config, files, **kwargs):
    """Collect the tutorial and part pages of the nav with their front matter.

    Pages are read here, before any page is rendered, because a card for a
    tutorial is needed while the index and the part pages are being built.
    """
    _tutorials.clear()
    _parts.clear()
    for page in _pages(nav.items):
        f = page.file
        if not f.src_uri.startswith(SECTION) or not f.src_uri.endswith(".md"):
            continue
        _, meta = get_data(f.content_string)
        entry = {"meta": meta, "url": f.url, "nav_title": page.title}
        if meta.get("template") == "tutorial.html":
            _tutorials.append(entry)
        elif "part_no" in meta:
            _parts.append(entry)
    _tutorials.sort(key=lambda e: e["meta"].get("tutorial", 0))
    _parts.sort(key=lambda e: e["meta"]["part_no"])

    part_titles = {p["meta"].get("title") for p in _parts}
    seen = {}
    for t in _tutorials:
        m, where = t["meta"], t["url"]
        n = m.get("tutorial")
        if m.get("part") not in part_titles:
            raise PluginError(f"tutorial_cards: {where} has part {m.get('part')!r}, "
                              f"but no part page in the nav has that title")
        if n in seen:
            raise PluginError(f"tutorial_cards: {where} and {seen[n]} are both "
                              f"tutorial {n}")
        seen[n] = where
        if t["nav_title"] and not re.match(rf"{n}\s*·", t["nav_title"]):
            raise PluginError(f"tutorial_cards: the nav title of {where} is "
                              f"{t['nav_title']!r}; it should start with '{n} ·'")
        if not m.get("hero"):
            log.warning("tutorial_cards: %s has no hero, its card has no image", where)
    return nav


def _card(t, page_url):
    """HTML of one tutorial card, with links relative to ``page_url``."""
    m = t["meta"]
    href = get_relative_url(t["url"], page_url)
    img = ""
    if m.get("hero"):
        src = get_relative_url(t["url"] + m["hero"], page_url)
        img = f'\n    <img src="{html.escape(src)}" alt="" loading="lazy">'
    return (f'  <a class="tut-card" href="{html.escape(href)}">{img}\n'
            f'    <span class="tut-card__num">{m.get("tutorial", "")}</span>\n'
            f'    <span class="tut-card__title">{html.escape(m.get("title", ""))}</span>\n'
            f'    <span class="tut-card__text">{html.escape(m.get("summary", ""))}</span>\n'
            f'  </a>')


def _cards(part_title, page_url):
    cards = [_card(t, page_url) for t in _tutorials if t["meta"].get("part") == part_title]
    return '<div class="tut-cards">\n' + "\n".join(cards) + "\n</div>"


def _parts_html(page_url):
    out = []
    for p in _parts:
        m = p["meta"]
        href = get_relative_url(p["url"], page_url)
        slug = p["url"].rstrip("/").split("/")[-1]
        out.append(
            '<section class="tut-part">\n'
            '<div class="tut-part__head">\n'
            f'  <span class="tut-part__num">Part {m["part_no"]}</span>\n'
            f'  <h2 id="{slug}"><a href="{html.escape(href)}">'
            f'{html.escape(m.get("title", ""))}</a></h2>\n'
            f'  <p>{html.escape(m.get("summary", ""))}</p>\n'
            '</div>\n'
            + _cards(m.get("title"), page_url) + "\n</section>")
    return "\n\n".join(out)


def _roadmap_html(meta):
    published = {p["meta"]["part_no"] for p in _parts}
    items = []
    for r in meta.get("roadmap", []):
        if r["part_no"] in published:
            continue
        text = html.escape(r.get("text", ""))
        text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
        items.append(f'  <li><span class="tut-roadmap__num">Part {r["part_no"]}</span>'
                     f'<span><b>{html.escape(r["title"])}</b> · {text}</span></li>')
    if not items:
        return ""
    return '<ul class="tut-roadmap">\n' + "\n".join(items) + "\n</ul>"


def on_page_markdown(markdown, page, config, files, **kwargs):
    """Replace the three placeholders with cards, part sections and roadmap."""
    if "<!-- tutorial-" not in markdown:
        return markdown
    if "<!-- tutorial-cards -->" in markdown:
        if "part_no" not in page.meta:
            raise PluginError(f"tutorial_cards: {page.file.src_uri} asks for "
                              f"tutorial cards but is not a part page (no part_no)")
        markdown = markdown.replace("<!-- tutorial-cards -->",
                                    _cards(page.meta.get("title"), page.url))
    markdown = markdown.replace("<!-- tutorial-parts -->", _parts_html(page.url))
    return markdown.replace("<!-- tutorial-roadmap -->", _roadmap_html(page.meta))
