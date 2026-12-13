"""Mark inline code without spaces in table cells so it never wraps.

``extra.css`` lets inline code in a table wrap only at its own spaces, but a
browser also breaks after ``-``, ``/`` and ``=``, so a narrow column still
split ``--self-test``, ``1e-6`` or ``references/api-signatures.md`` in two.
CSS cannot tell a single token from a list such as ``['vp', 'vs', 'rho']``, and
making every code span ``nowrap`` widens tables whose lists should wrap. This
hook adds ``class="sw-token"`` to each plain ``<code>`` in a table whose text
has no whitespace; ``extra.css`` makes those spans ``nowrap``. It runs on every
page, including the docs that mkdocs-multirepo imports from the packages.
"""

from __future__ import annotations

import re

_TABLE = re.compile(r"<table\b.*?</table>", re.S)
# A plain code span (no attributes, no markup inside) whose text has no
# whitespace; entities such as &lt; are fine, they contain no space.
_TOKEN = re.compile(r"<code>([^<\s]+)</code>")


def mark_tokens(html: str) -> str:
    """Return ``html`` with space-free inline code inside tables marked."""
    return _TABLE.sub(
        lambda m: _TOKEN.sub(r'<code class="sw-token">\1</code>', m.group(0)), html
    )


def on_page_content(html, **kwargs):
    """Mark the space-free code spans in the page's tables."""
    return mark_tokens(html)
