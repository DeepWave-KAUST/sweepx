"""Search-result titles and descriptions for pages imported from other repos.

Pages written in this repo set ``seo_title`` and ``description`` in their own
front matter (see ``docs/index.md``). The landing pages of the imported
sections (``solver/`` comes from DeepWave-KAUST/sweep) have no front matter
here, and their own nav title ("Home") would otherwise become the browser and
search-result title "Home - SWEEPX", which search engines then rank as the
site's home page. This hook gives them a title and description of their own
without touching the nav label.
"""

from __future__ import annotations

PAGES = {
    "solver/index.md": {
        "seo_title": "sweep-solver: differentiable GPU wave-equation engine | sweepx",
        "description": (
            "sweep-solver (import sweep) is the differentiable wave-equation "
            "engine of sweepx: acoustic, elastic, anisotropic, visco-elastic "
            "and spectral-element propagators on GPUs, with autograd "
            "gradients for full-waveform inversion and RTM."
        ),
    },
}


def on_page_markdown(markdown, page, config, files):
    """Fill ``seo_title``/``description`` for the pages listed in ``PAGES``.

    Values already in the page's front matter win.
    """
    for key, value in PAGES.get(page.file.src_uri, {}).items():
        page.meta.setdefault(key, value)
    return markdown
