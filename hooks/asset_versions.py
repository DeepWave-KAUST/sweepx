"""Append a content hash to the site's own stylesheets and scripts.

The pages load ``stylesheets/extra.css`` and friends from the same URL after
every deploy, so a browser keeps serving its cached copy (Pages sends
``max-age=600``, and some browsers hold it longer) and a fixed style shows up
only after a hard refresh. This hook rewrites each local entry of
``extra_css`` and ``extra_javascript`` to ``path?v=<hash of the file>``: the
URL changes exactly when the file does, and unchanged files stay cached.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

log = logging.getLogger("mkdocs.hooks.asset_versions")


def _versioned(path: str, docs_dir: Path) -> str:
    """Return ``path`` with ``?v=<first 10 hex digits of its SHA-256>``.

    Remote URLs, paths that already carry a query and files that are not in
    ``docs_dir`` are returned unchanged. The last are files a plugin writes at
    build time (mkdocstrings adds ``assets/_mkdocstrings.css``); they change
    only with the plugin's version.
    """
    if "://" in path or path.startswith("//") or "?" in path:
        return path
    source = docs_dir / path
    if not source.is_file():
        log.debug("asset_versions: %s is not in docs/, left without a version", path)
        return path
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:10]
    return f"{path}?v={digest}"


def on_config(config, **kwargs):
    """Version the local entries of ``extra_css`` and ``extra_javascript``."""
    docs_dir = Path(config["docs_dir"])
    config["extra_css"] = [_versioned(p, docs_dir) for p in config["extra_css"]]
    for i, script in enumerate(config["extra_javascript"]):
        if isinstance(script, str):
            config["extra_javascript"][i] = _versioned(script, docs_dir)
        else:  # mkdocs >= 1.5: ExtraScriptValue with a .path
            script.path = _versioned(script.path, docs_dir)
    return config
