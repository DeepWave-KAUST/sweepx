"""Creation and last-change dates of the pages imported from other repos.

mkdocs-multirepo copies ``docs/`` of DeepWave-KAUST/sweep without its history,
so git-revision-date-localized finds no commit for a ``solver/`` page and
falls back to the build date: every page said it changed on the day the site
was last built. This hook reads the history from a clone of its own and puts the
dates into the plugin's cache.

A page keeps its creation date when the file moves, and a move without an
edit is not a change. Neither are the commits in ``ignored_commits.txt``.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

URL = "https://github.com/DeepWave-KAUST/sweep"
BRANCH = "dev"                  # as in the `!import` line of mkdocs.yml
SECTION, SOURCE = "solver/", "docs/"
IGNORED = Path(__file__).with_name("ignored_commits.txt")


def _ignored() -> tuple[str, ...]:
    lines = (line.split("#")[0].strip() for line in IGNORED.read_text().splitlines())
    return tuple(line for line in lines if line)


def _history(url: str, branch: str) -> str:
    """The log of the branch, newest commit first, with the files each one touched.

    A merge lists the files that differ from both of its parents.
    """
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["git", "clone", "-q", "--bare", "--single-branch", "-b", branch, url, tmp], check=True)
        return subprocess.run(["git", "-C", tmp, "-c", "core.quotePath=false", "log", "--format=@%H %at",
                               "--name-status", "-M", "-l0", "-c", "--combined-all-paths", branch], check=True, stdout=subprocess.PIPE,
                              text=True).stdout


def page_dates(log: str, paths, ignored=()) -> dict:
    """``{path: ((hash, time) of the creation, (hash, time) of the last change)}``."""
    names = {p: p for p in paths}       # name at this point of the history -> name today
    first, last = {}, {}
    for line in log.splitlines():
        if line.startswith("@"):
            commit, time = line[1:].split()
            commit = commit, int(time)
            skip = bool(ignored) and commit[0].startswith(tuple(ignored))
            continue
        # "M  file", "R087  old  new"; for a merge "RM  old  file  file": a name per parent, then its own
        status, *files = line.split("\t")
        if not status or files[-1] not in names:
            continue
        page = names[files[-1]]
        first[page] = commit
        if status != "R100" and not skip:
            last.setdefault(page, commit)
        merge = status.isalpha() and len(status) > 1
        parents = zip(status, files) if merge else [(status[0], files[0])]
        older = [name for kind, name in parents if kind != "A"]
        if files[-1] not in older:      # older commits know the file by its old name, or not at all
            del names[files[-1]]
        names.update(dict.fromkeys(older, page))
    return {page: (first[page], last.get(page, first[page])) for page in first}


def on_files(files, config):
    plugin = config.plugins.get("git-revision-date-localized")
    if plugin is None or not plugin.config.get("enabled", True):
        return files
    pages = {SOURCE + re.sub(f"^{SECTION}", "", f.src_uri): str(Path(f.abs_src_path).absolute())
             for f in files.documentation_pages() if f.src_uri.startswith(SECTION) and f.abs_src_path}
    dates = page_dates(_history(URL, BRANCH), pages, _ignored())
    for path, (first, last) in dates.items():
        plugin.created_commits[pages[path]] = first
        plugin.last_revision_commits[pages[path]] = last
    return files
