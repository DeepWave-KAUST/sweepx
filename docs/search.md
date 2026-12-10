---
title: Search
search:
  exclude: true
hide:
  - navigation
  - toc
---

# Search

<div class="sweep-search" id="sweep-search-page">
  <form class="sweep-search__form" action="." method="get" role="search">
    <input class="sweep-search__input" type="search" name="s"
           placeholder="Search the docs" aria-label="Search the docs"
           autocomplete="off" spellcheck="false">
    <button class="sweep-search__button" type="submit">Search</button>
  </form>
  <p class="sweep-search__meta" aria-live="polite"></p>
  <div class="sweep-search__filters" role="group" aria-label="Result type"></div>
  <div class="sweep-search__results"></div>
  <noscript><p>Search needs JavaScript.</p></noscript>
</div>
