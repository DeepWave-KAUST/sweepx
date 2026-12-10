// Full search results page (docs/search.md, served at /search/?s=<query>).
//
// 1. Pressing Enter in the header search box opens this page instead of
//    jumping to the first hit. Picking a hit with the arrow keys and then
//    pressing Enter still opens that hit (focus has left the input then).
// 2. On the page itself the query is run through Material's own search
//    worker and index, so the ranking matches the header dropdown. Every
//    matching page is one entry (title, path, excerpt), grouped into API,
//    Guides and Examples; ?type=api|guides|examples shows one group in full.
//
// The page uses ?s= rather than ?q=: Material opens the search overlay on
// any page whose URL carries ?q=.
(function () {
  "use strict";

  var cfgEl = document.getElementById("__config");
  if (!cfgEl) return;
  var cfg = JSON.parse(cfgEl.textContent);
  var base = new URL(cfg.base + "/", location.href);
  var pageUrl = new URL("search/", base);

  // ── 1. Enter in the header box → results page ──────────────────────────
  window.addEventListener("keydown", function (ev) {
    if (ev.key !== "Enter" || ev.isComposing) return;
    var input = ev.target;
    if (!input || !input.classList || !input.classList.contains("md-search__input")) return;
    var q = input.value.trim();
    if (!q) return;
    ev.preventDefault();
    ev.stopImmediatePropagation();
    var url = new URL(pageUrl);
    url.searchParams.set("s", q);
    location.href = url.href;
  }, true);

  // ── 2. The results page ─────────────────────────────────────────────────
  var root = document.getElementById("sweep-search-page");
  if (!root) return;

  var input = root.querySelector(".sweep-search__input");
  var meta = root.querySelector(".sweep-search__meta");
  var filters = root.querySelector(".sweep-search__filters");
  var results = root.querySelector(".sweep-search__results");
  var query = (new URLSearchParams(location.search).get("s") || "").trim();
  input.value = query;
  if (!query) {
    meta.textContent = "Type a query and press Enter.";
    input.focus();
    return;
  }
  document.title = query + " · Search · " + document.title.split(" - ").pop();
  meta.textContent = "Searching…";

  function el(tag, cls, html) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (html !== undefined) e.innerHTML = html;
    return e;
  }

  // Link to a hit, with ?h= so search.highlight marks the terms there.
  function hitHref(doc) {
    var url = new URL(doc.location, base);
    var terms = Object.keys(doc.terms || {}).filter(function (t) { return doc.terms[t]; });
    if (terms.length) url.searchParams.set("h", terms.join(" "));
    return url.href;
  }

  // "loss/report/#d5-..." → "loss › report"
  function crumbs(location_) {
    var path = location_.split("#")[0].replace(/\/$/, "");
    return path ? path.split("/").join(" › ") : "Home";
  }

  // Notebook pages keep the heading permalink sign in their titles.
  function cleanTitle(html) { return html.replace(/\u00b6/g, ""); }

  // Result groups, in display order. A page's kind follows from its path.
  var KINDS = [
    { id: "api", label: "API" },
    { id: "guides", label: "Guides" },
    { id: "examples", label: "Examples" }
  ];
  var PER_GROUP = 5;                  // entries per group in the "All" view

  function kindOf(location_) {
    var path = "/" + location_.split("#")[0];
    if (/\/api\//.test(path) || /^\/(loss\/losses|opt\/optimizers)\//.test(path)) return "api";
    if (/\/(notebooks|examples|playground)\//.test(path)) return "examples";
    return "guides";
  }

  // Excerpt as plain text plus the <mark> highlights: the index text carries
  // the page's markup (lists, code blocks, non-breaking spaces) and raw TeX.
  function excerpt(html) {
    var src = el("div", "", html.replace(/\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\)/g, " "));
    var out = el("div", "sweep-search__text");
    (function walk(node) {
      node.childNodes.forEach(function (c) {
        if (c.nodeType === 3) {
          out.appendChild(document.createTextNode(c.textContent.replace(/[\s\u00a0]+/g, " ")));
        } else if (c.nodeType === 1 && c.tagName === "MARK") {
          var m = el("mark");
          m.textContent = c.textContent;
          out.appendChild(m);
        } else if (c.nodeType === 1) {
          out.appendChild(document.createTextNode(" "));
          walk(c);
        }
      });
    })(src);
    return out;
  }

  // One entry per page: title, path, one excerpt. The excerpt comes from the
  // page or section that actually contains a highlighted term.
  function entry(group) {
    var page = group.find(function (d) { return d.location.indexOf("#") < 0; }) || group[0];
    var best = group[0];                                  // highest-scoring hit
    var teaser = group.find(function (d) { return d.text && d.text.indexOf("<mark") >= 0; }) ||
      group.find(function (d) { return d.text; });
    var li = el("li", "sweep-search__item");
    var head = el("a", "sweep-search__title", cleanTitle(page.title));
    head.href = hitHref(best === page ? page : best);
    li.appendChild(head);
    var path = el("div", "sweep-search__path");
    path.textContent = crumbs(page.location);
    li.appendChild(path);
    if (teaser) li.appendChild(excerpt(teaser.text));
    return li;
  }

  var groups = {};                    // kind id → result items
  var active = new URLSearchParams(location.search).get("type") || "all";

  function setActive(kind) {
    active = kind;
    var url = new URL(location.href);
    if (kind === "all") url.searchParams.delete("type");
    else url.searchParams.set("type", kind);
    history.replaceState({}, "", url);
    draw();
  }

  function draw() {
    var total = KINDS.reduce(function (n, k) { return n + groups[k.id].length; }, 0);
    if (!KINDS.some(function (k) { return k.id === active && groups[k.id].length; })) active = "all";

    filters.innerHTML = "";
    [{ id: "all", label: "All", n: total }].concat(KINDS.map(function (k) {
      return { id: k.id, label: k.label, n: groups[k.id].length };
    })).forEach(function (f) {
      var b = el("button", "sweep-search__filter" + (f.id === active ? " sweep-search__filter--active" : ""));
      b.type = "button";
      b.textContent = f.label + " " + f.n;
      b.disabled = !f.n;
      b.setAttribute("aria-pressed", f.id === active ? "true" : "false");
      b.addEventListener("click", function () { setActive(f.id); });
      filters.appendChild(b);
    });

    results.innerHTML = "";
    KINDS.forEach(function (k) {
      var items = groups[k.id];
      if (!items.length || (active !== "all" && active !== k.id)) return;
      var shown = active === "all" ? items.slice(0, PER_GROUP) : items;
      var section = el("section", "sweep-search__group");
      if (active === "all") {
        var h = el("h2", "sweep-search__heading");
        h.textContent = k.label;
        section.appendChild(h);
      }
      var ol = el("ol", "sweep-search__list");
      shown.forEach(function (g) { ol.appendChild(entry(g)); });
      section.appendChild(ol);
      if (shown.length < items.length) {
        var more = el("button", "sweep-search__more");
        more.type = "button";
        more.textContent = "Show all " + items.length + " " + k.label + " results";
        more.addEventListener("click", function () { setActive(k.id); window.scrollTo(0, 0); });
        section.appendChild(more);
      }
      results.appendChild(section);
    });
  }

  function render(items) {
    KINDS.forEach(function (k) { groups[k.id] = []; });
    items.forEach(function (g) {
      var page = g.find(function (d) { return d.location.indexOf("#") < 0; }) || g[0];
      groups[kindOf(page.location)].push(g);
    });
    if (!items.length) {
      meta.textContent = "No pages match “" + query + "”.";
      return;
    }
    meta.textContent = items.length + (items.length === 1 ? " page matches" : " pages match") +
      " “" + query + "”.";
    draw();
  }

  var worker = new Worker(new URL(cfg.search, location.href));
  worker.onerror = function () { meta.textContent = "Search failed to load."; };
  worker.onmessage = function (ev) {
    var msg = ev.data;
    if (msg.type === 1) worker.postMessage({ type: 2, data: query });   // READY → QUERY
    else if (msg.type === 3) render(msg.data.items || []);              // RESULT
  };
  fetch(new URL("search/search_index.json", base))
    .then(function (r) { return r.json(); })
    .then(function (index) {
      worker.postMessage({                                              // SETUP
        type: 0,
        data: { config: index.config, docs: index.docs, options: { suggest: false } }
      });
    })
    .catch(function () { meta.textContent = "Search failed to load."; });
})();
