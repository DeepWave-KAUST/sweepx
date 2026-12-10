// Full search results page (docs/search.md, served at /search/?s=<query>).
//
// 1. Pressing Enter in the header search box opens this page instead of
//    jumping to the first hit. Picking a hit with the arrow keys and then
//    pressing Enter still opens that hit (focus has left the input then).
// 2. On the page itself the query is run through Material's own search
//    worker and index, so the ranking matches the header dropdown, and every
//    matching page is listed with its matching sections.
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
  var list = root.querySelector(".sweep-search__list");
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

  var SHOWN_SECTIONS = 6;

  function render(items) {
    list.innerHTML = "";
    if (!items.length) {
      meta.textContent = "No pages match “" + query + "”.";
      return;
    }
    meta.textContent = items.length + (items.length === 1 ? " page matches" : " pages match") +
      " “" + query + "”.";
    items.forEach(function (group) {
      var docs = group.slice();
      var at = docs.findIndex(function (d) { return d.location.indexOf("#") < 0; });
      var page = at >= 0 ? docs.splice(at, 1)[0] : docs[0];
      var li = el("li", "sweep-search__item");
      var head = el("a", "sweep-search__title", cleanTitle(page.title));
      head.href = hitHref(page);
      li.appendChild(head);
      li.appendChild(el("div", "sweep-search__path", ""));
      li.lastChild.textContent = crumbs(page.location);
      var teaser = page.text ? page : docs.find(function (d) { return d.text; });
      if (teaser) li.appendChild(el("div", "sweep-search__text", teaser.text));
      if (docs.length) {
        var secs = el("ul", "sweep-search__sections");
        var rest = docs.length > SHOWN_SECTIONS + 1 ? docs.splice(SHOWN_SECTIONS) : [];
        var addTo = function (ul) {
          return function (d) {
            var a = el("a", "", cleanTitle(d.title));
            a.href = hitHref(d);
            var s = el("li");
            s.appendChild(a);
            ul.appendChild(s);
          };
        };
        docs.forEach(addTo(secs));
        li.appendChild(secs);
        if (rest.length) {
          var more = el("button", "sweep-search__more");
          more.type = "button";
          more.textContent = "Show " + rest.length + " more matching sections";
          more.addEventListener("click", function () {
            rest.forEach(addTo(secs));
            more.remove();
          });
          li.appendChild(more);
        }
      }
      list.appendChild(li);
    });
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
