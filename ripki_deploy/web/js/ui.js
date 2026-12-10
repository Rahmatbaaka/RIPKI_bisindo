// Perilaku antarmuka retro: tampilan Beranda/Terjemahkan, layar penuh, lencana LIVE.
// Tidak menyentuh logika kamera dan model (translate.js, contribute.js).
(() => {
  const $ = (id) => document.getElementById(id);

  // ---------- layar penuh ----------
  const fs = $("fsToggle");
  if (fs && document.fullscreenEnabled) {
    fs.hidden = false;
    fs.addEventListener("click", () => {
      if (document.fullscreenElement) document.exitFullscreen();
      else document.documentElement.requestFullscreen().catch(() => {});
    });
    document.addEventListener("fullscreenchange", () => fs.setAttribute("aria-pressed", String(!!document.fullscreenElement)));
  }

  // ---------- lencana LIVE mengikuti status bingkai kamera ----------
  const stage = $("stage"), badge = $("liveBadge");
  if (stage && badge) {
    const label = { idle: "STANDBY", searching: "LIVE", tracking: "LIVE", error: "ERROR" };
    const sync = () => {
      const s = stage.dataset.state || "idle";
      badge.textContent = label[s] || "STANDBY";
      badge.dataset.state = s;
    };
    new MutationObserver(sync).observe(stage, { attributes: true, attributeFilter: ["data-state"] });
    sync();
  }

  // ---------- Beranda <-> Terjemahkan (hanya di index.html) ----------
  const win = $("win"), welcome = $("view-welcome"), app = $("view-app");
  if (!win || !welcome || !app) return;

  const APP_HASHES = ["terjemahkan", "panduan", "batasan"];
  const links = document.querySelectorAll("a[data-route]");
  let current = null;

  function route(focus) {
    const h = location.hash.slice(1);
    let view = current || "welcome";
    if (APP_HASHES.includes(h)) view = "app";
    else if (h === "") view = "welcome";

    const changed = view !== current;
    if (changed) {
      if (view === "welcome" && $("stop") && !$("stop").hidden) $("stop").click();
      welcome.hidden = view !== "welcome";
      app.hidden = view !== "app";
      win.dataset.view = view;
      current = view;
    }

    const active = view === "welcome" ? "welcome" : h === "panduan" ? "panduan" : "terjemahkan";
    links.forEach((a) => (a.dataset.route === active ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current")));

    if (!changed && !focus) return;
    if (h === "panduan" || h === "batasan") $(h).scrollIntoView();
    else if (changed || APP_HASHES.includes(h) || h === "") {
      window.scrollTo(0, 0);
      if (focus) $(view === "app" ? "h-app" : "h-welcome").focus({ preventScroll: true });
    }
  }

  function go(name) {
    history.pushState(null, "", name === "welcome" ? location.pathname + location.search : "#" + name);
    route(true);
  }

  document.addEventListener("click", (e) => {
    const a = e.target.closest("a[data-route]");
    if (!a || e.button || e.metaKey || e.ctrlKey || e.shiftKey) return;
    e.preventDefault();
    go(a.dataset.route);
  });
  $("btn-start").addEventListener("click", () => go("terjemahkan"));
  $("btnBack").addEventListener("click", () => go("welcome"));
  window.addEventListener("popstate", () => route(true));

  route(false);
})();
