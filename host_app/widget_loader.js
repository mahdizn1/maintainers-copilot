// Maintainer's Copilot — embeddable widget loader.
//
// What the maintainer pastes into their docs site:
//
//   <script src="https://copilot.example.com/widget_loader.js"
//           data-widget-id="<uuid>"
//           data-api-base="https://copilot.example.com"></script>
//
// data-api-base is optional — if omitted we derive it from this
// script's own src, so the snippet shown in the admin dashboard already
// works without further config.
//
// What this file does:
//   1. Finds its own <script> tag and reads data-widget-id.
//   2. Inserts an iframe pointing at <api-base>/widget/<widget_id>.
//   3. Listens for {type:"RESIZE_WIDGET", expanded} postMessage events
//      and resizes the iframe between bubble and panel dimensions.
//
// IIFE so we don't pollute window. No dependencies. Wraps in try/catch
// at the top level — a broken loader must never crash the host page.
(function () {
  "use strict";

  try {
    var BUBBLE = { width: "72px", height: "72px" };
    var PANEL = { width: "380px", height: "560px" };
    var BOTTOM = "20px";
    var RIGHT = "20px";

    // ---- locate our own <script> tag ----
    // document.currentScript works for synchronously-loaded <script>s,
    // which is the documented usage. Fall back to the last <script> on
    // the page (the one that ran us) for the async/defer edge case.
    var self =
      document.currentScript ||
      (function () {
        var scripts = document.getElementsByTagName("script");
        return scripts[scripts.length - 1];
      })();

    if (!self) {
      console.warn("[mcopilot] could not locate loader script tag");
      return;
    }

    var widgetId = self.getAttribute("data-widget-id");
    if (!widgetId) {
      console.warn("[mcopilot] missing data-widget-id on loader script");
      return;
    }

    // Derive API base from this script's own URL if not overridden.
    // Strip the trailing "/widget_loader.js" so the base ends without
    // a slash, then iframe src concatenates "/widget/<id>".
    var apiBase = self.getAttribute("data-api-base");
    if (!apiBase) {
      var src = self.src || "";
      apiBase = src.replace(/\/widget(_loader)?\.js(\?.*)?$/, "");
    }
    if (!apiBase) {
      console.warn("[mcopilot] could not derive api base from loader src");
      return;
    }

    // ---- build the iframe ----
    var iframe = document.createElement("iframe");
    iframe.src = apiBase + "/widget/" + encodeURIComponent(widgetId);
    iframe.title = "Maintainer's Copilot";
    iframe.allow = "clipboard-write";
    // The CSP frame-ancestors header set by the backend is what really
    // enforces who can embed us. sandbox is belt-and-braces — the
    // widget needs scripts, forms, same-origin (for localStorage in
    // its own origin), and popups (rare, but safer to allow than to
    // surprise a future feature).
    iframe.setAttribute(
      "sandbox",
      "allow-scripts allow-same-origin allow-forms allow-popups",
    );

    iframe.style.cssText = [
      "position: fixed",
      "bottom: " + BOTTOM,
      "right: " + RIGHT,
      "width: " + BUBBLE.width,
      "height: " + BUBBLE.height,
      "border: 0",
      "background: transparent",
      // High but not insanely high — host pages with their own modal
      // overlays still need to be able to win.
      "z-index: 2147483600",
      "color-scheme: normal",
    ].join(";");

    function appendIframe() {
      // documentElement is more robust than body — body may not exist
      // yet if the loader sits in <head> without `defer`.
      (document.body || document.documentElement).appendChild(iframe);
    }
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", appendIframe);
    } else {
      appendIframe();
    }

    // ---- postMessage listener ----
    // Resize the iframe when the React app reports a state change.
    // We do not call setOrigin checks here — the iframe's CSP
    // frame-ancestors header already restricted who can host us, and
    // the payload is a tiny boolean. We DO ignore messages that don't
    // come from our iframe's contentWindow.
    function onMessage(event) {
      if (event.source !== iframe.contentWindow) return;
      var data = event.data;
      if (!data || typeof data !== "object") return;
      if (data.type !== "RESIZE_WIDGET") return;

      var size = data.expanded ? PANEL : BUBBLE;
      iframe.style.width = size.width;
      iframe.style.height = size.height;
    }
    window.addEventListener("message", onMessage);
  } catch (err) {
    // A broken loader must never break the host page.
    try {
      console.warn("[mcopilot] loader error:", err);
    } catch (_) {
      /* swallow */
    }
  }
})();
