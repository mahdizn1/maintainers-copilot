// widget_loader.js
// Tiny <script> shim copied into the host site. Reads the widget URL from a
// data-attribute and injects the real bundle. Day 1: stub only.
(function () {
  var s = document.createElement("script");
  s.src = (window.MCOPILOT_WIDGET_URL || "/widget.js");
  s.async = true;
  document.head.appendChild(s);
})();
