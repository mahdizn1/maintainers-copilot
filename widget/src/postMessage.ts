// Outbound postMessage helpers.
//
// The loader (host_app/widget_loader.js) listens on the parent window
// and resizes the iframe whenever it sees one of our payloads. The
// shape is intentionally tiny so the loader's switch statement stays
// auditable on the maintainer's side.

export type WidgetMessage = {
  type: "RESIZE_WIDGET";
  expanded: boolean;
};

export function postResize(expanded: boolean): void {
  // `*` target is fine: the iframe's CSP frame-ancestors already
  // constrained which parents can host us. The payload carries no
  // secrets (just the open/closed boolean) so it doesn't matter who
  // sees it.
  window.parent.postMessage(
    { type: "RESIZE_WIDGET", expanded } satisfies WidgetMessage,
    "*",
  );
}
