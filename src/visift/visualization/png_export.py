"""
Downloaded PNGs name their chart.

Cards that show a chart's title as a page heading draw the figure without it
(set_header(title=False)), and keep the full header, title included, in
layout.meta["export_title"]. The script below runs in the page (the app
mounts it once; the HTML report embeds it): when the toolbar's download
button is pressed, it puts that header in place for the instant Plotly copies
the layout for the image, then puts the on-screen header back. Plotly copies
the layout synchronously when the download starts, so the page itself never
redraws with the title.

PNG_WIDTH fixes the image width, so the wrapped title fits whatever the width
of the screen the chart was downloaded from.
"""

PNG_WIDTH = 900
PNG_SCALE = 2

PNG_TITLE_SCRIPT = """
(function () {
  if (window.__visiftPngTitles) return;
  window.__visiftPngTitles = true;
  document.addEventListener("click", function (event) {
    var target = event.target;
    var button = target && target.closest ? target.closest(".modebar-btn") : null;
    if (!button) return;
    var name = button.getAttribute("data-title") || "";
    if (name.indexOf("Download plot") !== 0) return;
    var plot = button.closest(".js-plotly-plot");
    var layout = plot && plot.layout;
    var header = layout && layout.meta && layout.meta.export_title;
    if (!header) return;
    var shown = layout.title;
    layout.title = header;
    setTimeout(function () { layout.title = shown; }, 0);
  }, true);
})();
"""


def png_options(filename: str) -> dict[str, object]:
    """Plotly toImageButtonOptions: a 2x PNG, PNG_WIDTH wide, named filename."""

    return {
        "format": "png",
        "filename": filename,
        "width": PNG_WIDTH,
        "scale": PNG_SCALE,
    }


def png_filename(title: object) -> str:
    """A file name from a chart title: "average-churned-by-region"."""

    slug = "".join(c if c.isalnum() else "-" for c in str(title).lower())
    return slug.strip("-") or "visift-chart"
