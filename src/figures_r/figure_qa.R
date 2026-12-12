# Record text rectangles in physical millimetres on the actual R PNG device.
# These feed the collision/boundary audit; angle and font metrics are retained.
figure_text_geometry <- function(plot, width, height, path) {
  temporary <- tempfile(fileext = ".png")
  grDevices::png(temporary, width = width, height = height, units = "mm", res = 300, bg = "white")
  on.exit({ grDevices::dev.off(); unlink(temporary) })
  grid::grid.newpage(); grid::grid.draw(ggplotGrob(plot)); grid::grid.force()
  listing <- grid::grid.ls(print = FALSE, viewports = TRUE, grobs = TRUE)
  records <- list()
  for (i in seq_along(listing$name)) {
    if (listing$type[i] != "grobListing") next
    address <- paste(c(listing$gPath[i], listing$name[i]), collapse = "::")
    grob <- grid::grid.get(address)
    if (!inherits(grob, "text") || !length(grob$label)) next
    grid::upViewport(0)
    parts <- strsplit(listing$vpPath[i], "::", fixed = TRUE)[[1]]
    if (length(parts) > 1L) grid::downViewport(do.call(grid::vpPath, as.list(parts[-1])))
    for (j in seq_along(grob$label)) {
      single <- grob
      single$label <- grob$label[j]
      label_txt <- paste(as.character(single$label), collapse = "")
      if (!nzchar(label_txt)) next
      for (property in names(single$gp)) {
        value <- single$gp[[property]]
        if (length(value) > 1L) single$gp[[property]] <- value[(j - 1L) %% length(value) + 1L]
      }
      single$x <- grob$x[(j - 1L) %% length(grob$x) + 1L]
      single$y <- grob$y[(j - 1L) %% length(grob$y) + 1L]
      angle <- if (is.null(grob$rot)) 0 else grob$rot[(j - 1L) %% length(grob$rot) + 1L]
      single$rot <- 0
      w <- grid::convertWidth(grid::grobWidth(single), "mm", valueOnly = TRUE)
      h <- grid::convertHeight(grid::grobHeight(single), "mm", valueOnly = TRUE)
      loc <- grid::deviceLoc(single$x, single$y, valueOnly = TRUE)
      justification <- function(value, fallback, axis) {
        if (!is.null(value)) return(value[(j - 1L) %% length(value) + 1L])
        if (is.numeric(fallback)) return(fallback[min(axis, length(fallback))])
        word <- fallback[min(axis, length(fallback))]
        if (word %in% c("left", "bottom")) 0 else if (word %in% c("right", "top")) 1 else .5
      }
      hj <- justification(single$hjust, single$just, 1)
      vj <- justification(single$vjust, single$just, 2)
      theta <- angle * pi / 180
      x <- c(-hj * w, (1 - hj) * w, (1 - hj) * w, -hj * w)
      y <- c(-vj * h, -vj * h, (1 - vj) * h, (1 - vj) * h)
      xx <- loc$x * 25.4 + x * cos(theta) - y * sin(theta)
      yy <- loc$y * 25.4 + x * sin(theta) + y * cos(theta)
      role <- if (grepl("axis-[tblr]", address)) regmatches(address, regexpr("axis-[tblr]", address)) else
        if (grepl("guide-box", address)) "legend" else if (grepl("[xy]lab-", address)) "axis_title" else "mark"
      records[[length(records) + 1L]] <- data.frame(
        label = label_txt, role = role, grob = address,
        x1 = xx[1], y1 = yy[1], x2 = xx[2], y2 = yy[2], x3 = xx[3], y3 = yy[3], x4 = xx[4], y4 = yy[4],
        width_mm = width, height_mm = height, font = single$gp$fontfamily %||% figure_font,
        font_pt = single$gp$fontsize %||% NA_real_)
    }
  }
  if (length(records)) utils::write.table(do.call(rbind, records), path, sep = "\t", row.names = FALSE, quote = TRUE)
}
`%||%` <- function(left, right) if (is.null(left)) right else left
