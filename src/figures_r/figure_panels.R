# Split existing multi-view definitions without dropping facet-specific data or
# combining values from different units. Every returned plot is one ggplot panel.
figure_single_views <- function(plot, label = "") {
  if (inherits(plot, "patchwork")) {
    children <- plot$patches$plots
    last <- plot
    last$patches <- NULL
    class(last) <- setdiff(class(last), c("patchwork", "patchwork_link"))
    children <- c(children, list(last))
    output <- list()
    for (i in seq_along(children)) {
      child_label <- as.character(children[[i]]$labels$title)
      if (!length(child_label) || !nzchar(child_label)) child_label <- paste0("视图", i)
      output <- c(output, figure_single_views(children[[i]], child_label))
    }
    return(output)
  }
  if (inherits(plot$facet, "FacetNull")) {
    # Composite layouts sometimes hid repeated country labels on a right-hand
    # chart. Restore them when that chart becomes an independent figure.
    if (nzchar(label) && inherits(plot$theme$axis.text.y, "element_blank")) {
      y <- ggplot_build(plot)$layout$panel_params[[1]]$y
      if (y$scale$is_discrete()) plot <- plot + theme(axis.text.y = element_text(), axis.ticks.y = element_line())
    }
    return(list(list(plot = plot, label = label)))
  }
  layout <- ggplot_build(plot)$layout$layout
  dimensions <- setdiff(names(layout), c("PANEL", "ROW", "COL", "SCALE_X", "SCALE_Y", "COORD", "AXIS_X", "AXIS_Y"))
  stopifnot(length(dimensions) > 0)
  lapply(seq_len(nrow(layout)), function(i) {
    filter_frame <- function(data) {
      if (is.null(data) || inherits(data, "waiver") || !is.data.frame(data)) return(data)
      keep <- rep(TRUE, nrow(data))
      for (field in intersect(dimensions, names(data))) {
        wanted <- layout[[field]][i]
        keep <- keep & if (is.na(wanted)) is.na(data[[field]]) else (!is.na(data[[field]]) & as.character(data[[field]]) == as.character(wanted))
      }
      data[keep, , drop = FALSE]
    }
    p <- plot
    p$data <- filter_frame(p$data)
    p$layers <- lapply(p$layers, function(layer) {
      next_layer <- figure_clone(layer)
      next_layer$data <- filter_frame(layer$data)
      next_layer
    })
    p$facet <- facet_null()
    if ("metric" %in% dimensions && is.null(p$labels$x)) {
      metric <- as.character(layout$metric[i])
      units <- c("DALYs率" = "DALYs率（DALY/10万人）", "发病率" = "发病率（病例/10万人）")
      if (metric %in% names(units)) p <- p + labs(x = units[[metric]])
    }
    value <- paste(vapply(dimensions, function(field) as.character(layout[[field]][i]), character(1)), collapse = "；")
    list(plot = p, label = paste(c(label[nzchar(label)], value), collapse = "；"))
  })
}
