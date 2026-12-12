library(ggplot2)
library(readr)

# Physical units: 178 mm at 300 dpi; type sizes are points, never pixel sizes.
figure_font <- "WenQuanYi Zen Hei"
figure_width_mm <- 178
figure_sizes <- c(title = 10, tick = 9, key = 8.5)
figure_palette <- c(blue = "#2D7495", orange = "#AC4D32", purple = "#805A9A",
                    green = "#315A42", gold = "#916C1C", teal = "#447F79",
                    pink = "#B44F83", grey = "#535661")
figure_sequential <- c("#F1F6FA", "#B9C8D8", "#7E9FBC", "#2D7495", "#164860")
figure_diverging <- c("#2D7495", "#F5EFE4", "#AC4D32")
figure_ink <- "#24313A"
figure_country_colours <- c(
  "澳大利亚" = "#2D7495", "中国" = "#AC4D32", "英格兰" = "#805A9A",
  "英格兰和威尔士" = "#805A9A", "英国" = "#805A9A", "日本" = "#315A42",
  "新西兰" = "#916C1C", "瑞典" = "#447F79", "新加坡" = "#B44F83",
  "美国" = "#535661", "巴西" = "#648FC9", "泰国" = "#B19238", "南非" = "#598171"
)
figure_country_aliases <- list(
  "澳大利亚" = c("AU", "AUS", "Australia"), "中国" = c("CN", "CHN", "China"),
  "英国" = c("GB", "GBR", "United_Kingdom", "United Kingdom"),
  "日本" = c("JP", "JPN", "Japan"), "新西兰" = c("NZ", "NZL", "New_Zealand", "New Zealand"),
  "瑞典" = c("SE", "SWE", "Sweden"), "新加坡" = c("SG", "SGP", "Singapore"),
  "美国" = c("US", "USA", "United_States", "United States"),
  "巴西" = c("BRA", "Brazil"), "泰国" = c("THA", "Thailand"), "南非" = c("ZAF", "South Africa")
)
for (country in names(figure_country_aliases)) {
  figure_country_colours[figure_country_aliases[[country]]] <- figure_country_colours[[country]]
}
figure_region_colours <- c("非洲" = "#2D7495", "美洲" = "#AC4D32", "东地中海" = "#805A9A",
                           "欧洲" = "#315A42", "东南亚" = "#916C1C", "西太平洋" = "#447F79", "全球" = "#535661")
figure_region_colours[c("AFR", "AMR", "EMR", "EUR", "SEAR", "WPR", "Global")] <- unname(figure_region_colours)
figure_categorical <- function(n) {
  if (n <= length(figure_palette)) return(unname(figure_palette[seq_len(n)]))
  grDevices::colorRampPalette(unname(figure_palette), space = "Lab")(n)
}
options(
  ggplot2.discrete.colour = function(...) discrete_scale("colour", palette = figure_categorical, ...),
  ggplot2.discrete.fill = function(...) discrete_scale("fill", palette = figure_categorical, ...)
)
figure_clone <- function(object) {
  force(object)
  ggproto(NULL, object)
}

figure_theme <- function() {
  theme_classic(base_size = figure_sizes[["title"]], base_family = figure_font) + theme(
    text = element_text(family = figure_font, colour = figure_ink),
    axis.title = element_text(size = figure_sizes[["title"]]),
    axis.text = element_text(size = figure_sizes[["tick"]], colour = figure_ink),
    legend.title = element_text(size = figure_sizes[["key"]]),
    legend.text = element_text(size = figure_sizes[["key"]]),
    strip.text = element_text(size = figure_sizes[["key"]], face = "bold"),
    plot.title = element_blank(), plot.subtitle = element_blank(), plot.caption = element_blank(),
    axis.line = element_line(linewidth = .35, colour = "black"),
    axis.ticks = element_line(linewidth = .35, colour = "black"),
    axis.ticks.length = grid::unit(1.2, "mm"),
    panel.grid = element_blank(),
    legend.background = element_blank(), legend.key = element_blank(),
    plot.margin = margin(6, 8, 6, 6)
  )
}

figure_cn_number <- function(accuracy = NULL, ...) {
  base_fmt <- scales::label_number(accuracy = accuracy, big.mark = " ", ...)
  function(x) {
    out <- base_fmt(x)
    out <- gsub("^\\s+|\\s+$", "", out)
    out
  }
}

# Draw a textbook Chinese medical statistics broken Y-axis double-slash (//)
# straddling the Y-axis spine at x = x_pos around y = y_break.
figure_y_break_layers <- function(x_pos, y_break, dx, dy, gap = dy * 0.55) {
  list(
    annotate("segment",
             x = x_pos, xend = x_pos,
             y = y_break - gap, yend = y_break + gap,
             colour = "white", linewidth = 1.6),
    annotate("segment",
             x = x_pos - dx, xend = x_pos + dx,
             y = y_break - gap - dy * 0.45, yend = y_break - gap + dy * 0.45,
             colour = "black", linewidth = 0.45),
    annotate("segment",
             x = x_pos - dx, xend = x_pos + dx,
             y = y_break + gap - dy * 0.45, yend = y_break + gap + dy * 0.45,
             colour = "black", linewidth = 0.45)
  )
}

# Override every explicit child size too, while retaining angle, justification,
# semantic axis colours and the intentionally blank axes of maps and diagrams.
figure_standardize_plot <- function(plot) {
  effective <- theme_get() + plot$theme
  names_text <- unique(c("text", "axis.title", "axis.text", "legend.title", "legend.text",
                         "strip.text", names(effective)[vapply(effective, inherits, logical(1), "element_text")]))
  semantic_axes <- c("axis.title.y.left", "axis.title.y.right", "axis.text.y.left", "axis.text.y.right")
  updates <- list()
  for (name in names_text) {
    element <- effective[[name]]
    if (inherits(element, "element_blank")) next
    if (!inherits(element, "element_text")) element <- element_text()
    element$family <- figure_font
    explicit <- plot$theme[[name]]
    keep_colour <- name %in% semantic_axes && inherits(explicit, "element_text") && !is.null(explicit$colour)
    if (!keep_colour) element$colour <- figure_ink
    element$size <- if (startsWith(name, "axis.text")) figure_sizes[["tick"]] else
      if (startsWith(name, "legend") || startsWith(name, "strip")) figure_sizes[["key"]] else figure_sizes[["title"]]
    updates[[name]] <- element
  }
  caption_txt <- plot$labels$caption
  has_map_approval <- is.character(caption_txt) && length(caption_txt) == 1L &&
    nzchar(caption_txt) && grepl("审图号|GS\\(", caption_txt)
  updates$plot.title <- element_blank()
  updates$plot.subtitle <- element_blank()
  updates$plot.caption <- if (has_map_approval) {
    element_text(
      family = figure_font,
      size = figure_sizes[["key"]],
      colour = "#535661",
      hjust = 1,
      vjust = 0,
      margin = margin(t = 3.5, r = 2, b = 0, l = 0)
    )
  } else {
    element_blank()
  }
  if (has_map_approval) updates$plot.caption.position <- "plot"
  updates$panel.grid <- element_blank()
  updates$panel.grid.major <- element_blank()
  updates$panel.grid.minor <- element_blank()
  updates$legend.background <- element_blank()
  updates$legend.key <- element_blank()
  plot <- plot + do.call(theme, updates)
  for (j in seq_along(plot$scales$scales)) {
    original_scale <- plot$scales$scales[[j]]
    if (inherits(original_scale, "ScaleContinuousPosition") &&
        grepl("log", original_scale$trans$name) && inherits(original_scale$labels, "waiver")) {
      replacement_scale <- figure_clone(original_scale)
      replacement_scale$labels <- figure_cn_number()
      plot$scales$scales[[j]] <- replacement_scale
    }
  }
  plot$layers <- lapply(plot$layers, function(layer) {
    original_layer <- layer
    layer <- figure_clone(original_layer)
    if (inherits(layer$geom, "GeomText") || inherits(layer$geom, "GeomLabel") ||
        inherits(layer$geom, "GeomTextRepel") || inherits(layer$geom, "GeomLabelRepel")) {
      layer$aes_params$family <- figure_font
      if (is.null(layer$mapping$size)) layer$aes_params$size <- figure_sizes[["key"]] / ggplot2::.pt
    }
    layer
  })
  trained <- ggplot_build(plot)
  for (aesthetic in c("colour", "fill")) {
    scale <- trained$plot$scales$get_scales(aesthetic)
    if (is.null(scale) || !scale$is_discrete() || inherits(scale, "ScaleDiscreteIdentity")) next
    levels <- scale$get_limits()
    domain <- if (all(levels %in% names(figure_country_colours))) figure_country_colours else
      if (all(levels %in% names(figure_region_colours))) figure_region_colours else NULL
    if (!length(levels) || is.null(domain)) next
    original <- plot$scales$get_scales(aesthetic)
    if (is.null(original)) {
      add_scale <- if (aesthetic == "colour") scale_colour_manual else scale_fill_manual
      plot <- plot + add_scale(values = domain[levels])
    } else {
      colours <- domain[levels]
      replacement <- figure_clone(original)
      replacement$palette <- local({ values <- colours; function(n) values })
      replacement$palette.cache <- NULL
      plot$scales$scales[[which(vapply(plot$scales$scales, identical, logical(1), original))]] <- replacement
    }
  }
  # Text inside heatmap cells uses whichever neutral ink reaches the stronger
  # contrast against the actual trained fill, including missing-value cells.
  tile <- which(vapply(plot$layers, function(layer) inherits(layer$geom, "GeomTile"), logical(1)))
  if (length(tile)) {
    cells <- trained$data[[tile[1]]]
    for (j in seq_along(plot$layers)) {
      layer <- plot$layers[[j]]
      if (!inherits(layer$geom, "GeomText") || !is.null(layer$mapping$colour) || !is.null(plot$mapping$colour)) next
      text_data <- trained$data[[j]]
      matched <- match(paste(text_data$x, text_data$y), paste(cells$x, cells$y))
      if (anyNA(matched)) next
      rgb <- grDevices::col2rgb(cells$fill[matched]) / 255
      rgb <- ifelse(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055)^2.4)
      luminance <- as.vector(c(.2126, .7152, .0722) %*% rgb)
      ink_rgb <- grDevices::col2rgb(figure_ink) / 255
      ink_rgb <- ifelse(ink_rgb <= .04045, ink_rgb / 12.92, ((ink_rgb + .055) / 1.055)^2.4)
      ink_luminance <- as.numeric(c(.2126, .7152, .0722) %*% ink_rgb)
      white_contrast <- 1.05 / (luminance + .05)
      ink_contrast <- (luminance + .05) / (ink_luminance + .05)
      plot$layers[[j]]$aes_params$colour <- ifelse(white_contrast > ink_contrast, "white", figure_ink)
    }
  }
  plot
}

source("src/figures_r/figure_panels.R")
source("src/figures_r/figure_qa.R")

# Multi-view inputs normally become separate PNGs. FIG-0536 keeps its two
# aligned country panels together so readers can compare each country's results.
save_figure_r <- function(plot, out, width_mm = 178, height_mm = 100, dpi = 300) {
  out <- sub("\\.png$", "", out)
  source_path <- paste0(out, ".png")
  selected <- getOption("thesis.figure.targets")
  key <- normalizePath(if (grepl("^/", source_path)) source_path else file.path(getwd(), source_path), mustWork = FALSE)
  if (!is.null(selected) && !key %in% selected) return(invisible(NULL))
  views <- figure_single_views(plot)
  for (i in seq_along(views)) {
    view <- views[[i]]
    suffix <- if (length(views) == 1L) "" else sprintf("_view_%02d", i)
    destination <- paste0(out, suffix, ".png")
    stage <- getOption("thesis.figure.stage")
    if (!is.null(stage)) destination <- file.path(stage, sub(paste0("^", getwd(), "/"), "", normalizePath(destination, mustWork = FALSE)))
    dir.create(dirname(destination), recursive = TRUE, showWarnings = FALSE)
    p <- figure_standardize_plot(view$plot)
    built <- ggplot_build(p)
    expected_panels <- 1L
    stopifnot(nrow(built$layout$layout) == expected_panels, !inherits(p, "patchwork"))
    # Ordinary time-series figures use a common size; dense row plots retain
    # enough vertical space to keep the same physical text size readable.
    height <- if (length(views) > 1L) 100 else height_mm
    y <- built$layout$panel_params[[1]]$y
    if (y$scale$is_discrete()) height <- max(height, 30 + 4.5 * length(y$get_labels()))
    ggsave(destination, p, device = grDevices::png, width = figure_width_mm,
           height = height, units = "mm", dpi = 300, bg = "white", limitsize = FALSE)
    if (isTRUE(getOption("thesis.figure.qa"))) {
      figure_text_geometry(p, figure_width_mm, height, sub("\\.png$", "_text.tsv", destination))
    }
    registry <- getOption("thesis.figure.registry")
    if (!is.null(registry)) {
      theme_final <- theme_get() + p$theme
      row <- data.frame(source_path = key, rendered_path = destination,
        view = i, views = length(views), view_label = gsub("[\r\n\t]+", " ", view$label),
        width_mm = figure_width_mm, height_mm = height, dpi = 300,
        font = figure_font, axis_title_pt = figure_sizes[["title"]],
        axis_text_pt = figure_sizes[["tick"]], legend_text_pt = figure_sizes[["key"]],
        panels = nrow(built$layout$layout))
      utils::write.table(row, registry, sep = "\t", row.names = FALSE, col.names = !file.exists(registry),
                  quote = FALSE, append = file.exists(registry))
    }
  }
  invisible(NULL)
}
