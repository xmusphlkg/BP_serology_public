# Shared three-line table + aligned statistical chart builder (Figure 7-5 architecture).
source("src/figures_r/figure_theme.R")
suppressPackageStartupMessages({
  library(dplyr)
})

ft_rule_heavy <- 0.60
ft_rule_mid <- 0.35
ft_rule_thin <- 0.25
ft_zebra_fill <- "#F0F4F5"
ft_spanner_col <- "#55616A"
ft_divider_col <- "#B7C2C9"
ft_ref_col <- "#76818A"

ft_layout <- function(n_rows, header_tiers = 2L, header_scale = 1, y_bot = 0.5) {
  y_mid <- n_rows + 0.5
  if (header_tiers == 1L) {
    list(
      y_bot = y_bot,
      y_mid = y_mid,
      y_sub = y_mid + 0.54 * header_scale,
      y_rule = NA_real_,
      y_group = NA_real_,
      y_country = y_mid + 0.54 * header_scale,
      y_top = y_mid + 1.08 * header_scale
    )
  } else {
    list(
      y_bot = y_bot,
      y_mid = y_mid,
      y_sub = y_mid + 0.52 * header_scale,
      y_rule = y_mid + 1.04 * header_scale,
      y_group = y_mid + 1.54 * header_scale,
      y_country = y_mid + 1.04 * header_scale,
      y_top = y_mid + 2.08 * header_scale
    )
  }
}

ft_zebra_odd <- function(y_vals) {
  ys <- sort(unique(y_vals))
  keep <- ys[seq(1L, length(ys), by = 2L)]
  tibble::tibble(ymin = keep - 0.5, ymax = keep + 0.5)
}

ft_panel <- function(layout, zebra_bands = NULL, highlight_bands = NULL, dividers = NULL,
                     plot_margin = margin(2, 0, 1.5, 0, unit = "mm")) {
  p <- ggplot()
  if (!is.null(zebra_bands) && nrow(zebra_bands) > 0L) {
    p <- p + geom_rect(data = zebra_bands, aes(ymin = ymin, ymax = ymax),
                       xmin = -Inf, xmax = Inf, fill = ft_zebra_fill)
  }
  if (!is.null(highlight_bands) && nrow(highlight_bands) > 0L) {
    p <- p + geom_rect(data = highlight_bands, aes(ymin = ymin, ymax = ymax, fill = fill),
                       xmin = -Inf, xmax = Inf, show.legend = FALSE) +
      scale_fill_identity()
  }
  if (!is.null(dividers) && nrow(dividers) > 0L) {
    for (i in seq_len(nrow(dividers))) {
      d <- dividers[i, ]
      lt <- if ("linetype" %in% names(d) && !is.na(d$linetype)) d$linetype else "dashed"
      col <- if ("colour" %in% names(d) && !is.na(d$colour)) d$colour else ft_divider_col
      lw <- if ("linewidth" %in% names(d) && !is.na(d$linewidth)) d$linewidth else 0.30
      p <- p + geom_hline(yintercept = d$y, colour = col, linewidth = lw, linetype = lt)
    }
  }
  p +
    geom_hline(yintercept = layout$y_mid, colour = figure_ink, linewidth = ft_rule_mid) +
    geom_hline(yintercept = c(layout$y_bot, layout$y_top), colour = figure_ink, linewidth = ft_rule_heavy) +
    scale_y_continuous(limits = c(layout$y_bot, layout$y_top), expand = c(0, 0), breaks = NULL) +
    coord_cartesian(ylim = c(layout$y_bot, layout$y_top), clip = "off") +
    labs(x = NULL, y = NULL) +
    figure_theme() +
    theme(
      axis.line.y = element_blank(),
      axis.ticks.y = element_blank(),
      plot.margin = plot_margin
    )
}

ft_header <- function(x, y, label, hjust = 0.5, colour = figure_ink, parse = FALSE) {
  annotate("text", x = x, y = y, label = label, hjust = hjust, fontface = "bold",
           family = figure_font, size = figure_sizes[["key"]] / ggplot2::.pt,
           colour = colour, parse = parse)
}

ft_spanner <- function(xmin, xmax, y) {
  annotate("segment", x = xmin, xend = xmax, y = y, yend = y,
           colour = ft_spanner_col, linewidth = ft_rule_thin)
}

ft_header_marker <- function(marker_x, text_x, y, label, shape, colour,
                             fill = "white", size = 2.3, stroke = 0.55, hjust = 0) {
  list(
    annotate("point", x = marker_x, y = y, shape = shape, colour = colour,
             fill = fill, size = size, stroke = stroke),
    ft_header(text_x, y, label, hjust = hjust)
  )
}

ft_table_panel <- function(layout, zebra_bands = NULL, highlight_bands = NULL, dividers = NULL,
                           plot_margin = margin(2, 0, 1.5, 1.5, unit = "mm")) {
  ft_panel(layout, zebra_bands = zebra_bands, highlight_bands = highlight_bands,
           dividers = dividers, plot_margin = plot_margin) +
    scale_x_continuous(limits = c(0, 1), expand = c(0, 0), breaks = NULL) +
    theme(axis.line.x = element_blank(), axis.ticks.x = element_blank())
}

ft_plot_panel <- function(layout, x_scale, ref_x = NULL,
                          zebra_bands = NULL, highlight_bands = NULL, dividers = NULL,
                          plot_margin = margin(2, 2, 1.5, 0, unit = "mm")) {
  p <- ft_panel(layout, zebra_bands = zebra_bands, highlight_bands = highlight_bands,
                dividers = dividers, plot_margin = plot_margin) +
    x_scale +
    theme(
      axis.line.x = element_blank(),
      axis.ticks.x = element_line(linewidth = 0.35, colour = figure_ink),
      axis.ticks.length = grid::unit(1.4, "mm")
    )
  if (!is.null(ref_x)) {
    for (rx in ref_x) {
      p <- p + annotate("segment", x = rx, xend = rx, y = layout$y_bot, yend = layout$y_mid,
                        colour = ft_ref_col, linewidth = 0.32, linetype = "dashed")
    }
  }
  p
}

ft_legend_strip <- function(items, ncol = NULL, row_spacing = 1) {
  # items: tibble(label, x, y, shape, colour, fill, linetype, size, stroke)
  if (!"fill" %in% names(items)) items$fill <- items$colour
  if (!"size" %in% names(items)) items$size <- 2.4
  if (!"stroke" %in% names(items)) items$stroke <- 0.5
  if (!"linetype" %in% names(items)) items$linetype <- NA_character_
  if (!"x_text" %in% names(items)) items$x_text <- items$x + 0.024
  y_rng <- range(items$y)
  p <- ggplot() +
    scale_x_continuous(limits = c(0, 1), expand = c(0, 0), breaks = NULL) +
    scale_y_continuous(limits = c(y_rng[1] - 0.6, y_rng[2] + 0.6), expand = c(0, 0), breaks = NULL) +
    labs(x = NULL, y = NULL) +
    figure_theme() +
    theme(
      axis.line = element_blank(),
      axis.ticks = element_blank(),
      plot.margin = margin(0.5, 2, 1, 1.5, unit = "mm")
    )
  for (i in seq_len(nrow(items))) {
    it <- items[i, ]
    if (!is.na(it$linetype) && nzchar(it$linetype)) {
      p <- p + annotate("segment", x = it$x - 0.015, xend = it$x + 0.015, y = it$y, yend = it$y,
                        colour = it$colour, linewidth = 0.7, linetype = it$linetype)
    }
    if (!is.na(it$shape)) {
      p <- p + annotate("point", x = it$x, y = it$y, shape = it$shape, colour = it$colour,
                        fill = it$fill, size = it$size, stroke = it$stroke)
    }
    p <- p + annotate("text", x = it$x_text, y = it$y, label = it$label, hjust = 0,
                      family = figure_font, size = figure_sizes[["key"]] / ggplot2::.pt,
                      colour = figure_ink)
  }
  p
}

ft_save <- function(panels, widths, path, height_mm = 100,
                    bottom_strip = NULL, bottom_height = 0.08,
                    width_mm = figure_width_mm) {
  panels <- lapply(panels, figure_standardize_plot)
  if (requireNamespace("cowplot", quietly = TRUE)) {
    old_device <- cowplot::set_null_device("png")
    on.exit(cowplot::set_null_device(old_device))
    combined <- cowplot::plot_grid(plotlist = panels, nrow = 1, align = "h",
                                   axis = "tb", rel_widths = widths)
    if (!is.null(bottom_strip)) {
      bottom_strip <- figure_standardize_plot(bottom_strip)
      combined <- cowplot::plot_grid(combined, bottom_strip, ncol = 1,
                                     rel_heights = c(1 - bottom_height, bottom_height))
    }
    if (abs(width_mm - figure_width_mm) > 1e-6) {
      dest <- paste0(sub("\\.png$", "", path), ".png")
      dir.create(dirname(dest), recursive = TRUE, showWarnings = FALSE)
      ggsave(dest, combined, device = grDevices::png, width = width_mm,
             height = height_mm, units = "mm", dpi = 300, bg = "white", limitsize = FALSE)
      return(invisible(dest))
    }
  } else {
    combined <- patchwork::wrap_plots(panels, nrow = 1, widths = widths)
    if (!is.null(bottom_strip)) {
      bottom_strip <- figure_standardize_plot(bottom_strip)
      combined <- patchwork::wrap_plots(combined, bottom_strip, ncol = 1,
                                        heights = c(1 - bottom_height, bottom_height))
    }
    dest <- paste0(sub("\\.png$", "", path), ".png")
    dir.create(dirname(dest), recursive = TRUE, showWarnings = FALSE)
    ggsave(dest, combined, device = grDevices::png, width = width_mm,
           height = height_mm, units = "mm", dpi = 300, bg = "white", limitsize = FALSE)
    return(invisible(dest))
  }
  save_figure_r(combined, path, width_mm = width_mm, height_mm = height_mm)
}

ft_num <- function(x, digits = 2) sub("^-", "−", sprintf("%.*f", digits, x))

ft_big <- function(x, digits = 0) {
  vapply(x, function(v) {
    if (is.na(v)) return("—")
    s <- trimws(formatC(v, format = "f", digits = digits, big.mark = " "))
    sub("^-", "−", s)
  }, character(1))
}
