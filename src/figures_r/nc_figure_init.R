# ==============================================================================
# Nature Communications Shared Figure Init Script
# Centralizes packages, workspace paths, colorblind-safe mineral palette,
# editorial typography, bottom/inside legend helpers, declarative asymmetric
# patchwork::area() + patchwork::free() mosaic assembly, and physical-mm
# clipping & text-collision QA audit.
# ==============================================================================

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(readr)
  library(scales)
  library(patchwork)
  library(jsonlite)
})

nc_init_loaded <- TRUE

# --- Canonical workspace paths ------------------------------------------------
nc_root <- normalizePath(getwd())
nc_paths <- list(
  root    = nc_root,
  out     = file.path(nc_root, "figures/nc_plan_a"),
  nc      = file.path(nc_root, "results/nc_upgrades"),
  fus     = file.path(nc_root, "results/fusion"),
  exp     = file.path(nc_root, "results/expansion"),
  tab     = file.path(nc_root, "data/tables"),
  s3      = file.path(nc_root, "data/demography_contact"),
  map     = file.path(nc_root, "data/maps/china_standard_map"),
  res_tab = file.path(nc_root, "results/nc_tables"),
  surv    = file.path(nc_root, "data/surveillance/unified")
)

nc_read <- function(dir_key, filename) {
  readr::read_csv(file.path(nc_paths[[dir_key]], filename), show_col_types = FALSE)
}

nc_read_json <- function(dir_key, filename) {
  jsonlite::fromJSON(file.path(nc_paths[[dir_key]], filename))
}

# --- Typography & Colorblind-Safe Mineral Palette -----------------------------
nc_font     <- "Arial"
nc_width_mm <- 236
nc_sizes    <- c(title = 8.4, tick = 7.4, key = 7.4, annot = 6.6, tag = 10.6)

nc_pal <- c(
  ink       = "#1C252C",
  slate     = "#5A6570",
  muted     = "#8D99A4",
  blue      = "#246B96",
  navy      = "#133C55",
  sky       = "#7FA5C3",
  orange    = "#C44E3A",
  amber     = "#B58122",
  green     = "#2E6F52",
  teal      = "#2A8277",
  purple    = "#76549A",
  rose      = "#AE4B7E",
  tint_blue = "#EBF2F7",
  tint_red  = "#FCEEEB",
  tint_grn  = "#EDF6F1",
  tint_warm = "#FDF6E8",
  rule      = "#C4CDD4",
  grid_soft = "#E1E7EC"
)

# --- Cross-Figure Semantic Color Registry (Identical Metric = Identical Color) -
nc_sem <- c(
  true_inf      = "#1F6391",
  nb2_fit       = "#B8731A",
  obs_pts       = "#1C252C",
  notif_bar     = "#8D99A4",
  est_static    = "#C84B31",
  est_fppv      = "#9C6B1E",
  est_euler     = "#76549A",
  est_lagr_kn   = "#1B7F6E",
  est_lagr_bl   = "#1B4F72",
  est_lagr_ms   = "#4E8A3C",
  kit_serion    = "#2C3E6B",
  kit_euroimmun = "#D96B27",
  kit_domestic  = "#2A8277",
  age_5_9       = "#D1495B",
  age_10_17     = "#2E6F52",
  age_18_39     = "#6A51A3",
  ch_recent     = "#B23A48",
  ch_residual   = "#D49A35",
  ch_boost      = "#5A9BD5",
  ch_bg         = "#BAC4CC"
)

# --- Core Editorial Theme & Legend Helpers ------------------------------------
nc_theme <- function(base_size = nc_sizes[["title"]]) {
  theme_classic(base_size = base_size, base_family = nc_font) +
    theme(
      text              = element_text(family = nc_font, colour = nc_pal[["ink"]]),
      axis.title        = element_text(size = nc_sizes[["title"]], colour = nc_pal[["ink"]], lineheight = 1.04),
      axis.title.x      = element_text(margin = margin(t = 2.4)),
      axis.title.y      = element_text(margin = margin(r = 2.4)),
      axis.text         = element_text(size = nc_sizes[["tick"]], colour = nc_pal[["ink"]], lineheight = 0.94),
      legend.title      = element_text(size = nc_sizes[["key"]], face = "bold", colour = nc_pal[["ink"]]),
      legend.text       = element_text(size = nc_sizes[["key"]], colour = nc_pal[["ink"]], lineheight = 1.00),
      strip.background  = element_rect(fill = "#F2F5F7", colour = NA),
      strip.text        = element_text(size = nc_sizes[["key"]], face = "bold", colour = nc_pal[["ink"]],
                                       margin = margin(1.6, 2.4, 1.6, 2.4)),
      plot.title        = element_blank(),
      plot.subtitle     = element_blank(),
      plot.caption      = element_blank(),
      axis.line         = element_line(linewidth = 0.36, colour = nc_pal[["ink"]]),
      axis.ticks        = element_line(linewidth = 0.34, colour = nc_pal[["ink"]]),
      axis.ticks.length = grid::unit(0.95, "mm"),
      panel.grid        = element_blank(),
      legend.background = element_blank(),
      legend.key        = element_blank(),
      legend.key.size   = grid::unit(2.5, "mm"),
      plot.tag          = element_text(family = nc_font, size = nc_sizes[["tag"]], face = "bold",
                                       colour = "#000000", hjust = 0, vjust = 1),
      plot.tag.position = "topleft",
      plot.margin       = margin(2.4, 3.2, 2.0, 2.4, unit = "mm")
    )
}

nc_bot_leg <- function(key_w = 2.8, txt_sz = nc_sizes[["tick"]], title_sz = nc_sizes[["tick"]], sp_x = 0.75, box = "horizontal") {
  theme(
    legend.position      = "bottom",
    legend.box           = box,
    legend.margin        = margin(t = 0.4, b = 0),
    legend.key.size      = grid::unit(2.4, "mm"),
    legend.key.width     = grid::unit(key_w, "mm"),
    legend.key.spacing.x = grid::unit(sp_x, "mm"),
    legend.title         = element_text(size = title_sz, face = "bold", colour = nc_pal[["ink"]]),
    legend.text          = element_text(size = txt_sz, colour = nc_pal[["ink"]])
  )
}

nc_bot_bar <- function(bar_w = 22.0, bar_h = 2.0, txt_sz = nc_sizes[["tick"]], title_sz = nc_sizes[["tick"]]) {
  # ggplot2 guide_colorbar defaults barwidth to 5 * legend.key.width
  theme(
    legend.position   = "bottom",
    legend.margin     = margin(t = 0.4, b = 0),
    legend.key.width  = grid::unit(bar_w / 5, "mm"),
    legend.key.height = grid::unit(bar_h, "mm"),
    legend.title      = element_text(size = title_sz, face = "bold", colour = nc_pal[["ink"]]),
    legend.text       = element_text(size = txt_sz, colour = nc_pal[["ink"]])
  )
}

nc_inside_legend <- function(x = 0.03, y = 0.97, just = c(0, 1), bg_alpha = 0.80) {
  theme(
    legend.position        = "inside",
    legend.position.inside = c(x, y),
    legend.justification   = just,
    legend.background      = element_rect(fill = scales::alpha("#FFFFFF", bg_alpha), colour = NA),
    legend.margin          = margin(0.8, 1.4, 0.8, 1.4, unit = "mm"),
    legend.key.size        = grid::unit(2.4, "mm"),
    legend.key.height      = grid::unit(2.2, "mm"),
    legend.key.width       = grid::unit(3.0, "mm"),
    legend.spacing.y       = grid::unit(0.2, "mm"),
    legend.key.spacing.y   = grid::unit(0.2, "mm"),
    legend.key.spacing.x   = grid::unit(0.8, "mm")
  )
}

# --- Formatting, Contrast & Declarative Mosaic Helpers ------------------------
nc_num <- function(x, digits = 2) {
  sub("^-", "\u2212", sprintf("%.*f", digits, x))
}

nc_signed <- function(x, digits = 0, suffix = "%") {
  ifelse(
    x >= 0,
    paste0("+", sprintf("%.*f", digits, x), suffix),
    paste0(nc_num(x, digits), suffix)
  )
}

nc_contrast_ink <- function(hex_vec, dark_ink = nc_pal[["ink"]]) {
  rgb_mat <- grDevices::col2rgb(hex_vec) / 255
  rgb_lin <- ifelse(rgb_mat <= 0.04045, rgb_mat / 12.92, ((rgb_mat + 0.055) / 1.055)^2.4)
  lum     <- as.vector(c(0.2126, 0.7152, 0.0722) %*% rgb_lin)
  ink_rgb <- grDevices::col2rgb(dark_ink) / 255
  ink_lin <- ifelse(ink_rgb <= 0.04045, ink_rgb / 12.92, ((ink_rgb + 0.055) / 1.055)^2.4)
  ink_lum <- as.numeric(c(0.2126, 0.7152, 0.0722) %*% ink_lin)
  ifelse(1.05 / (lum + 0.05) > (lum + 0.05) / (ink_lum + 0.05), "white", dark_ink)
}

nc_tag_panel <- function(p, tag_letter) {
  if (inherits(p, "patchwork")) {
    p[[1]] <- nc_tag_panel(p[[1]], tag_letter)
    p
  } else {
    p +
      labs(tag = tag_letter) +
      theme(
        plot.tag = element_text(
          family = nc_font, face = "bold", size = nc_sizes[["tag"]],
          colour = "#000000", hjust = 0, vjust = 1, margin = margin(0, 1.5, 0, 0)
        ),
        plot.tag.position = "topleft"
      )
  }
}

nc_mosaic <- function(panels, design, heights = NULL, widths = NULL, free_types = "label") {
  tags <- names(panels)
  if (is.null(tags)) tags <- letters[seq_along(panels)]
  if (length(free_types) == 1L) free_types <- rep(free_types, length(panels))
  wrapped <- Map(function(p, tg, ft) {
    tagged <- nc_tag_panel(p, tg)
    if (identical(ft, "none")) tagged else patchwork::free(tagged, type = ft)
  }, panels, tags, free_types)
  Reduce(`+`, wrapped) + plot_layout(design = design, heights = heights, widths = widths)
}

# --- Physical-Millimeter Text Geometry Audit & Dual-Format Exporter -----------
nc_audit_text_bounds <- function(plot_obj, width_mm, height_mm, stem) {
  tmp <- tempfile(fileext = ".png")
  grDevices::png(tmp, width = width_mm, height = height_mm, units = "mm", res = 300, bg = "white")
  on.exit({ grDevices::dev.off(); unlink(tmp) })
  grid::grid.newpage()
  g <- if (inherits(plot_obj, "grob")) {
    plot_obj
  } else if (inherits(plot_obj, "patchwork")) {
    patchwork::patchworkGrob(plot_obj)
  } else {
    ggplotGrob(plot_obj)
  }
  grid::grid.draw(g)
  grid::grid.force()
  listing <- grid::grid.ls(print = FALSE, viewports = TRUE, grobs = TRUE)
  n_text <- 0L
  n_oob  <- 0L
  oob_labels <- character(0)
  boxes <- list()

  for (i in seq_along(listing$name)) {
    if (listing$type[i] != "grobListing") next
    addr <- paste(c(listing$gPath[i], listing$name[i]), collapse = "::")
    gr   <- tryCatch(grid::grid.get(addr), error = function(e) NULL)
    if (is.null(gr) || !inherits(gr, "text") || !length(gr$label)) next
    grid::upViewport(0)
    parts <- strsplit(listing$vpPath[i], "::", fixed = TRUE)[[1]]
    if (length(parts) > 1L) {
      ok_vp <- tryCatch(
        { grid::downViewport(do.call(grid::vpPath, as.list(parts[-1])), strict = TRUE); TRUE },
        error = function(e) FALSE
      )
      if (!ok_vp) next
    }
    vp_cur     <- grid::current.viewport()
    vp_clipped <- isTRUE(vp_cur$clip) || identical(as.character(vp_cur$clip), "on") ||
                  identical(as.character(vp_cur$clip), "TRUE")
    vp_lim <- NULL
    if (vp_clipped) {
      bl <- grid::deviceLoc(grid::unit(0, "npc"), grid::unit(0, "npc"), valueOnly = TRUE)
      tr <- grid::deviceLoc(grid::unit(1, "npc"), grid::unit(1, "npc"), valueOnly = TRUE)
      vp_lim <- c(bl$x * 25.4, tr$x * 25.4, bl$y * 25.4, tr$y * 25.4)
    }
    lbl_vec <- if (is.call(gr$label) || is.name(gr$label)) as.expression(gr$label) else gr$label
    for (j in seq_along(lbl_vec)) {
      lbl <- tryCatch(paste(as.character(lbl_vec[j]), collapse = ""), error = function(e) "expr")
      if (!nzchar(trimws(lbl))) next
      n_text <- n_text + 1L
      single <- gr
      single$label <- lbl_vec[j]
      single$x <- gr$x[(j - 1L) %% length(gr$x) + 1L]
      single$y <- gr$y[(j - 1L) %% length(gr$y) + 1L]
      rot <- if (is.null(gr$rot)) 0 else gr$rot[(j - 1L) %% length(gr$rot) + 1L]
      single$rot <- 0
      w   <- grid::convertWidth(grid::grobWidth(single), "mm", valueOnly = TRUE)
      h   <- grid::convertHeight(grid::grobHeight(single), "mm", valueOnly = TRUE)
      loc <- grid::deviceLoc(single$x, single$y, valueOnly = TRUE)
      cx  <- loc$x * 25.4
      cy  <- loc$y * 25.4
      hj  <- if (!is.null(single$hjust)) single$hjust[(j - 1L) %% length(single$hjust) + 1L] else 0.5
      vj  <- if (!is.null(single$vjust)) single$vjust[(j - 1L) %% length(single$vjust) + 1L] else 0.5
      if (is.na(hj)) hj <- 0.5
      if (is.na(vj)) vj <- 0.5
      th <- rot * pi / 180
      dx <- c(-hj * w, (1 - hj) * w, (1 - hj) * w, -hj * w)
      dy <- c(-vj * h, -vj * h, (1 - vj) * h, (1 - vj) * h)
      xx <- cx + dx * cos(th) - dy * sin(th)
      yy <- cy + dx * sin(th) + dy * cos(th)
      b_xmin <- min(xx); b_xmax <- max(xx); b_ymin <- min(yy); b_ymax <- max(yy)
      is_clip <- (b_xmin < -0.6 || b_xmax > width_mm + 0.6 || b_ymin < -0.6 || b_ymax > height_mm + 0.6)
      if (!is_clip && !is.null(vp_lim)) {
        if (b_xmin < vp_lim[1] - 0.6 || b_xmax > vp_lim[2] + 0.6 ||
            b_ymin < vp_lim[3] - 0.6 || b_ymax > vp_lim[4] + 0.6) {
          is_clip <- TRUE
        }
      }
      if (is_clip) {
        n_oob <- n_oob + 1L
        oob_labels <- c(
          oob_labels,
          sprintf("CLIP:%s [x:%.1f..%.1f, y:%.1f..%.1f]",
                  substr(gsub("\n", " ", lbl), 1, 24), b_xmin, b_xmax, b_ymin, b_ymax)
        )
      }
      sx <- 0.04 * (b_xmax - b_xmin)
      sy <- 0.14 * (b_ymax - b_ymin)
      boxes[[length(boxes) + 1L]] <- list(
        lbl = substr(gsub("\n", " ", lbl), 1, 20),
        xmin = b_xmin + sx, xmax = b_xmax - sx,
        ymin = b_ymin + sy, ymax = b_ymax - sy
      )
    }
  }

  n_col <- 0L
  col_labels <- character(0)
  if (length(boxes) >= 2L) {
    for (a in seq_len(length(boxes) - 1L)) {
      ba <- boxes[[a]]
      for (b in (a + 1L):length(boxes)) {
        bb <- boxes[[b]]
        ox <- min(ba$xmax, bb$xmax) - max(ba$xmin, bb$xmin)
        oy <- min(ba$ymax, bb$ymax) - max(ba$ymin, bb$ymin)
        if (ox > 0.45 && oy > 0.45) {
          n_col <- n_col + 1L
          if (length(col_labels) < 8L) {
            col_labels <- c(col_labels, sprintf("OVERLAP('%s' vs '%s')", ba$lbl, bb$lbl))
          }
        }
      }
    }
  }

  tot_issues <- n_oob + n_col
  all_issues <- c(oob_labels, col_labels)
  tibble::tibble(
    figure          = stem,
    width_mm        = width_mm,
    height_mm       = height_mm,
    n_text_grobs    = n_text,
    n_out_of_bounds = tot_issues,
    oob_detail      = if (tot_issues > 0L) paste(all_issues, collapse = "; ") else "PASS (0 clipped, 0 overlaps)"
  )
}

nc_save_figure <- function(plot_obj, stem, out_dir = nc_paths$out,
                           width_mm = nc_width_mm, height_mm = 132, dpi = 450) {
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  ggsave(file.path(out_dir, paste0(stem, ".pdf")), plot = plot_obj,
         width = width_mm, height = height_mm, units = "mm", device = cairo_pdf, limitsize = FALSE)
  ggsave(file.path(out_dir, paste0(stem, ".png")), plot = plot_obj,
         width = width_mm, height = height_mm, units = "mm", dpi = dpi, bg = "white", limitsize = FALSE)
  qa <- nc_audit_text_bounds(plot_obj, width_mm, height_mm, stem)
  cat(sprintf("[NC-Fig] %s (%d x %d mm, %d text grobs) -> %s\n",
              stem, width_mm, height_mm, qa$n_text_grobs, qa$oob_detail))
  invisible(qa)
}
