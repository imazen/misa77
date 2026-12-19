use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use serde::Deserialize;

#[derive(Deserialize)]
struct ParetoFile {
    date: String,
    git_hash: String,
    rustc: String,
    testbed: Testbed,
    points: Vec<Point>,
}

#[derive(Deserialize)]
struct Testbed {
    cpu_model: String,
}

#[derive(Deserialize, Clone)]
struct Point {
    wl: String,
    codec: String,
    safety: String,
    simd: String,
    level: String,
    ratio: f64,
    #[serde(default)]
    enc_alloc: Option<String>,
    #[serde(default)]
    enc_mb_s: Option<f64>,
    #[serde(default)]
    dec_alloc: Option<String>,
    #[serde(default)]
    dec_mb_s: Option<f64>,
}

fn safety_color(safety: &str) -> &'static str {
    match safety {
        "forbid-unsafe" => "#059669", // Emerald: #![forbid(unsafe_code)] Rust
        "unsafe-rust" => "#D97706",   // Amber: unsafe Rust pointers (checked-decode)
        "unsafe-asm" => "#9333EA",    // Violet: opt-in Rust __asm-commands (Entropy decode)
        "c" => "#2563EB",             // Blue: C (libzstd 1.6.0)
        "cpp-asm" => "#DC2626",       // Crimson: Upstream C++ + AVX2 asm (libmisa77.a)
        _ => "#64748B",
    }
}

fn safety_label(safety: &str) -> &'static str {
    match safety {
        "forbid-unsafe" => "Rust forbid-unsafe (#![forbid(unsafe_code)])",
        "unsafe-rust" => "Rust unsafe-rust (lz4_flex unchecked ptrs)",
        "unsafe-asm" => "Rust unsafe-asm (misa77 opt-in __asm-commands)",
        "c" => "C (zstd / libzstd 1.6.0)",
        "cpp-asm" => "C++ / AVX2 asm (upstream libmisa77.a)",
        _ => "Other",
    }
}

fn xml_esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn svg_header(w: usize, h: usize, title: &str, subtitle: &str) -> String {
    let mut s = String::with_capacity(24_576);
    let _ = writeln!(
        s,
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{t}">
<defs>
  <style>
    .bg {{ fill: #ffffff; }}
    .panel {{ fill: #f8fafc; stroke: #cbd5e1; stroke-width: 1; }}
    .grid {{ stroke: #e2e8f0; stroke-width: 1; }}
    .axis {{ stroke: #64748b; stroke-width: 1.25; }}
    .title {{ font: 700 18px system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif; fill: #0f172a; }}
    .subtitle {{ font: 400 12.2px system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif; fill: #475569; }}
    .panel-title {{ font: 700 13.5px system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif; fill: #0f172a; }}
    .panel-sub {{ font: 600 11px system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif; fill: #475569; }}
    .tick {{ font: 400 11px system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif; fill: #475569; font-variant-numeric: tabular-nums; }}
    .ax-lbl {{ font: 600 11.5px system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif; fill: #334155; }}
    .pt-lbl {{ font: 600 10.5px system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif; font-variant-numeric: tabular-nums; }}
    .quad-lbl {{ font: 600 10px system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif; fill: #64748b; }}
    .callout {{ font: 600 10.5px system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif; }}
    .bar-lbl {{ font: 500 11.2px system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif; fill: #1e293b; }}
    .bar-val {{ font: 700 10.8px system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif; fill: #0f172a; font-variant-numeric: tabular-nums; }}
    .bar-meta {{ font: 400 10px system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif; fill: #64748b; font-variant-numeric: tabular-nums; }}
    .legend {{ font: 500 11.2px system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif; fill: #1e293b; }}
    .footer {{ font: 400 10.5px system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif; fill: #64748b; }}
  </style>
</defs>
<rect class="bg" width="{w}" height="{h}" rx="10"/>
<text class="title" x="24" y="30">{t}</text>
<text class="subtitle" x="24" y="49">{sub}</text>"##,
        t = xml_esc(title),
        sub = xml_esc(subtitle)
    );
    s
}

fn draw_safety_legend(s: &mut String, y: f64, include_unsafe_asm: bool, include_cpp: bool) {
    let mut items: Vec<&str> = vec!["forbid-unsafe"];
    if include_unsafe_asm {
        items.push("unsafe-asm");
    }
    items.push("unsafe-rust");
    items.push("c");
    if include_cpp {
        items.push("cpp-asm");
    }
    let mut x = 24.0;
    for key in items {
        let color = safety_color(key);
        let text = match key {
            "forbid-unsafe" => "forbid-unsafe (Rust safe)",
            "unsafe-asm" => "unsafe-asm (misa77 opt-in)",
            "unsafe-rust" => "unsafe-rust (lz4_flex ptrs)",
            "c" => "C (zstd 1.6)",
            "cpp-asm" => "C++/asm (libmisa77)",
            _ => key,
        };
        let _ = writeln!(
            s,
            r#"<rect x="{x:.1}" y="{:.1}" width="11" height="11" rx="2.5" fill="{color}"/>"#,
            y - 9.5
        );
        let _ = writeln!(
            s,
            r#"<text class="legend" x="{:.1}" y="{y:.1}">{}</text>"#,
            x + 16.0,
            xml_esc(text)
        );
        x += 24.0 + (text.len() as f64) * 6.5;
    }
}

fn draw_marker(s: &mut String, cx: f64, cy: f64, codec: &str, safety: &str, on_front: bool) {
    let color = safety_color(safety);
    let opacity = if on_front { "1.0" } else { "0.55" };
    let scale = if on_front { 1.0 } else { 0.80 };
    match (codec, safety) {
        ("misa77", "forbid-unsafe") => {
            let r = 5.4 * scale;
            let _ = writeln!(
                s,
                r##"<circle cx="{cx:.1}" cy="{cy:.1}" r="{r:.1}" fill="{color}" fill-opacity="{opacity}" stroke="#ffffff" stroke-width="1.5"/>"##
            );
        }
        ("misa77", "unsafe-asm") => {
            let dy_top = 6.6 * scale;
            let dx = 6.0 * scale;
            let dy_bot = 4.8 * scale;
            let _ = writeln!(
                s,
                r##"<polygon points="{cx:.1},{:.1} {:.1},{:.1} {:.1},{:.1}" fill="{color}" fill-opacity="{opacity}" stroke="#ffffff" stroke-width="1.3"/>"##,
                cy - dy_top,
                cx - dx,
                cy + dy_bot,
                cx + dx,
                cy + dy_bot
            );
        }
        ("misa77-cpp", _) => {
            let r = 4.6 * scale;
            let _ = writeln!(
                s,
                r##"<circle cx="{cx:.1}" cy="{cy:.1}" r="{r:.1}" fill="#ffffff" stroke="{color}" stroke-opacity="{opacity}" stroke-width="2.1"/>"##
            );
        }
        ("lz4_flex", "forbid-unsafe") => {
            let r = 6.2 * scale;
            let _ = writeln!(
                s,
                r##"<polygon points="{cx:.1},{:.1} {:.1},{cy:.1} {cx:.1},{:.1} {:.1},{cy:.1}" fill="{color}" fill-opacity="{opacity}" stroke="#ffffff" stroke-width="1.4"/>"##,
                cy - r,
                cx + r,
                cy + r,
                cx - r
            );
        }
        ("lz4_flex", _) => {
            let r = 5.8 * scale;
            let _ = writeln!(
                s,
                r##"<polygon points="{cx:.1},{:.1} {:.1},{cy:.1} {cx:.1},{:.1} {:.1},{cy:.1}" fill="#ffffff" stroke="{color}" stroke-opacity="{opacity}" stroke-width="2.2"/>"##,
                cy - r,
                cx + r,
                cy + r,
                cx - r
            );
        }
        ("zstd", _) => {
            let sz = 9.0 * scale;
            let h = sz * 0.5;
            let _ = writeln!(
                s,
                r##"<rect x="{:.1}" y="{:.1}" width="{sz:.1}" height="{sz:.1}" rx="1.5" fill="{color}" fill-opacity="{opacity}" stroke="#ffffff" stroke-width="1.4"/>"##,
                cx - h,
                cy - h
            );
        }
        _ => {
            let _ = writeln!(
                s,
                r#"<circle cx="{cx:.1}" cy="{cy:.1}" r="4" fill="{color}"/>"#
            );
        }
    }
}

fn find_primary<'a>(
    pts: &'a [Point],
    wl: &str,
    codec: &str,
    safety: &str,
    simd: &str,
    level: &str,
) -> Option<&'a Point> {
    pts.iter().find(|p| {
        p.wl == wl
            && p.codec == codec
            && p.safety == safety
            && p.simd == simd
            && p.level == level
            && !(codec == "misa77"
                && (p.enc_alloc.as_deref() == Some("oneshot")
                    || p.dec_alloc.as_deref() == Some("oneshot")))
    })
}

fn find_oneshot<'a>(
    pts: &'a [Point],
    wl: &str,
    codec: &str,
    safety: &str,
    simd: &str,
    level: &str,
) -> Option<&'a Point> {
    pts.iter().find(|p| {
        p.wl == wl
            && p.codec == codec
            && p.safety == safety
            && p.simd == simd
            && p.level == level
            && (p.enc_alloc.as_deref() == Some("oneshot")
                || p.dec_alloc.as_deref() == Some("oneshot"))
    })
}

fn short_level(lvl: &str) -> &str {
    match lvl {
        "Heavy" => "H",
        "block" => "lz4",
        other => other,
    }
}

/// Compute non-dominated Pareto front: minimize `ratio`, maximize `speed`.
fn compute_pareto<'a>(items: &[(f64, f64, &'a Point)]) -> Vec<(f64, f64, &'a Point)> {
    let mut sorted = items.to_vec();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));
    let mut front = Vec::new();
    let mut best_speed = f64::NEG_INFINITY;
    for item in sorted {
        if item.1 > best_speed {
            best_speed = item.1;
            front.push(item);
        }
    }
    front
}

fn is_on_front(front: &[(f64, f64, &Point)], p: &Point) -> bool {
    front.iter().any(|(_, _, fp)| {
        fp.codec == p.codec && fp.safety == p.safety && fp.simd == p.simd && fp.level == p.level
    })
}

// ============================================================================
// Chart 1: Linked-Axis 2x2 Pareto Trade-off (Decode x Size ABOVE Encode x Size)
// ============================================================================

fn render_pareto_tradeoff(data: &ParetoFile) -> String {
    let (w, h) = (1160usize, 718usize);
    let mut s = svg_header(
        w,
        h,
        "The misa77 Trade-off: Decode × Size Pareto Front (Top) vs Encode × Size Cost (Bottom)",
        "Shared X-axis (Compressed Size %, smaller ← better) · Solid markers = on safe+C Pareto front · Shapes: ● misa77  ▲ misa77 asm  ○ C++ libmisa77  ◆ lz4_flex  ■ zstd",
    );
    draw_safety_legend(&mut s, 72.0, true, true);

    struct ColSpec {
        wl: &'static str,
        title: &'static str,
        x0: f64,
        pw: f64,
        xmin: f64,
        xmax: f64,
        x_ticks: &'static [f64],
        dec_ymax: f64,
        dec_ticks: &'static [f64],
        hero_lvls: &'static [&'static str],
        dec_zone: (f64, f64),
        dec_sub: &'static str,
        enc_sub: &'static str,
    }

    let cols = [
        ColSpec {
            wl: "silesia",
            title: "Silesia Corpus (4 × 512 KiB = 2.0 MiB)",
            x0: 74.0,
            pw: 482.0,
            xmin: 29.5,
            xmax: 53.0,
            x_ticks: &[30.0, 35.0, 40.0, 45.0, 50.0],
            dec_ymax: 21.0,
            dec_ticks: &[0.0, 5.0, 10.0, 15.0, 20.0],
            hero_lvls: &["L13", "L6", "L5", "L3"],
            dec_zone: (32.48, 45.88),
            dec_sub: "▲ Decode × Size: misa77 owns 32–46% frontier (4.6–14.8 GB/s safe)",
            enc_sub: "▼ Encode × Size (same axis): zstd + lz4_flex own frontier (misa77 below)",
        },
        ColSpec {
            wl: "image_planes",
            title: "Real Image Planes (16 packets = 6.14 MB)",
            x0: 648.0,
            pw: 482.0,
            xmin: 10.8,
            xmax: 29.2,
            x_ticks: &[12.0, 16.0, 20.0, 24.0, 28.0],
            dec_ymax: 24.0,
            dec_ticks: &[0.0, 6.0, 12.0, 18.0, 24.0],
            hero_lvls: &["L13", "L6", "L5"],
            dec_zone: (12.79, 21.96),
            dec_sub: "▲ Decode × Size: misa77 owns 13–22% frontier (7.5–16.2 GB/s safe)",
            enc_sub: "▼ Encode × Size (same axis): zstd + lz4_flex own 100% of frontier",
        },
    ];

    let top_y0 = 124.0;
    let top_ph = 236.0;
    let bot_y0 = 402.0;
    let bot_ph = 236.0;

    let enc_ymin_log = 2.2_f64.log10();
    let enc_ymax_log = 3600.0_f64.log10();
    let enc_ticks = [3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0];

    let misa_lvls = [
        "L13", "L12", "L11", "L6", "L5", "Heavy", "L4", "L3", "L2", "L1",
    ];
    let zstd_lvls = ["L19", "L12", "L6", "L3", "L1", "L-1", "L-3"];

    for col in &cols {
        let sx = |ratio_pct: f64| col.x0 + (ratio_pct - col.xmin) / (col.xmax - col.xmin) * col.pw;
        let sy_dec = |gb_s: f64| top_y0 + top_ph - (gb_s / col.dec_ymax) * top_ph;
        let sy_enc = |mb_s: f64| {
            let lv = mb_s.max(2.2).log10();
            bot_y0 + bot_ph - (lv - enc_ymin_log) / (enc_ymax_log - enc_ymin_log) * bot_ph
        };

        // Column header
        let _ = writeln!(
            s,
            r#"<text class="panel-title" x="{:.1}" y="{:.1}">{}</text>"#,
            col.x0,
            top_y0 - 25.0,
            xml_esc(col.title)
        );
        let _ = writeln!(
            s,
            r##"<text class="panel-sub" x="{:.1}" y="{:.1}" fill="#047857">{}</text>"##,
            col.x0,
            top_y0 - 6.0,
            xml_esc(col.dec_sub)
        );
        let _ = writeln!(
            s,
            r##"<text class="panel-sub" x="{:.1}" y="{:.1}" fill="#1d4ed8">{}</text>"##,
            col.x0,
            bot_y0 - 7.0,
            xml_esc(col.enc_sub)
        );

        // Panel backgrounds
        let _ = writeln!(
            s,
            r#"<rect class="panel" x="{:.1}" y="{top_y0:.1}" width="{:.1}" height="{top_ph:.1}" rx="6"/>"#,
            col.x0, col.pw
        );
        let _ = writeln!(
            s,
            r#"<rect class="panel" x="{:.1}" y="{bot_y0:.1}" width="{:.1}" height="{bot_ph:.1}" rx="6"/>"#,
            col.x0, col.pw
        );

        // Subtle emerald band highlighting misa77's decode Pareto zone on TOP panel
        let zx1 = sx(col.dec_zone.0);
        let zx2 = sx(col.dec_zone.1);
        let _ = writeln!(
            s,
            r##"<rect x="{zx1:.1}" y="{:.1}" width="{:.1}" height="{:.1}" fill="#10b981" fill-opacity="0.07"/>"##,
            top_y0 + 1.0,
            zx2 - zx1,
            top_ph - 2.0
        );

        // Shared X gridlines spanning both panels
        for &xt in col.x_ticks {
            let x = sx(xt);
            let _ = writeln!(
                s,
                r#"<line class="grid" x1="{x:.1}" y1="{top_y0:.1}" x2="{x:.1}" y2="{:.1}"/>"#,
                top_y0 + top_ph
            );
            let _ = writeln!(
                s,
                r#"<line class="grid" x1="{x:.1}" y1="{bot_y0:.1}" x2="{x:.1}" y2="{:.1}"/>"#,
                bot_y0 + bot_ph
            );
            let _ = writeln!(
                s,
                r#"<text class="tick" x="{x:.1}" y="{:.1}" text-anchor="middle">{xt:.0}%</text>"#,
                bot_y0 + bot_ph + 16.0
            );
        }
        // Y grids & ticks: Top (Decode GB/s)
        for &yt in col.dec_ticks {
            let y = sy_dec(yt);
            let _ = writeln!(
                s,
                r#"<line class="grid" x1="{:.1}" y1="{y:.1}" x2="{:.1}" y2="{y:.1}"/>"#,
                col.x0,
                col.x0 + col.pw
            );
            let _ = writeln!(
                s,
                r#"<text class="tick" x="{:.1}" y="{:.1}" text-anchor="end">{yt:.0}</text>"#,
                col.x0 - 8.0,
                y + 4.0
            );
        }
        // Y grids & ticks: Bottom (Encode MB/s log)
        for &yt in &enc_ticks {
            let y = sy_enc(yt);
            let _ = writeln!(
                s,
                r#"<line class="grid" x1="{:.1}" y1="{y:.1}" x2="{:.1}" y2="{y:.1}"/>"#,
                col.x0,
                col.x0 + col.pw
            );
            let _ = writeln!(
                s,
                r#"<text class="tick" x="{:.1}" y="{:.1}" text-anchor="end">{yt:.0}</text>"#,
                col.x0 - 8.0,
                y + 4.0
            );
        }

        // Axis titles
        let _ = writeln!(
            s,
            r#"<text class="ax-lbl" x="{:.1}" y="{:.1}" text-anchor="middle">← Smaller (Compressed / Raw % · Shared Axis)</text>"#,
            col.x0 + col.pw * 0.5,
            bot_y0 + bot_ph + 35.0
        );
        let _ = writeln!(
            s,
            r#"<text class="ax-lbl" transform="translate({:.1},{:.1}) rotate(-90)" text-anchor="middle">Decode (GB/s) ↑</text>"#,
            col.x0 - 38.0,
            top_y0 + top_ph * 0.5
        );
        let _ = writeln!(
            s,
            r#"<text class="ax-lbl" transform="translate({:.1},{:.1}) rotate(-90)" text-anchor="middle">Encode (MB/s, log) ↑</text>"#,
            col.x0 - 44.0,
            bot_y0 + bot_ph * 0.5
        );

        // Gather primary points for safe+C/lz4 Pareto calculation
        let mut safe_dec_items: Vec<(f64, f64, &Point)> = Vec::new();
        let mut safe_enc_items: Vec<(f64, f64, &Point)> = Vec::new();

        for &lvl in &misa_lvls {
            if let Some(p) = find_primary(
                &data.points,
                col.wl,
                "misa77",
                "forbid-unsafe",
                "avx512",
                lvl,
            ) {
                if let Some(dm) = p.dec_mb_s {
                    safe_dec_items.push((p.ratio * 100.0, dm / 1000.0, p));
                }
                if let Some(em) = p.enc_mb_s {
                    safe_enc_items.push((p.ratio * 100.0, em, p));
                }
            }
        }
        for &lvl in &zstd_lvls {
            if let Some(p) = find_primary(&data.points, col.wl, "zstd", "c", "c-default", lvl) {
                if let Some(dm) = p.dec_mb_s {
                    safe_dec_items.push((p.ratio * 100.0, dm / 1000.0, p));
                }
                if let Some(em) = p.enc_mb_s {
                    safe_enc_items.push((p.ratio * 100.0, em, p));
                }
            }
        }
        for safety in ["forbid-unsafe", "unsafe-rust"] {
            if let Some(p) = find_primary(
                &data.points,
                col.wl,
                "lz4_flex",
                safety,
                "portable",
                "block",
            ) {
                if let Some(dm) = p.dec_mb_s {
                    safe_dec_items.push((p.ratio * 100.0, dm / 1000.0, p));
                }
                if let Some(em) = p.enc_mb_s {
                    safe_enc_items.push((p.ratio * 100.0, em, p));
                }
            }
        }

        let dec_front = compute_pareto(&safe_dec_items);
        let enc_front = compute_pareto(&safe_enc_items);

        // Draw subtle vertical correspondence connectors linking hero decode-frontier misa77 points
        // straight down to their encode points on the EXACT same X coordinate!
        for &lvl in col.hero_lvls {
            if let Some(p) = find_primary(
                &data.points,
                col.wl,
                "misa77",
                "forbid-unsafe",
                "avx512",
                lvl,
            ) && let (Some(dm), Some(em)) = (p.dec_mb_s, p.enc_mb_s)
            {
                let x = sx(p.ratio * 100.0);
                let yt = sy_dec(dm / 1000.0);
                let yb = sy_enc(em);
                let _ = writeln!(
                    s,
                    r##"<line x1="{x:.1}" y1="{:.1}" x2="{x:.1}" y2="{:.1}" stroke="#059669" stroke-width="1.2" stroke-dasharray="2,3" opacity="0.38"/>"##,
                    yt + 6.0,
                    yb - 6.0
                );
            }
        }

        // Draw stepped Pareto frontier line on TOP (Decode) and BOTTOM (Encode)
        let draw_step_front = |s: &mut String, front: &[(f64, f64, &Point)], is_top: bool| {
            if front.len() < 2 {
                return;
            }
            let mut d = String::new();
            for (i, &(r, spd, _)) in front.iter().enumerate() {
                let x = sx(r);
                let y = if is_top { sy_dec(spd) } else { sy_enc(spd) };
                if i == 0 {
                    let _ = write!(d, "M{x:.1},{y:.1}");
                } else {
                    let prev_y = if is_top {
                        sy_dec(front[i - 1].1)
                    } else {
                        sy_enc(front[i - 1].1)
                    };
                    // Horizontal step at previous speed, then step up at x
                    let _ = write!(d, " L{x:.1},{prev_y:.1} L{x:.1},{y:.1}");
                }
            }
            let x_end = col.x0 + col.pw - 4.0;
            let last_y = if is_top {
                sy_dec(front.last().unwrap().1)
            } else {
                sy_enc(front.last().unwrap().1)
            };
            let _ = write!(d, " L{x_end:.1},{last_y:.1}");
            let stroke = if is_top { "#059669" } else { "#2563EB" };
            let _ = writeln!(
                s,
                r#"<path d="{d}" fill="none" stroke="{stroke}" stroke-width="2" stroke-dasharray="5,3" opacity="0.72"/>"#
            );
        };
        draw_step_front(&mut s, &dec_front, true);
        draw_step_front(&mut s, &enc_front, false);

        // Connect zstd curve gently on both panels so its progression is unmistakable
        for is_top in [true, false] {
            let mut zpoly = Vec::new();
            for &lvl in &zstd_lvls {
                if let Some(p) = find_primary(&data.points, col.wl, "zstd", "c", "c-default", lvl) {
                    let v = if is_top {
                        p.dec_mb_s.map(|m| sy_dec(m / 1000.0))
                    } else {
                        p.enc_mb_s.map(sy_enc)
                    };
                    if let Some(y) = v {
                        zpoly.push(format!("{:.1},{y:.1}", sx(p.ratio * 100.0)));
                    }
                }
            }
            if zpoly.len() >= 2 {
                let _ = writeln!(
                    s,
                    r#"<polyline fill="none" stroke="{}" stroke-width="1.8" opacity="0.65" points="{}"/>"#,
                    safety_color("c"),
                    zpoly.join(" ")
                );
            }
        }

        // Draw subtle C++ libmisa77.a hollow reference markers on TOP (decode frontier ceiling) & BOTTOM (encode)
        for &lvl in &["L13", "L6", "L5", "L3", "L1"] {
            if let Some(p) =
                find_primary(&data.points, col.wl, "misa77-cpp", "cpp-asm", "avx2", lvl)
            {
                let x = sx(p.ratio * 100.0);
                if let Some(dm) = p.dec_mb_s {
                    draw_marker(
                        &mut s,
                        x,
                        sy_dec(dm / 1000.0),
                        "misa77-cpp",
                        "cpp-asm",
                        true,
                    );
                }
                if let Some(em) = p.enc_mb_s {
                    draw_marker(&mut s, x, sy_enc(em), "misa77-cpp", "cpp-asm", false);
                }
            }
        }

        // Draw opt-in unsafe-asm triangle on TOP (L13)
        if let Some(p) = find_primary(
            &data.points,
            col.wl,
            "misa77",
            "unsafe-asm",
            "avx512",
            "L13",
        ) && let Some(dm) = p.dec_mb_s
        {
            let x = sx(p.ratio * 100.0);
            let y = sy_dec(dm / 1000.0);
            draw_marker(&mut s, x, y, "misa77", "unsafe-asm", true);
        }

        // Draw ALL safe+C+lz4 markers on TOP and BOTTOM (front = full opacity, dominated = muted)
        for &(_, spd, p) in &safe_dec_items {
            draw_marker(
                &mut s,
                sx(p.ratio * 100.0),
                sy_dec(spd),
                &p.codec,
                &p.safety,
                is_on_front(&dec_front, p),
            );
        }
        for &(_, spd, p) in &safe_enc_items {
            draw_marker(
                &mut s,
                sx(p.ratio * 100.0),
                sy_enc(spd),
                &p.codec,
                &p.safety,
                is_on_front(&enc_front, p),
            );
        }

        // Selective, zero-overlap labels on TOP (Decode)
        let label_pt = |s: &mut String,
                        x: f64,
                        y: f64,
                        dx: f64,
                        dy: f64,
                        anchor: &str,
                        safety: &str,
                        txt: &str| {
            let _ = writeln!(
                s,
                r#"<text class="pt-lbl" x="{:.1}" y="{:.1}" fill="{}" text-anchor="{anchor}">{}</text>"#,
                x + dx,
                y + dy,
                safety_color(safety),
                xml_esc(txt)
            );
        };

        // Top panel labels
        for &(codec, safety, simd, lvl, txt, dx, dy, anchor) in if col.wl == "silesia" {
            &[
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L3",
                    "L3",
                    9.0,
                    5.0,
                    "start",
                ),
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L5",
                    "L5",
                    -9.0,
                    2.0,
                    "end",
                ),
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L6",
                    "L6",
                    -9.0,
                    3.0,
                    "end",
                ),
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L13",
                    "L13",
                    -9.0,
                    5.0,
                    "end",
                ),
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L1",
                    "L1",
                    -8.0,
                    15.0,
                    "end",
                ),
                (
                    "misa77-cpp",
                    "cpp-asm",
                    "avx2",
                    "L3",
                    "C++ L3",
                    9.0,
                    4.0,
                    "start",
                ),
                (
                    "misa77",
                    "unsafe-asm",
                    "avx512",
                    "L13",
                    "asm",
                    -9.0,
                    -5.0,
                    "end",
                ),
                (
                    "zstd",
                    "c",
                    "c-default",
                    "L19",
                    "zstd L19",
                    9.0,
                    13.0,
                    "start",
                ),
                (
                    "zstd",
                    "c",
                    "c-default",
                    "L1",
                    "zstd L1",
                    0.0,
                    17.0,
                    "middle",
                ),
                (
                    "zstd",
                    "c",
                    "c-default",
                    "L-3",
                    "zstd -3",
                    -6.0,
                    16.0,
                    "end",
                ),
                (
                    "lz4_flex",
                    "unsafe-rust",
                    "portable",
                    "block",
                    "lz4",
                    -9.0,
                    -7.0,
                    "end",
                ),
            ][..]
        } else {
            &[
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L5",
                    "L5",
                    9.0,
                    4.0,
                    "start",
                ),
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L6",
                    "L6",
                    -9.0,
                    4.0,
                    "end",
                ),
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L13",
                    "L13",
                    -9.0,
                    5.0,
                    "end",
                ),
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L3",
                    "L3",
                    9.0,
                    4.0,
                    "start",
                ),
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L1",
                    "L1",
                    -9.0,
                    4.0,
                    "end",
                ),
                (
                    "misa77-cpp",
                    "cpp-asm",
                    "avx2",
                    "L6",
                    "C++ L6",
                    9.0,
                    4.0,
                    "start",
                ),
                (
                    "misa77",
                    "unsafe-asm",
                    "avx512",
                    "L13",
                    "asm",
                    -9.0,
                    -5.0,
                    "end",
                ),
                (
                    "zstd",
                    "c",
                    "c-default",
                    "L19",
                    "zstd L19",
                    -8.0,
                    28.0,
                    "start",
                ),
                (
                    "zstd",
                    "c",
                    "c-default",
                    "L-3",
                    "zstd -3",
                    9.0,
                    4.0,
                    "start",
                ),
                (
                    "lz4_flex",
                    "unsafe-rust",
                    "portable",
                    "block",
                    "lz4",
                    9.0,
                    4.0,
                    "start",
                ),
            ][..]
        } {
            if let Some(p) = find_primary(&data.points, col.wl, codec, safety, simd, lvl)
                && let Some(dm) = p.dec_mb_s
            {
                label_pt(
                    &mut s,
                    sx(p.ratio * 100.0),
                    sy_dec(dm / 1000.0),
                    dx,
                    dy,
                    anchor,
                    safety,
                    txt,
                );
            }
        }

        // Bottom panel labels (Encode)
        for &(codec, safety, simd, lvl, txt, dx, dy, anchor) in if col.wl == "silesia" {
            &[
                (
                    "zstd",
                    "c",
                    "c-default",
                    "L19",
                    "zstd L19",
                    -8.0,
                    -9.0,
                    "start",
                ),
                ("zstd", "c", "c-default", "L3", "zstd L3", -9.0, -5.0, "end"),
                (
                    "zstd",
                    "c",
                    "c-default",
                    "L1",
                    "zstd L1",
                    -4.0,
                    -10.0,
                    "middle",
                ),
                (
                    "zstd",
                    "c",
                    "c-default",
                    "L-3",
                    "zstd -3",
                    -6.0,
                    -10.0,
                    "end",
                ),
                (
                    "lz4_flex",
                    "unsafe-rust",
                    "portable",
                    "block",
                    "lz4",
                    -9.0,
                    -8.0,
                    "end",
                ),
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L1",
                    "L1",
                    -9.0,
                    13.0,
                    "end",
                ),
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L3",
                    "L3",
                    9.0,
                    10.0,
                    "start",
                ),
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L5",
                    "L5",
                    9.0,
                    11.0,
                    "start",
                ),
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L6",
                    "L6",
                    9.0,
                    5.0,
                    "start",
                ),
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L11",
                    "L11",
                    9.0,
                    10.0,
                    "start",
                ),
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L13",
                    "L13",
                    9.0,
                    14.0,
                    "start",
                ),
            ][..]
        } else {
            &[
                (
                    "zstd",
                    "c",
                    "c-default",
                    "L19",
                    "zstd L19",
                    -8.0,
                    16.0,
                    "start",
                ),
                (
                    "zstd",
                    "c",
                    "c-default",
                    "L1",
                    "zstd L1",
                    9.0,
                    -7.0,
                    "start",
                ),
                (
                    "zstd",
                    "c",
                    "c-default",
                    "L-3",
                    "zstd -3",
                    -9.0,
                    -8.0,
                    "end",
                ),
                (
                    "lz4_flex",
                    "unsafe-rust",
                    "portable",
                    "block",
                    "lz4",
                    9.0,
                    -6.0,
                    "start",
                ),
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L1",
                    "L1",
                    -9.0,
                    14.0,
                    "end",
                ),
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L3",
                    "L3",
                    9.0,
                    12.0,
                    "start",
                ),
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L5",
                    "L5",
                    9.0,
                    12.0,
                    "start",
                ),
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L6",
                    "L6",
                    9.0,
                    5.0,
                    "start",
                ),
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L11",
                    "L11",
                    9.0,
                    10.0,
                    "start",
                ),
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L13",
                    "L13",
                    9.0,
                    12.0,
                    "start",
                ),
            ][..]
        } {
            if let Some(p) = find_primary(&data.points, col.wl, codec, safety, simd, lvl)
                && let Some(em) = p.enc_mb_s
            {
                label_pt(
                    &mut s,
                    sx(p.ratio * 100.0),
                    sy_enc(em),
                    dx,
                    dy,
                    anchor,
                    safety,
                    txt,
                );
            }
        }
    }

    let _ = writeln!(
        s,
        r#"<text class="footer" x="24" y="{:.1}">Data: benchmarks/pareto_2026-12-08.json · {} · commit {} · Vertical dotted lines link identical misa77 streams from decode win (top) to encode cost (bottom).</text>"#,
        h as f64 - 14.0,
        xml_esc(&data.testbed.cpu_model),
        &data.git_hash[..7]
    );
    s.push_str("</svg>\n");
    s
}

// ============================================================================
// Chart 2: Decode vs Encode Quadrant Map (annotated with Compressed Size %)
// ============================================================================

fn render_decode_vs_encode_quadrants(data: &ParetoFile) -> String {
    let (w, h) = (1160usize, 520usize);
    let mut s = svg_header(
        w,
        h,
        "Decode vs Encode Asymmetry — Operating Regimes (Size % Annotated)",
        "Higher = faster decode · Further right = faster encode (log scale) · Label shows level and compressed size (% of raw, smaller is tighter)",
    );
    draw_safety_legend(&mut s, 72.0, false, true);

    struct QPanel {
        wl: &'static str,
        title: &'static str,
        x0: f64,
        pw: f64,
        ymax_gb: f64,
        y_ticks: &'static [f64],
        mid_dec: f64,
    }

    let panels = [
        QPanel {
            wl: "silesia",
            title: "Silesia Corpus (2.0 MiB)",
            x0: 74.0,
            pw: 482.0,
            ymax_gb: 21.0,
            y_ticks: &[0.0, 5.0, 10.0, 15.0, 20.0],
            mid_dec: 7.0,
        },
        QPanel {
            wl: "image_planes",
            title: "Real Image Planes (6.14 MB)",
            x0: 648.0,
            pw: 482.0,
            ymax_gb: 24.0,
            y_ticks: &[0.0, 6.0, 12.0, 18.0, 24.0],
            mid_dec: 7.0,
        },
    ];

    let y0 = 112.0;
    let ph = 332.0;
    let xmin_log = 2.0_f64.log10();
    let xmax_log = 3600.0_f64.log10();
    let x_ticks = [3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0];
    let mid_enc = 200.0_f64;

    for pan in &panels {
        let sx = |mb_s: f64| {
            let lv = mb_s.max(2.0).log10();
            pan.x0 + (lv - xmin_log) / (xmax_log - xmin_log) * pan.pw
        };
        let sy = |gb_s: f64| y0 + ph - (gb_s / pan.ymax_gb) * ph;

        let _ = writeln!(
            s,
            r#"<text class="panel-title" x="{:.1}" y="{:.1}">{}</text>"#,
            pan.x0,
            y0 - 10.0,
            xml_esc(pan.title)
        );
        let _ = writeln!(
            s,
            r#"<rect class="panel" x="{:.1}" y="{y0:.1}" width="{:.1}" height="{ph:.1}" rx="6"/>"#,
            pan.x0, pan.pw
        );

        // Subtle quadrant tinting: top-left (read-optimized) emerald tint, bottom-right (write-optimized) blue tint
        let mx = sx(mid_enc);
        let my = sy(pan.mid_dec);
        let _ = writeln!(
            s,
            r##"<rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" fill="#10b981" fill-opacity="0.06"/>"##,
            pan.x0 + 1.0,
            y0 + 1.0,
            mx - pan.x0 - 1.0,
            my - y0 - 1.0
        );
        let _ = writeln!(
            s,
            r##"<rect x="{mx:.1}" y="{my:.1}" width="{:.1}" height="{:.1}" fill="#2563eb" fill-opacity="0.05"/>"##,
            pan.x0 + pan.pw - mx - 1.0,
            y0 + ph - my - 1.0
        );

        // Grids & ticks
        for &xt in &x_ticks {
            let x = sx(xt);
            let _ = writeln!(
                s,
                r#"<line class="grid" x1="{x:.1}" y1="{y0:.1}" x2="{x:.1}" y2="{:.1}"/>"#,
                y0 + ph
            );
            let _ = writeln!(
                s,
                r#"<text class="tick" x="{x:.1}" y="{:.1}" text-anchor="middle">{xt:.0}</text>"#,
                y0 + ph + 16.0
            );
        }
        for &yt in pan.y_ticks {
            let y = sy(yt);
            let _ = writeln!(
                s,
                r#"<line class="grid" x1="{:.1}" y1="{y:.1}" x2="{:.1}" y2="{y:.1}"/>"#,
                pan.x0,
                pan.x0 + pan.pw
            );
            let _ = writeln!(
                s,
                r#"<text class="tick" x="{:.1}" y="{:.1}" text-anchor="end">{yt:.0}</text>"#,
                pan.x0 - 8.0,
                y + 4.0
            );
        }

        // Quadrant divider lines
        let _ = writeln!(
            s,
            r##"<line x1="{mx:.1}" y1="{y0:.1}" x2="{mx:.1}" y2="{:.1}" stroke="#94a3b8" stroke-width="1" stroke-dasharray="4,4"/>"##,
            y0 + ph
        );
        let _ = writeln!(
            s,
            r##"<line x1="{:.1}" y1="{my:.1}" x2="{:.1}" y2="{my:.1}" stroke="#94a3b8" stroke-width="1" stroke-dasharray="4,4"/>"##,
            pan.x0,
            pan.x0 + pan.pw
        );

        // Quadrant corner labels (safely tucked at edges)
        let _ = writeln!(
            s,
            r#"<text class="quad-lbl" x="{:.1}" y="{:.1}">READ-HEAVY (fast dec, slow enc)</text>"#,
            pan.x0 + 8.0,
            y0 + 16.0
        );
        let _ = writeln!(
            s,
            r#"<text class="quad-lbl" x="{:.1}" y="{:.1}" text-anchor="end">IDEAL (fast dec + fast enc)</text>"#,
            pan.x0 + pan.pw - 8.0,
            y0 + 16.0
        );
        let _ = writeln!(
            s,
            r#"<text class="quad-lbl" x="{:.1}" y="{:.1}">ARCHIVAL</text>"#,
            pan.x0 + 8.0,
            y0 + ph - 8.0
        );
        let _ = writeln!(
            s,
            r#"<text class="quad-lbl" x="{:.1}" y="{:.1}" text-anchor="end">WRITE-HEAVY (fast enc, modest dec)</text>"#,
            pan.x0 + pan.pw - 8.0,
            y0 + ph - 8.0
        );

        // Axis labels
        let _ = writeln!(
            s,
            r#"<text class="ax-lbl" x="{:.1}" y="{:.1}" text-anchor="middle">Encode Throughput (MB/s, log scale) →</text>"#,
            pan.x0 + pan.pw * 0.5,
            y0 + ph + 36.0
        );
        let _ = writeln!(
            s,
            r#"<text class="ax-lbl" transform="translate({:.1},{:.1}) rotate(-90)" text-anchor="middle">Decode Throughput (GB/s) ↑</text>"#,
            pan.x0 - 38.0,
            y0 + ph * 0.5
        );

        // Plot selected clear representatives (all levels with both enc & dec)
        type QuadSpec<'a> = (&'a str, &'a str, &'a str, &'a str, bool, f64, f64, &'a str);
        let specs: &[QuadSpec<'_>] = if pan.wl == "silesia" {
            &[
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L1",
                    true,
                    9.0,
                    -6.0,
                    "start",
                ),
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L2",
                    true,
                    -9.0,
                    15.0,
                    "end",
                ),
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L3",
                    true,
                    9.0,
                    -7.0,
                    "start",
                ),
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L5",
                    true,
                    9.0,
                    4.0,
                    "start",
                ),
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L6",
                    true,
                    9.0,
                    4.0,
                    "start",
                ),
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L11",
                    true,
                    9.0,
                    -7.0,
                    "start",
                ),
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L13",
                    true,
                    9.0,
                    4.0,
                    "start",
                ),
                (
                    "misa77-cpp",
                    "cpp-asm",
                    "avx2",
                    "L3",
                    true,
                    9.0,
                    4.0,
                    "start",
                ),
                (
                    "misa77-cpp",
                    "cpp-asm",
                    "avx2",
                    "L1",
                    false,
                    0.0,
                    0.0,
                    "start",
                ),
                (
                    "misa77-cpp",
                    "cpp-asm",
                    "avx2",
                    "L6",
                    false,
                    0.0,
                    0.0,
                    "start",
                ),
                (
                    "lz4_flex",
                    "forbid-unsafe",
                    "portable",
                    "block",
                    false,
                    0.0,
                    0.0,
                    "start",
                ),
                (
                    "lz4_flex",
                    "unsafe-rust",
                    "portable",
                    "block",
                    true,
                    -9.0,
                    -10.0,
                    "end",
                ),
                ("zstd", "c", "c-default", "L-3", true, 9.0, 4.0, "start"),
                ("zstd", "c", "c-default", "L1", true, 0.0, 18.0, "middle"),
                ("zstd", "c", "c-default", "L6", true, -9.0, 15.0, "end"),
                ("zstd", "c", "c-default", "L19", true, 9.0, 14.0, "start"),
            ]
        } else {
            &[
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L1",
                    true,
                    -9.0,
                    14.0,
                    "end",
                ),
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L2",
                    true,
                    9.0,
                    4.0,
                    "start",
                ),
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L3",
                    true,
                    9.0,
                    -7.0,
                    "start",
                ),
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "Heavy",
                    true,
                    9.0,
                    4.0,
                    "start",
                ),
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L5",
                    true,
                    9.0,
                    4.0,
                    "start",
                ),
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L6",
                    true,
                    9.0,
                    4.0,
                    "start",
                ),
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L11",
                    true,
                    -9.0,
                    -7.0,
                    "end",
                ),
                (
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    "L13",
                    true,
                    9.0,
                    4.0,
                    "start",
                ),
                (
                    "misa77-cpp",
                    "cpp-asm",
                    "avx2",
                    "L6",
                    true,
                    9.0,
                    4.0,
                    "start",
                ),
                (
                    "misa77-cpp",
                    "cpp-asm",
                    "avx2",
                    "L3",
                    false,
                    0.0,
                    0.0,
                    "start",
                ),
                (
                    "misa77-cpp",
                    "cpp-asm",
                    "avx2",
                    "L1",
                    false,
                    0.0,
                    0.0,
                    "start",
                ),
                (
                    "lz4_flex",
                    "forbid-unsafe",
                    "portable",
                    "block",
                    false,
                    0.0,
                    0.0,
                    "start",
                ),
                (
                    "lz4_flex",
                    "unsafe-rust",
                    "portable",
                    "block",
                    true,
                    22.0,
                    20.0,
                    "end",
                ),
                ("zstd", "c", "c-default", "L-3", true, -8.0, -10.0, "end"),
                ("zstd", "c", "c-default", "L1", true, -10.0, 16.0, "end"),
                ("zstd", "c", "c-default", "L6", true, -9.0, 14.0, "end"),
                ("zstd", "c", "c-default", "L19", true, 9.0, 13.0, "start"),
            ]
        };

        for &(codec, safety, simd, lvl, show_lbl, dx, dy, anchor) in specs {
            if let Some(p) = find_primary(&data.points, pan.wl, codec, safety, simd, lvl)
                && let (Some(em), Some(dm)) = (p.enc_mb_s, p.dec_mb_s)
            {
                let x = sx(em);
                let y = sy(dm / 1000.0);
                draw_marker(&mut s, x, y, codec, safety, true);
                if show_lbl {
                    let prefix = match codec {
                        "zstd" => "zstd ",
                        "misa77-cpp" => "C++ ",
                        _ => "",
                    };
                    let txt = format!("{prefix}{} · {:.0}%", short_level(lvl), p.ratio * 100.0);
                    let _ = writeln!(
                        s,
                        r#"<text class="pt-lbl" x="{:.1}" y="{:.1}" fill="{}" text-anchor="{anchor}">{}</text>"#,
                        x + dx,
                        y + dy,
                        safety_color(safety),
                        xml_esc(&txt)
                    );
                }
            }
        }
    }

    let _ = writeln!(
        s,
        r#"<text class="footer" x="24" y="{:.1}">Data: benchmarks/pareto_2026-12-08.json · {} · misa77 shifts CPU work from decode into encode (top-left/top-right); zstd and lz4_flex stay write-optimized (bottom-right).</text>"#,
        h as f64 - 14.0,
        xml_esc(&data.testbed.cpu_model)
    );
    s.push_str("</svg>\n");
    s
}

// ============================================================================
// Chart 3: Read-Heavy Breakeven — Amortized CPU ms/GB per Read vs Reads/Write N
// ============================================================================

fn render_read_heavy_breakeven(data: &ParetoFile) -> String {
    let (w, h) = (1160usize, 520usize);
    let mut s = svg_header(
        w,
        h,
        "When Does Slower Encode Pay Off? Amortized CPU Time vs Reads per Write (N)",
        "Amortized CPU ms/GB per read = (Encode ms/GB) / N + (Decode ms/GB) · Lower ↓ is faster total CPU · Colored strictly by safety tier",
    );
    draw_safety_legend(&mut s, 72.0, false, false);

    struct CurveSpec {
        codec: &'static str,
        safety: &'static str,
        simd: &'static str,
        level: &'static str,
        label: &'static str,
        dash: &'static str,
        width: f64,
        end_dy: f64,
    }

    let silesia_curves = [
        CurveSpec {
            codec: "zstd",
            safety: "c",
            simd: "c-default",
            level: "L1",
            label: "zstd L1 (39%)",
            dash: "",
            width: 2.3,
            end_dy: 0.0,
        },
        CurveSpec {
            codec: "zstd",
            safety: "c",
            simd: "c-default",
            level: "L-1",
            label: "zstd -1 (46%)",
            dash: "6,3",
            width: 2.0,
            end_dy: 2.0,
        },
        CurveSpec {
            codec: "lz4_flex",
            safety: "unsafe-rust",
            simd: "portable",
            level: "block",
            label: "lz4 unsafe (51%)",
            dash: "6,3",
            width: 2.0,
            end_dy: 0.0,
        },
        CurveSpec {
            codec: "misa77",
            safety: "forbid-unsafe",
            simd: "avx512",
            level: "L11",
            label: "misa77 L11 (34%)",
            dash: "2,3",
            width: 2.0,
            end_dy: 6.0,
        },
        CurveSpec {
            codec: "misa77",
            safety: "forbid-unsafe",
            simd: "avx512",
            level: "L6",
            label: "misa77 L6 (38%)",
            dash: "8,3,2,3",
            width: 2.0,
            end_dy: 0.0,
        },
        CurveSpec {
            codec: "misa77",
            safety: "forbid-unsafe",
            simd: "avx512",
            level: "L3",
            label: "misa77 L3 (46%)",
            dash: "",
            width: 2.6,
            end_dy: 4.0,
        },
        CurveSpec {
            codec: "misa77",
            safety: "forbid-unsafe",
            simd: "avx512",
            level: "L1",
            label: "misa77 L1 (51%)",
            dash: "5,3",
            width: 1.9,
            end_dy: -10.0,
        },
    ];

    let img_curves = [
        CurveSpec {
            codec: "lz4_flex",
            safety: "unsafe-rust",
            simd: "portable",
            level: "block",
            label: "lz4 unsafe (21%)",
            dash: "6,3",
            width: 2.0,
            end_dy: 0.0,
        },
        CurveSpec {
            codec: "zstd",
            safety: "c",
            simd: "c-default",
            level: "L1",
            label: "zstd L1 (13%)",
            dash: "",
            width: 2.3,
            end_dy: -4.0,
        },
        CurveSpec {
            codec: "zstd",
            safety: "c",
            simd: "c-default",
            level: "L-3",
            label: "zstd -3 (19%)",
            dash: "6,3",
            width: 2.0,
            end_dy: 8.0,
        },
        CurveSpec {
            codec: "misa77",
            safety: "forbid-unsafe",
            simd: "avx512",
            level: "L11",
            label: "misa77 L11 (14%)",
            dash: "2,3",
            width: 2.0,
            end_dy: 0.0,
        },
        CurveSpec {
            codec: "misa77",
            safety: "forbid-unsafe",
            simd: "avx512",
            level: "Heavy",
            label: "misa77 Heavy (19%)",
            dash: "8,3,2,3",
            width: 2.0,
            end_dy: 0.0,
        },
        CurveSpec {
            codec: "misa77",
            safety: "forbid-unsafe",
            simd: "avx512",
            level: "L3",
            label: "misa77 L3 (25%)",
            dash: "",
            width: 2.6,
            end_dy: 4.0,
        },
        CurveSpec {
            codec: "misa77",
            safety: "forbid-unsafe",
            simd: "avx512",
            level: "L1",
            label: "misa77 L1 (28%)",
            dash: "5,3",
            width: 1.9,
            end_dy: 4.0,
        },
    ];

    let panels: &[(&str, &str, f64, &[CurveSpec], &str)] = &[
        (
            "silesia",
            "Silesia Corpus (2.0 MiB)",
            74.0,
            &silesia_curves,
            "Crossovers: L1 beats lz4 at ~8× · L3 beats zstd -1 (46%) at ~20×",
        ),
        (
            "image_planes",
            "Real Image Planes (6.14 MB)",
            648.0,
            &img_curves,
            "Crossovers: L1 beats lz4 at ~3× · L3 at ~11× · Heavy beats zstd -3 at ~57×",
        ),
    ];

    let y0 = 124.0;
    let ph = 320.0;
    let pw = 348.0; // leave ~140px right margin for de-collided end labels + leader ticks!
    let n_min_log = 1.0_f64.log10();
    let n_max_log = 1000.0_f64.log10();
    let n_ticks = [1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0];

    let y_min_log = 50.0_f64.log10(); // 50 ms/GB = 20 GB/s
    let y_max_log = 20000.0_f64.log10(); // 20,000 ms/GB = 50 MB/s
    let y_ticks = [50.0, 100.0, 250.0, 500.0, 1000.0, 3000.0, 10000.0];

    for &(wl, title, x0, curves, crossover_note) in panels {
        let sx = |n: f64| x0 + (n.log10() - n_min_log) / (n_max_log - n_min_log) * pw;
        let sy = |ms_per_gb: f64| {
            let lv = ms_per_gb.clamp(50.0, 20000.0).log10();
            y0 + ph - (lv - y_min_log) / (y_max_log - y_min_log) * ph
        };

        let _ = writeln!(
            s,
            r#"<text class="panel-title" x="{x0:.1}" y="{:.1}">{}</text>"#,
            y0 - 24.0,
            xml_esc(title)
        );
        let _ = writeln!(
            s,
            r##"<text class="panel-sub" x="{x0:.1}" y="{:.1}" fill="#047857">{}</text>"##,
            y0 - 6.0,
            xml_esc(crossover_note)
        );
        let _ = writeln!(
            s,
            r#"<rect class="panel" x="{x0:.1}" y="{y0:.1}" width="{pw:.1}" height="{ph:.1}" rx="6"/>"#
        );

        for &nt in &n_ticks {
            let x = sx(nt);
            let _ = writeln!(
                s,
                r#"<line class="grid" x1="{x:.1}" y1="{y0:.1}" x2="{x:.1}" y2="{:.1}"/>"#,
                y0 + ph
            );
            let _ = writeln!(
                s,
                r#"<text class="tick" x="{x:.1}" y="{:.1}" text-anchor="middle">{nt:.0}×</text>"#,
                y0 + ph + 16.0
            );
        }
        for &yt in &y_ticks {
            let y = sy(yt);
            let _ = writeln!(
                s,
                r#"<line class="grid" x1="{x0:.1}" y1="{y:.1}" x2="{:.1}" y2="{y:.1}"/>"#,
                x0 + pw
            );
            let lbl = if yt >= 1000.0 {
                format!("{:.0}s", yt / 1000.0)
            } else {
                format!("{yt:.0}ms")
            };
            let _ = writeln!(
                s,
                r#"<text class="tick" x="{:.1}" y="{:.1}" text-anchor="end">{lbl}</text>"#,
                x0 - 8.0,
                y + 4.0
            );
        }

        let _ = writeln!(
            s,
            r#"<text class="ax-lbl" x="{:.1}" y="{:.1}" text-anchor="middle">Reads per Write N (log scale) →</text>"#,
            x0 + pw * 0.5,
            y0 + ph + 36.0
        );
        let _ = writeln!(
            s,
            r#"<text class="ax-lbl" transform="translate({:.1},{:.1}) rotate(-90)" text-anchor="middle">CPU Time / GB / Read (lower ↓ better)</text>"#,
            x0 - 46.0,
            y0 + ph * 0.5
        );

        struct EndLbl {
            raw_y: f64,
            placed_y: f64,
            color: &'static str,
            label: &'static str,
        }
        let mut end_labels: Vec<EndLbl> = Vec::new();

        for c in curves {
            let Some(p) = find_primary(&data.points, wl, c.codec, c.safety, c.simd, c.level) else {
                continue;
            };
            let (Some(em), Some(dm)) = (p.enc_mb_s, p.dec_mb_s) else {
                continue;
            };
            let _ = c.end_dy;
            let t_enc_ms = 1_000_000.0 / em;
            let t_dec_ms = 1_000_000.0 / dm;
            let mut pts_str = Vec::with_capacity(61);
            let mut last_y = 0.0;
            for step in 0..=60 {
                let frac = (step as f64) / 60.0;
                let n = 10.0_f64.powf(n_min_log + frac * (n_max_log - n_min_log));
                let cost = (t_enc_ms / n) + t_dec_ms;
                let x = sx(n);
                let y = sy(cost);
                if cost <= 20000.0 {
                    pts_str.push(format!("{x:.1},{y:.1}"));
                }
                last_y = y;
            }
            if pts_str.len() >= 2 {
                let dash_attr = if c.dash.is_empty() {
                    String::new()
                } else {
                    format!(r#" stroke-dasharray="{}""#, c.dash)
                };
                let _ = writeln!(
                    s,
                    r#"<polyline fill="none" stroke="{}" stroke-width="{:.1}"{dash_attr} points="{}"/>"#,
                    safety_color(c.safety),
                    c.width,
                    pts_str.join(" ")
                );
                end_labels.push(EndLbl {
                    raw_y: last_y,
                    placed_y: last_y,
                    color: safety_color(c.safety),
                    label: c.label,
                });
            }
        }

        end_labels.sort_by(|a, b| a.raw_y.total_cmp(&b.raw_y));
        let min_gap = 17.5;
        let max_y = y0 + ph - 4.0;
        let min_y = y0 + 14.0;
        for i in 1..end_labels.len() {
            if end_labels[i].placed_y < end_labels[i - 1].placed_y + min_gap {
                end_labels[i].placed_y = end_labels[i - 1].placed_y + min_gap;
            }
        }
        if let Some(last) = end_labels.last()
            && last.placed_y > max_y
        {
            let shift = last.placed_y - max_y;
            for l in &mut end_labels {
                l.placed_y -= shift;
            }
            for i in (0..end_labels.len().saturating_sub(1)).rev() {
                if end_labels[i].placed_y > end_labels[i + 1].placed_y - min_gap {
                    end_labels[i].placed_y = end_labels[i + 1].placed_y - min_gap;
                }
            }
            for l in &mut end_labels {
                l.placed_y = l.placed_y.clamp(min_y, max_y);
            }
        }

        for l in &end_labels {
            let _ = writeln!(
                s,
                r#"<polyline fill="none" stroke="{}" stroke-width="1" opacity="0.55" points="{:.1},{:.1} {:.1},{:.1} {:.1},{:.1}"/>"#,
                l.color,
                x0 + pw + 1.0,
                l.raw_y,
                x0 + pw + 7.0,
                l.placed_y,
                x0 + pw + 12.0,
                l.placed_y
            );
            let _ = writeln!(
                s,
                r#"<text class="pt-lbl" x="{:.1}" y="{:.1}" fill="{}">{}</text>"#,
                x0 + pw + 15.0,
                l.placed_y + 3.5,
                l.color,
                xml_esc(l.label)
            );
        }
    }

    let _ = writeln!(
        s,
        r#"<text class="footer" x="24" y="{:.1}">At N=1 (write once, read once), lz4_flex &amp; zstd win on total CPU. Past ~8–20 reads/write, pure-Rust forbid-unsafe misa77 crosses below and stays 2–4× faster.</text>"#,
        h as f64 - 14.0
    );
    s.push_str("</svg>\n");
    s
}

// ============================================================================
// Chart 4: Safety & Allocation Parity (% of Upstream C++ libmisa77.a, all 9 lvls)
// ============================================================================

fn render_safety_alloc_parity(data: &ParetoFile) -> String {
    let (w, h) = (1160usize, 592usize);
    let mut s = svg_header(
        w,
        h,
        "misa77 Pure Rust vs Upstream C++ libmisa77.a — Safety & Allocation Parity",
        "Percentage of C++ libmisa77.a speed (100% dashed line = C++ parity) · All 9 upstream levels (L1–L6, L11–L13) · Includes post-L1/L2 optimization",
    );

    let leg_items = [
        ("#059669", "forbid-unsafe (reused / 0-alloc)"),
        ("#34D399", "forbid-unsafe (oneshot = C++ alloc)"),
        ("#9333EA", "unsafe-asm (reused)"),
        ("#C084FC", "unsafe-asm (oneshot = C++ alloc)"),
    ];
    let mut lx = 24.0;
    for &(col, txt) in &leg_items {
        let _ = writeln!(
            s,
            r#"<rect x="{lx:.1}" y="62.5" width="11" height="11" rx="2.5" fill="{col}"/>"#
        );
        let _ = writeln!(
            s,
            r#"<text class="legend" x="{:.1}" y="72.0">{}</text>"#,
            lx + 16.0,
            xml_esc(txt)
        );
        lx += 26.0 + (txt.len() as f64) * 6.5;
    }

    let lvls: &[(&str, &str, bool)] = &[
        ("L1", "Light L1", false),
        ("L2", "Light L2", false),
        ("L3", "Light L3", false),
        ("L4", "Light L4", false),
        ("L5", "Light L5", false),
        ("L6", "Heavy L6", false),
        ("L11", "Entropy L11", true),
        ("L12", "Entropy L12", true),
        ("L13", "Entropy L13", true),
    ];

    // Left panel: Decode % of C++ AVX2 asm (Image Planes — all 9 levels)
    {
        let (x0, y0, pw, ph) = (112.0, 112.0, 430.0, 422.0);
        let xmax = 115.0;
        let sx = |pct: f64| x0 + (pct / xmax) * pw;
        let _ = writeln!(
            s,
            r#"<text class="panel-title" x="24" y="{:.1}">Decode Speed (% of C++ AVX2 asm · Image Planes)</text>"#,
            y0 - 11.0
        );
        let _ = writeln!(
            s,
            r#"<rect class="panel" x="{x0:.1}" y="{y0:.1}" width="{pw:.1}" height="{ph:.1}" rx="6"/>"#
        );
        for &t in &[0.0, 25.0, 50.0, 75.0, 100.0] {
            let x = sx(t);
            let cls = if (t - 100.0).abs() < 0.1 {
                "axis"
            } else {
                "grid"
            };
            let dash = if (t - 100.0).abs() < 0.1 {
                r#" stroke-dasharray="5,4""#
            } else {
                ""
            };
            let _ = writeln!(
                s,
                r#"<line class="{cls}"{dash} x1="{x:.1}" y1="{y0:.1}" x2="{x:.1}" y2="{:.1}"/>"#,
                y0 + ph
            );
            let _ = writeln!(
                s,
                r#"<text class="tick" x="{x:.1}" y="{:.1}" text-anchor="middle">{t:.0}%</text>"#,
                y0 + ph + 16.0
            );
        }

        let mut cy = y0 + 12.0;
        for &(lvl, label, is_entropy) in lvls {
            let Some(cpp_p) = find_primary(
                &data.points,
                "image_planes",
                "misa77-cpp",
                "cpp-asm",
                "avx2",
                lvl,
            ) else {
                continue;
            };
            let Some(cpp_v) = cpp_p.dec_mb_s else {
                continue;
            };

            let mut bars: Vec<(&str, f64)> = Vec::new();
            if let Some(p) = find_primary(
                &data.points,
                "image_planes",
                "misa77",
                "forbid-unsafe",
                "avx512",
                lvl,
            ) && let Some(v) = p.dec_mb_s
            {
                bars.push(("#059669", 100.0 * v / cpp_v));
            }
            if is_entropy {
                if let Some(p) = find_oneshot(
                    &data.points,
                    "image_planes",
                    "misa77",
                    "forbid-unsafe",
                    "avx512",
                    lvl,
                ) && let Some(v) = p.dec_mb_s
                {
                    bars.push(("#34D399", 100.0 * v / cpp_v));
                }
                if let Some(p) = find_primary(
                    &data.points,
                    "image_planes",
                    "misa77",
                    "unsafe-asm",
                    "avx512",
                    lvl,
                ) && let Some(v) = p.dec_mb_s
                {
                    bars.push(("#9333EA", 100.0 * v / cpp_v));
                }
                if let Some(p) = find_oneshot(
                    &data.points,
                    "image_planes",
                    "misa77",
                    "unsafe-asm",
                    "avx512",
                    lvl,
                ) && let Some(v) = p.dec_mb_s
                {
                    bars.push(("#C084FC", 100.0 * v / cpp_v));
                }
            }

            let bh = if is_entropy { 13.5 } else { 18.0 };
            let gap = if is_entropy { 4.0 } else { 0.0 };
            let group_h = bars.len() as f64 * (bh + gap) - gap;
            let _ = writeln!(
                s,
                r#"<text class="bar-lbl" x="{:.1}" y="{:.1}" text-anchor="end">{label}</text>"#,
                x0 - 8.0,
                cy + group_h * 0.5 + 4.0
            );
            for (bi, &(col, pct)) in bars.iter().enumerate() {
                let by = cy + (bi as f64) * (bh + gap);
                let bw = (pct.min(xmax) / xmax) * pw;
                let _ = writeln!(
                    s,
                    r#"<rect x="{x0:.1}" y="{by:.1}" width="{bw:.1}" height="{bh:.1}" rx="2.5" fill="{col}"/>"#
                );
                let _ = writeln!(
                    s,
                    r#"<text class="bar-val" x="{:.1}" y="{:.1}">{pct:.0}%</text>"#,
                    x0 + bw + 5.0,
                    by + bh - 2.5
                );
            }
            cy += group_h + if is_entropy { 14.0 } else { 12.0 };
        }
    }

    // Right panel: Encode % of C++ libmisa77.a across all 9 levels (Silesia)
    {
        let (x0, y0, pw, ph) = (674.0, 112.0, 444.0, 422.0);
        let xmax = 120.0;
        let sx = |pct: f64| x0 + (pct / xmax) * pw;
        let _ = writeln!(
            s,
            r#"<text class="panel-title" x="590" y="{:.1}">Encode Speed (% of C++ libmisa77.a · Silesia)</text>"#,
            y0 - 11.0
        );
        let _ = writeln!(
            s,
            r#"<rect class="panel" x="{x0:.1}" y="{y0:.1}" width="{pw:.1}" height="{ph:.1}" rx="6"/>"#
        );
        for &t in &[0.0, 25.0, 50.0, 75.0, 100.0] {
            let x = sx(t);
            let cls = if (t - 100.0).abs() < 0.1 {
                "axis"
            } else {
                "grid"
            };
            let dash = if (t - 100.0).abs() < 0.1 {
                r#" stroke-dasharray="5,4""#
            } else {
                ""
            };
            let _ = writeln!(
                s,
                r#"<line class="{cls}"{dash} x1="{x:.1}" y1="{y0:.1}" x2="{x:.1}" y2="{:.1}"/>"#,
                y0 + ph
            );
            let _ = writeln!(
                s,
                r#"<text class="tick" x="{x:.1}" y="{:.1}" text-anchor="middle">{t:.0}%</text>"#,
                y0 + ph + 16.0
            );
        }

        let row_h = 44.5;
        for (i, &(lvl, label, _)) in lvls.iter().enumerate() {
            let Some(cpp_p) = find_primary(
                &data.points,
                "silesia",
                "misa77-cpp",
                "cpp-asm",
                "avx2",
                lvl,
            ) else {
                continue;
            };
            let Some(cpp_v) = cpp_p.enc_mb_s else {
                continue;
            };
            let cy = y0 + 16.0 + (i as f64) * row_h;

            let reused = find_primary(
                &data.points,
                "silesia",
                "misa77",
                "forbid-unsafe",
                "avx512",
                lvl,
            )
            .and_then(|p| p.enc_mb_s);
            let oneshot = find_oneshot(
                &data.points,
                "silesia",
                "misa77",
                "forbid-unsafe",
                "avx512",
                lvl,
            )
            .and_then(|p| p.enc_mb_s);

            let _ = writeln!(
                s,
                r#"<text class="bar-lbl" x="{:.1}" y="{:.1}" text-anchor="end">{label}</text>"#,
                x0 - 8.0,
                cy + 17.5
            );
            if let Some(rv) = reused {
                let pct = 100.0 * rv / cpp_v;
                let bw = (pct.min(xmax) / xmax) * pw;
                let bh = if oneshot.is_some() { 14.0 } else { 20.0 };
                let _ = writeln!(
                    s,
                    r##"<rect x="{x0:.1}" y="{cy:.1}" width="{bw:.1}" height="{bh:.1}" rx="2.5" fill="#059669"/>"##
                );
                let _ = writeln!(
                    s,
                    r#"<text class="bar-val" x="{:.1}" y="{:.1}">{pct:.0}%</text>"#,
                    x0 + bw + 5.0,
                    cy + bh - 2.5
                );
            }
            if let Some(ov) = oneshot {
                let pct = 100.0 * ov / cpp_v;
                let bw = (pct.min(xmax) / xmax) * pw;
                let by = cy + 18.0;
                let _ = writeln!(
                    s,
                    r##"<rect x="{x0:.1}" y="{by:.1}" width="{bw:.1}" height="13.5" rx="2.5" fill="#34D399"/>"##
                );
                let _ = writeln!(
                    s,
                    r#"<text class="bar-meta" x="{:.1}" y="{:.1}">{pct:.0}%</text>"#,
                    x0 + bw + 5.0,
                    by + 11.0
                );
            }
        }
    }

    let _ = writeln!(
        s,
        r#"<text class="footer" x="24" y="{:.1}">Light/Heavy decode = 0 allocs in both Rust &amp; C++. Entropy oneshot matches C++ per-call ~1 MiB scratch alloc. Pure safe Rust reaches 90–105% of C++ encode on L1–L6.</text>"#,
        h as f64 - 14.0
    );
    s.push_str("</svg>\n");
    s
}

fn render_html_gallery(svgs: &[(&str, &str, &str)], data: &ParetoFile) -> String {
    let mut html = String::with_capacity(80_000);
    let _ = writeln!(
        html,
        r##"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>misa77 Pareto Trade-off &amp; Safety Benchmarks</title>
<style>
  :root {{ --bg: #0f172a; --card: #ffffff; --panel: #1e293b; --text: #f8fafc; --muted: #94a3b8; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 14px; background: var(--bg); color: var(--text); font: 14px/1.45 system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif; }}
  .wrap {{ max-width: 1180px; margin: 0 auto; }}
  h1 {{ margin: 0 0 4px; font-size: 20px; }}
  .thesis {{ background: #064e3b; border-left: 4px solid #10b981; padding: 10px 14px; border-radius: 8px; margin: 10px 0 14px; font-size: 13.5px; color: #ecfdf5; }}
  .meta {{ color: var(--muted); font-size: 12px; margin-bottom: 12px; }}
  .pills {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }}
  .pill {{ display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 999px; background: var(--panel); font-size: 12px; }}
  .dot {{ width: 10px; height: 10px; border-radius: 3px; flex-shrink: 0; }}
  .summary {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 10px; margin-bottom: 16px; }}
  .sbox {{ background: var(--panel); border-radius: 10px; padding: 10px 12px; font-size: 12.5px; }}
  .sbox h3 {{ margin: 0 0 6px; font-size: 13px; color: #34d399; }}
  .sbox.cost h3 {{ color: #60a5fa; }}
  .sbox ul {{ margin: 0; padding-left: 16px; color: #e2e8f0; }}
  .sbox li {{ margin-bottom: 3px; }}
  .card {{ background: var(--card); border-radius: 12px; padding: 8px; margin-bottom: 14px; box-shadow: 0 4px 20px rgba(0,0,0,0.28); overflow: hidden; }}
  .card svg {{ display: block; width: 100%; height: auto; }}
  .note {{ color: var(--muted); font-size: 12px; margin: -6px 2px 16px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>misa77 Pareto Trade-off &amp; Safety Benchmarks</h1>
  <div class="thesis"><strong>Core takeaway:</strong> Pure <code>#![forbid(unsafe_code)]</code> <strong>misa77</strong> occupies the high-speed region of the <strong>Decode × Size Pareto front</strong> (4.6–16.2 GB/s safe; up to 22.1 GB/s C++), at the explicit expense of sitting below <code>zstd</code> and <code>lz4_flex</code> on the <strong>Encode × Size Pareto front</strong>. Past ~8–20 reads per write, faster decode repays the encode cost.</div>
  <div class="meta">{} · {} · rustc {} · commit {} · zenbench 0.1.12 (pinned core 6, pre-faulted buffers, equal-alloc arms, incl. fast zstd -3/-1)</div>
  <div class="pills">"##,
        xml_esc(&data.date),
        xml_esc(&data.testbed.cpu_model),
        xml_esc(&data.rustc),
        &data.git_hash[..7]
    );
    for key in ["forbid-unsafe", "unsafe-asm", "unsafe-rust", "c", "cpp-asm"] {
        let _ = writeln!(
            html,
            r#"    <span class="pill"><span class="dot" style="background:{}"></span>{}</span>"#,
            safety_color(key),
            xml_esc(safety_label(key))
        );
    }
    html.push_str(
        r##"  </div>
  <div class="summary">
    <div class="sbox">
      <h3>Where misa77 Wins (Decode × Size Front)</h3>
      <ul>
        <li><strong>Silesia:</strong> owns 5 of 6 frontier points (32.5–45.9% size at 4.6–14.8 GB/s safe; 3–4.4× faster decode than zstd -1/L1 and 3× faster than lz4_flex).</li>
        <li><strong>Image Planes:</strong> owns 3 of 4 frontier points (12.8–22.0% size at 7.5–16.2 GB/s safe; 3.1× faster than zstd -1 and 5.4× faster than lz4_flex).</li>
      </ul>
    </div>
    <div class="sbox cost">
      <h3>Where misa77 Pays (Encode × Size Front)</h3>
      <ul>
        <li><strong>Silesia:</strong> zstd (-3..L19) &amp; lz4_flex dominate encode speed (676–1041 MB/s vs misa77 L1 483 / L3 167 / L6 4.4 MB/s).</li>
        <li><strong>Image Planes:</strong> zstd L1 hits 1,376 MB/s at 12.6% size and lz4 hits 2,349 MB/s; misa77 L1 is 935 / L3 306 / L6 3.3 MB/s.</li>
      </ul>
    </div>
    <div class="sbox">
      <h3>Safe Rust Parity vs C++ (Post L1/L2 Opt)</h3>
      <ul>
        <li><strong>Encode (Silesia):</strong> L1 90%, L2 92%, L3 105%, L4 97%, L6 102% of C++ libmisa77.a at 0.00% ratio delta.</li>
        <li><strong>Decode (Image Planes):</strong> L1 93%, L2 91%, L3 88%, L4 94%, L5 83%, L6 72% safe (0-alloc); Entropy L13 76% safe / 93% opt-in asm.</li>
      </ul>
    </div>
  </div>
"##,
    );
    for &(id, caption, svg) in svgs {
        let _ = writeln!(html, r#"  <div class="card" id="{id}">"#);
        html.push_str(svg);
        html.push_str("  </div>\n");
        let _ = writeln!(html, r#"  <div class="note">{}</div>"#, xml_esc(caption));
    }
    html.push_str("</div>\n</body>\n</html>\n");
    html
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get_arg = |flag: &str| -> Option<String> {
        args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
    };
    let input_path = get_arg("--input").unwrap_or_else(|| "../pareto_2026-12-08.json".to_string());
    let out_dir = get_arg("--out-dir").unwrap_or_else(|| "../charts".to_string());
    let html_path = get_arg("--html");

    let raw = fs::read_to_string(&input_path).unwrap_or_else(|e| panic!("read {input_path}: {e}"));
    let data: ParetoFile = serde_json::from_str(&raw).expect("parse pareto JSON");

    let out = Path::new(&out_dir);
    fs::create_dir_all(out).expect("create out_dir");

    let c1 = render_pareto_tradeoff(&data);
    let c2 = render_decode_vs_encode_quadrants(&data);
    let c3 = render_read_heavy_breakeven(&data);
    let c4 = render_safety_alloc_parity(&data);

    let files = [
        ("pareto_tradeoff.svg", &c1),
        ("decode_vs_encode_quadrants.svg", &c2),
        ("read_heavy_breakeven.svg", &c3),
        ("safety_and_alloc_parity.svg", &c4),
    ];
    for (name, content) in &files {
        let p = out.join(name);
        fs::write(&p, content).unwrap_or_else(|e| panic!("write {}: {e}", p.display()));
        eprintln!("Wrote {} ({} bytes)", p.display(), content.len());
    }

    if let Some(hp) = html_path {
        let svgs = [
            (
                "pareto-tradeoff",
                "Linked-axis Pareto comparison: drop straight down from any emerald misa77 win on the top Decode × Size front to see its exact Encode × Size cost below.",
                c1.as_str(),
            ),
            (
                "quadrants",
                "Direct Decode vs Encode quadrant map with compressed size (%) written beside each point: misa77 sits in the read-heavy / fast-decode upper half.",
                c2.as_str(),
            ),
            (
                "breakeven",
                "Total amortized CPU time per GB per read as reads-per-write N grows from 1× to 1000× — shows the exact crossover N where misa77 repays its slower encode.",
                c3.as_str(),
            ),
            (
                "safety-parity",
                "Pure-Rust forbid-unsafe vs opt-in unsafe-asm vs upstream C++ libmisa77.a across all 9 upstream levels, separating reused handles from equal-allocation oneshot.",
                c4.as_str(),
            ),
        ];
        let html = render_html_gallery(&svgs, &data);
        if let Some(parent) = Path::new(&hp).parent() {
            fs::create_dir_all(parent).ok();
        }
        fs::write(&hp, &html).unwrap_or_else(|e| panic!("write {hp}: {e}"));
        eprintln!("Wrote HTML gallery {hp} ({} bytes)", html.len());
    }
}
