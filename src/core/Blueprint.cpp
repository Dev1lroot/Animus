// SPDX-License-Identifier: AGPL-3.0-or-later
#include "Blueprint.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>

namespace animus {

namespace {

constexpr double kLeftMargin = 20, kMargin = 10;     // ISO 5457: filing margin on the left
constexpr double kTitleW = 180, kTitleH = 36;        // ISO 7200: at most 180 mm wide
constexpr double kDimFirst = 10, kDimNext = 8;       // dimension lines from the outline, and from each other
constexpr double kArrow = 3, kArrowHalf = 0.8;       // ISO 129-1 filled arrowhead, about 15 degrees
constexpr double kGap = 20;                          // between views
constexpr double kLabel = 7;                         // a view's name under it

// DejaVu Sans digits are 0.64 em, the em 1/0.72 of the capital height.
double textWidth(const std::string& t, double h) { return 0.9 * h * (double)t.size(); }

void arrow(Drawing& d, Vec2 tip, Vec2 towardTail) {
    const Vec2 dir = (towardTail - tip);
    const double l = std::sqrt(dir.x * dir.x + dir.y * dir.y);
    if (l < 1e-9) return;
    const Vec2 u = dir * (1.0 / l), n(-u.y, u.x);
    DrawingFill f;
    f.layer = "DIMENSIONS";
    f.loops.push_back({tip, tip + u * kArrow + n * kArrowHalf, tip + u * kArrow - n * kArrowHalf});
    d.fills.push_back(f);
}

// A linear dimension along x (horizontal) between sheet positions x1 < x2:
// extension lines from the outline at y0 to just past the dimension line at yl.
void dimH(Drawing& d, double x1, double x2, double y0, double yl, double metres, double th, bool flip) {
    const double sg = yl >= y0 ? 1 : -1;
    d.line({x1, y0 + sg * 1.5}, {x1, yl + sg * 2}, LineKind::Thin);
    d.line({x2, y0 + sg * 1.5}, {x2, yl + sg * 2}, LineKind::Thin);
    const bool inside = x2 - x1 >= 2 * kArrow + 1.5;
    if (inside) {
        d.line({x1, yl}, {x2, yl}, LineKind::Thin);
        arrow(d, {x1, yl}, {x2, yl});
        arrow(d, {x2, yl}, {x1, yl});
    } else { // no room between: the arrows point in from outside
        d.line({x1 - 2 * kArrow, yl}, {x2 + 2 * kArrow, yl}, LineKind::Thin);
        arrow(d, {x1, yl}, {x1 - 1, yl});
        arrow(d, {x2, yl}, {x2 + 1, yl});
    }
    // A value with no room beside the one before reads on the other side of the line.
    d.text({(x1 + x2) / 2, flip ? yl - 1 - th : yl + 1}, dimensionText(metres), th, 1, 0);
}

// The same along y; the value reads from the right (turned 90 degrees), left of the line.
void dimV(Drawing& d, double y1, double y2, double x0, double xl, double metres, double th, bool flip) {
    const double sg = xl >= x0 ? 1 : -1;
    d.line({x0 + sg * 1.5, y1}, {xl + sg * 2, y1}, LineKind::Thin);
    d.line({x0 + sg * 1.5, y2}, {xl + sg * 2, y2}, LineKind::Thin);
    const bool inside = y2 - y1 >= 2 * kArrow + 1.5;
    if (inside) {
        d.line({xl, y1}, {xl, y2}, LineKind::Thin);
        arrow(d, {xl, y1}, {xl, y2});
        arrow(d, {xl, y2}, {xl, y1});
    } else {
        d.line({xl, y1 - 2 * kArrow}, {xl, y2 + 2 * kArrow}, LineKind::Thin);
        arrow(d, {xl, y1}, {xl, y1 - 1});
        arrow(d, {xl, y2}, {xl, y2 + 1});
    }
    d.text({flip ? xl + 1 + th : xl - 1, (y1 + y2) / 2}, dimensionText(metres), th, 1, 0, 90);
}

// Where the features are along one axis of a view (picture metres): the
// ends of its visible edges, no two closer than minGap, the extremes kept.
std::vector<double> features(const Projection& p, bool alongX, double minGap) {
    std::vector<double> v;
    for (const auto& s : p.segments)
        if (!s.hidden) {
            v.push_back(alongX ? s.a.x : s.a.y);
            v.push_back(alongX ? s.b.x : s.b.y);
        }
    if (v.empty()) return v;
    std::sort(v.begin(), v.end());
    const double lo = v.front(), hi = v.back();
    std::vector<double> out{lo};
    for (double x : v)
        if (x - out.back() >= minGap && hi - x >= minGap) out.push_back(x);
    if (hi - out.back() > 1e-12) out.push_back(hi);
    if (out.size() > 18) out = {lo, hi}; // too many to read: the overall size only
    return out;
}

struct View {
    Projection p;
    std::string name;
    double w = 0, h = 0;                    // mm at the scale
    double left = 0, right = 0, top = 0, bottom = kLabel; // room around it, mm
    Vec2 origin;                            // lower left of the projection on the sheet
    bool alongX = false, alongY = false;    // chains of dimensions
    int xSide = 1, ySide = -1;              // x chain above (+1) or below (-1); y chain right (+1) or left (-1)
    bool overallX = false, overallY = false;
};

double rows(bool chain, bool overall) { return chain || overall ? kDimFirst + (chain && overall ? kDimNext : 0) + 6 : 0; }

void dimensionView(Drawing& d, const View& v, double s) {
    const double minGap = 7.5 / s; // picture metres between features worth a dimension
    auto toX = [&](double x) { return v.origin.x + (x - v.p.mn.x) * s; };
    auto toY = [&](double y) { return v.origin.y + (y - v.p.mn.y) * s; };
    if (v.alongX || v.overallX) {
        const std::vector<double> xs = features(v.p, true, minGap);
        const double edge = v.xSide > 0 ? v.origin.y + v.h : v.origin.y;
        double at = edge + v.xSide * kDimFirst;
        if (v.alongX && xs.size() > 2) {
            double busy[2] = {-1e300, -1e300}; // where the values on each level end
            for (size_t i = 0; i + 1 < xs.size(); ++i) {
                const double x1 = toX(xs[i]), x2 = toX(xs[i + 1]);
                const double tw = textWidth(dimensionText(xs[i + 1] - xs[i]), 2.5), c = (x1 + x2) / 2;
                const int level = c - tw / 2 < busy[0] + 1.5 ? 1 : 0;
                busy[level] = c + tw / 2;
                dimH(d, x1, x2, edge, at, xs[i + 1] - xs[i], 2.5, level == 1);
            }
            at += v.xSide * kDimNext;
        }
        if (v.overallX && xs.size() >= 2) dimH(d, toX(xs.front()), toX(xs.back()), edge, at, xs.back() - xs.front(), 3.5, false);
    }
    if (v.alongY || v.overallY) {
        const std::vector<double> ys = features(v.p, false, minGap);
        const double edge = v.ySide > 0 ? v.origin.x + v.w : v.origin.x;
        double at = edge + v.ySide * kDimFirst;
        if (v.alongY && ys.size() > 2) {
            double busy[2] = {-1e300, -1e300};
            for (size_t i = 0; i + 1 < ys.size(); ++i) {
                const double y1 = toY(ys[i]), y2 = toY(ys[i + 1]);
                const double tw = textWidth(dimensionText(ys[i + 1] - ys[i]), 2.5), c = (y1 + y2) / 2;
                const int level = c - tw / 2 < busy[0] + 1.5 ? 1 : 0;
                busy[level] = c + tw / 2;
                dimV(d, y1, y2, edge, at, ys[i + 1] - ys[i], 2.5, level == 1);
            }
            at += v.ySide * kDimNext;
        }
        if (v.overallY && ys.size() >= 2) dimV(d, toY(ys.front()), toY(ys.back()), edge, at, ys.back() - ys.front(), 3.5, false);
    }
}

std::vector<Vec2> circle(Vec2 c, double r) {
    std::vector<Vec2> pts;
    for (int i = 0; i < 48; ++i) pts.push_back({c.x + r * std::cos(i * kPi / 24), c.y + r * std::sin(i * kPi / 24)});
    return pts;
}

// ISO 5456-2 first angle symbol: a truncated cone, its end view on the right.
void projectionSymbol(Drawing& d, Vec2 c) {
    const double D = 7, dd = 3.5;
    const double x0 = c.x - 11, x1 = c.x - 1;
    d.lines.push_back({{{x0, c.y - dd / 2}, {x1, c.y - D / 2}, {x1, c.y + D / 2}, {x0, c.y + dd / 2}}, LineKind::TitleLine, true});
    d.lines.push_back({circle({c.x + 6, c.y}, D / 2), LineKind::TitleLine, true});
    d.lines.push_back({circle({c.x + 6, c.y}, dd / 2), LineKind::TitleLine, true});
    d.line({x0 - 1.5, c.y}, {c.x + 11, c.y}, LineKind::Center);
    d.line({c.x + 6, c.y - D / 2 - 1.5}, {c.x + 6, c.y + D / 2 + 1.5}, LineKind::Center);
}

void field(Drawing& d, double x, double y, double w, double h, const std::string& label, const std::string& value, double vh,
           bool bold = false) {
    d.rect({x, y}, {x + w, y + h}, LineKind::TitleLine);
    d.text({x + 1, y + h - 1}, label, 1.8, 0, 2);
    if (!value.empty()) d.text({x + 1.5, y + 1.8}, value, vh, 0, 0, 0, bold);
}

// ISO 5457 frame (centring marks, grid zones) and the ISO 7200 title block.
void frameAndTitle(Drawing& d, const BlueprintOptions& o, int sheet, double ratio, const std::string& sheetNo = "1/1") {
    const double W = d.width, H = d.height;
    const double fx0 = kLeftMargin, fy0 = kMargin, fx1 = W - kMargin, fy1 = H - kMargin;
    d.rect({0, 0}, {W, H}, LineKind::Thin); // the trimmed sheet
    d.rect({fx0, fy0}, {fx1, fy1}, LineKind::Frame);
    // Centring marks: from the sheet's edge to 5 mm into the drawing.
    d.line({W / 2 + (fx0 - kMargin) / 2, 0}, {W / 2 + (fx0 - kMargin) / 2, fy0 + 5}, LineKind::Frame);
    d.line({W / 2 + (fx0 - kMargin) / 2, H}, {W / 2 + (fx0 - kMargin) / 2, fy1 - 5}, LineKind::Frame);
    d.line({0, H / 2}, {fx0 + 5, H / 2}, LineKind::Frame);
    d.line({W, H / 2}, {fx1 - 5, H / 2}, LineKind::Frame);
    // Grid zones about 50 mm: numbers along the width from the left, letters down from the top.
    // An even number of zones each way (ISO 5457): the centring marks fall on their borders.
    const int nx = std::max(2, 2 * (int)std::lround((fx1 - fx0) / 100.0)), ny = std::max(2, 2 * (int)std::lround((fy1 - fy0) / 100.0));
    for (int i = 0; i < nx; ++i) {
        const double a = fx0 + (fx1 - fx0) * i / nx, b = fx0 + (fx1 - fx0) * (i + 1) / nx;
        if (i > 0) {
            d.line({a, fy0}, {a, fy0 - 5}, LineKind::Thin);
            d.line({a, fy1}, {a, fy1 + 5}, LineKind::Thin);
        }
        d.text({(a + b) / 2, fy0 - 2.5}, std::to_string(i + 1), 2.5, 1, 1);
        d.text({(a + b) / 2, fy1 + 2.5}, std::to_string(i + 1), 2.5, 1, 1);
    }
    for (int j = 0; j < ny; ++j) {
        const double a = fy1 - (fy1 - fy0) * j / ny, b = fy1 - (fy1 - fy0) * (j + 1) / ny;
        if (j > 0) {
            d.line({fx0, a}, {fx0 - 5, a}, LineKind::Thin);
            d.line({fx1, a}, {fx1 + 5, a}, LineKind::Thin);
        }
        const std::string letter(1, (char)('A' + std::min(j, 25)));
        d.text({fx0 - 2.5, (a + b) / 2}, letter, 2.5, 1, 1);
        d.text({fx1 + 2.5, (a + b) / 2}, letter, 2.5, 1, 1);
    }

    // The title block: legal owner, scale and projection on the left; the document on the right.
    const double x0 = fx1 - kTitleW, y0 = fy0;
    const double lw = 60, rx = x0 + lw;
    field(d, x0, y0 + 18, lw, 18, "Legal owner", o.owner, 3.5, true);
    d.rect({x0, y0}, {x0 + 30, y0 + 18}, LineKind::TitleLine);
    d.text({x0 + 1, y0 + 17}, "Projection", 1.8, 0, 2);
    projectionSymbol(d, {x0 + 15, y0 + 7.5});
    field(d, x0 + 30, y0 + 9, 30, 9, "Scale", scaleText(ratio), 3.5, true);
    field(d, x0 + 30, y0, 30, 9, "Sheet size / unit", std::string(sheetName(sheet)) + "   mm", 2.5);
    // Right part: three rows.
    const double cw = (fx1 - rx) / 3;
    field(d, rx, y0 + 27, cw, 9, "Document type", o.docType, 2.5);
    field(d, rx + cw, y0 + 27, cw, 9, "Document status", o.status, 2.5);
    field(d, rx + 2 * cw, y0 + 27, cw, 9, "Technical reference", "ISO 128 / 129-1 / 5456-2", 1.8);
    field(d, rx, y0 + 18, cw, 9, "Created by", o.author, 2.5);
    field(d, rx + cw, y0 + 18, cw, 9, "Approved by", o.approver, 2.5);
    field(d, rx + 2 * cw, y0 + 18, cw, 9, "Identification number", o.number, 2.5, true);
    const double tw = 2 * cw;
    field(d, rx, y0, tw, 18, "Title", o.title.empty() ? std::string("Drawing") : o.title, 5, true);
    const double sx = rx + tw, sw = cw;
    field(d, sx, y0 + 9, sw * 0.5, 9, "Rev.", o.revision, 2.5);
    field(d, sx + sw * 0.5, y0 + 9, sw * 0.5, 9, "Lang.", o.language, 2.5);
    field(d, sx, y0, sw * 0.62, 9, "Date of issue", o.date, 2.5);
    field(d, sx + sw * 0.62, y0, sw * 0.38, 9, "Sheet", sheetNo, 2.5);
    d.rect({x0, y0}, {fx1, y0 + kTitleH}, LineKind::Frame);
}

struct Layout {
    bool fits = false;
    double fill = 0;
};

} // namespace

const char* sheetName(int s) {
    static const char* n[] = {"A4", "A3", "A2", "A1", "A0"};
    return n[std::clamp(s, 0, 4)];
}

void sheetSize(int s, double& w, double& h) {
    static const double sz[5][2] = {{297, 210}, {420, 297}, {594, 420}, {841, 594}, {1189, 841}};
    s = std::clamp(s, 0, 4);
    w = sz[s][0], h = sz[s][1];
}

const std::vector<double>& standardScales() {
    static const std::vector<double> s = {50, 20, 10, 5, 2, 1, 1.0 / 2, 1.0 / 5, 1.0 / 10, 1.0 / 20, 1.0 / 50, 1.0 / 100,
                                          1.0 / 200, 1.0 / 500, 1.0 / 1000, 1.0 / 2000, 1.0 / 5000, 1.0 / 10000};
    return s;
}

std::string scaleText(double r) {
    char b[32];
    if (r >= 1) std::snprintf(b, sizeof b, "%g:1", std::round(r * 1000) / 1000);
    else std::snprintf(b, sizeof b, "1:%g", std::round(1000 / r) / 1000);
    return b;
}

std::string dimensionText(double metres) {
    const double mm = metres * 1000;
    char b[32];
    if (std::fabs(mm - std::round(mm)) < 0.05) std::snprintf(b, sizeof b, "%.0f", std::round(mm));
    else std::snprintf(b, sizeof b, "%.1f", mm);
    return b;
}

Blueprint makeBlueprint(const Document& doc, const std::vector<ProjectionPart>& parts, const BlueprintOptions& opt) {
    Blueprint bp;
    // The three views of first angle projection, and a pictorial one.
    View front, top, left, iso;
    auto project = [&](View& v, const char* name, bool hidden) {
        ProjectionOptions po;
        namedView(name, po.dir, po.up);
        if (std::string(name) == "iso") po.dir = Vec3(1, 1, -1).normalized();
        po.hidden = hidden;
        v.p = projectHiddenLines(doc, parts, po);
    };
    project(front, "front", opt.hidden);
    project(top, "top", opt.hidden);
    project(left, "left", opt.hidden);
    if (opt.iso) project(iso, "iso", false);
    front.name = "Front view";
    top.name = "Top view";
    left.name = "Left view";
    iso.name = "Isometric view";
    bp.size = Vec3(front.p.mx.x - front.p.mn.x, top.p.mx.y - top.p.mn.y, front.p.mx.y - front.p.mn.y);
    // What each view is dimensioned with (ISO 129-1: chains of the features, then the overall size).
    if (opt.dimensions) {
        front.alongX = front.overallX = true, front.xSide = 1;   // width, above
        front.alongY = front.overallY = true, front.ySide = -1;  // height, on the left
        top.alongY = top.overallY = true, top.ySide = -1;        // depth, on the left
        top.alongX = true, top.xSide = -1;                       // plan features, below
        left.alongX = true, left.xSide = 1;                      // depth features, above
        left.alongY = true, left.ySide = 1;                      // height features, on the right
    }
    for (View* v : {&front, &top, &left}) {
        const double rx = rows(v->alongX, v->overallX), ry = rows(v->alongY, v->overallY);
        (v->xSide > 0 ? v->top : v->bottom) += rx;
        (v->ySide > 0 ? v->right : v->left) += ry;
    }

    // Place the views on a sheet at a scale: false if they (and the title block) do not fit.
    Drawing single;
    auto place = [&](int sheet, double ratio, bool commit) -> Layout {
        Layout L;
        double W, H;
        sheetSize(sheet, W, H);
        const double s = ratio * 1000; // sheet mm per model metre
        for (View* v : {&front, &top, &left, &iso}) {
            v->w = (v->p.mx.x - v->p.mn.x) * s;
            v->h = (v->p.mx.y - v->p.mn.y) * s;
        }
        const double fx0 = kLeftMargin + 4, fy0 = kMargin + 4, fx1 = W - kMargin - 4, fy1 = H - kMargin - 4;
        const double colL = std::max(front.left, top.left);            // dimensions left of the first column
        const double col1 = std::max(front.w, top.w);
        const double row1 = std::max(front.top, left.top) + std::max(front.h, left.h) + std::max(front.bottom, left.bottom);
        const double row2 = top.top + top.h + top.bottom;
        const double totalW = colL + col1 + kGap + left.left + left.w + left.right;
        const double totalH = row1 + kGap + row2;
        if (totalW > fx1 - fx0 || totalH > fy1 - fy0) return L;
        // Centred, unless that puts the plan over the title block: then up and to the left.
        double ox = fx0 + (fx1 - fx0 - totalW) / 2, oy = fy1 - (fy1 - fy0 - totalH) / 2; // oy: the top
        const double tbx = W - kMargin - kTitleW - 5, tby = kMargin + kTitleH + 5;
        auto clashes = [&](double x, double yTop) {
            const double planRight = x + colL + col1, planBottom = yTop - totalH;
            const double sideRight = x + totalW, sideBottom = yTop - row1;
            return (planRight > tbx && planBottom < tby) || (sideRight > tbx && sideBottom < tby);
        };
        if (clashes(ox, oy)) ox = fx0, oy = fy1;
        if (clashes(ox, oy)) return L;
        L.fits = true;
        L.fill = std::max(totalW / (fx1 - fx0), totalH / (fy1 - fy0));
        if (!commit) return L;

        Drawing& d = single;
        d = Drawing();
        d.width = W, d.height = H;
        d.title = opt.title;
        const double row1Base = oy - std::max(front.top, left.top) - std::max(front.h, left.h); // front and left stand on it
        front.origin = {ox + colL, row1Base};
        left.origin = {ox + colL + col1 + kGap + left.left, row1Base};
        top.origin = {ox + colL, oy - row1 - kGap - top.top - top.h};
        for (View* v : {&front, &top, &left}) {
            addProjection(d, v->p, s, v->origin);
            dimensionView(d, *v, s);
            d.text({v->origin.x + v->w / 2, v->origin.y - (v->xSide < 0 ? v->bottom : kLabel) + 1.5}, v->name, 3.5, 1, 0);
        }
        // The isometric view where there is room: right of the side view, or between it and the title block.
        if (opt.iso && !iso.p.empty()) {
            struct Room { double x0, y0, x1, y1; };
            const double sideRight = left.origin.x + left.w + left.right;
            const Room rooms[] = {{sideRight + 10, row1Base - std::max(front.bottom, left.bottom), fx1, oy},
                                  {left.origin.x - left.left, tby + 6, fx1, row1Base - std::max(front.bottom, left.bottom) - 6}};
            for (const Room& r : rooms) {
                const double rw = r.x1 - r.x0, rh = r.y1 - r.y0 - kLabel;
                if (rw < 30 || rh < 30) continue;
                const double iw = (iso.p.mx.x - iso.p.mn.x), ih = (iso.p.mx.y - iso.p.mn.y);
                double si = std::min(s, std::min(rw / iw, rh / ih) * 0.9);
                const bool toScale = si >= s - 1e-9;
                const Vec2 o(r.x0 + (rw - iw * si) / 2, r.y0 + kLabel + (rh - ih * si) / 2);
                addProjection(d, iso.p, si, o);
                d.text({o.x + iw * si / 2, o.y - kLabel + 1.5}, toScale ? iso.name : iso.name + " (not to scale)", 3.5, 1, 0);
                break;
            }
        }
        frameAndTitle(d, opt, sheet, ratio);
        return L;
    };

    // ---- one sheet for each view -------------------------------------------------------------------------------
    // Each view stands alone there, so each is dimensioned both ways (its chain and its overall size).
    std::vector<View> alone = {front, top, left};
    if (opt.dimensions) {
        alone[0].xSide = 1, alone[0].ySide = -1;
        alone[1].xSide = -1, alone[1].ySide = -1;
        alone[2].xSide = 1, alone[2].ySide = 1;
        for (View& v : alone) {
            v.alongX = v.alongY = v.overallX = v.overallY = true;
            v.left = v.right = v.top = 0, v.bottom = kLabel;
            (v.xSide > 0 ? v.top : v.bottom) += rows(true, true);
            (v.ySide > 0 ? v.right : v.left) += rows(true, true);
        }
    }
    // Where a view (w x h with its dimensions around it) can stand: above the title block across the frame, or
    // left of it all the way up. The lower left corner of its box, or false.
    auto roomFor = [&](int sheet, double bw, double bh, Vec2& at) {
        double W, H;
        sheetSize(sheet, W, H);
        const double fx0 = kLeftMargin + 4, fy0 = kMargin + 4, fx1 = W - kMargin - 4, fy1 = H - kMargin - 4;
        const double tbx = W - kMargin - kTitleW - 5, tby = kMargin + kTitleH + 5;
        struct Room { double x0, y0, x1, y1; };
        for (const Room& r : {Room{fx0, tby, fx1, fy1}, Room{fx0, fy0, tbx, fy1}})
            if (bw <= r.x1 - r.x0 && bh <= r.y1 - r.y0) {
                at = Vec2(r.x0 + (r.x1 - r.x0 - bw) / 2, r.y0 + (r.y1 - r.y0 - bh) / 2);
                return true;
            }
        return false;
    };
    auto fitsAlone = [&](int sheet, double ratio) {
        const double s = ratio * 1000;
        Vec2 at;
        for (const View& v : alone)
            if (!roomFor(sheet, v.left + (v.p.mx.x - v.p.mn.x) * s + v.right, v.bottom + (v.p.mx.y - v.p.mn.y) * s + v.top, at)) return false;
        return true;
    };
    auto drawAlone = [&](int sheet, double ratio) {
        const double s = ratio * 1000;
        double W, H;
        sheetSize(sheet, W, H);
        std::vector<View*> pages;
        for (View& v : alone) pages.push_back(&v);
        if (opt.iso && !iso.p.empty()) pages.push_back(&iso);
        const int n = (int)pages.size();
        for (int i = 0; i < n; ++i) {
            View& v = *pages[i];
            Drawing d;
            d.width = W, d.height = H;
            d.title = opt.title;
            double k = s;
            std::string label = v.name;
            if (&v == &iso) {
                // At the drawing's scale where it fits, else as big as the room lets it (and said so).
                const double iw = v.p.mx.x - v.p.mn.x, ih = v.p.mx.y - v.p.mn.y;
                Vec2 at;
                if (!roomFor(sheet, iw * k, ih * k + kLabel, at)) {
                    double lo = 0, hi = k;
                    for (int it = 0; it < 40; ++it) {
                        const double mid = (lo + hi) / 2;
                        (roomFor(sheet, iw * mid, ih * mid + kLabel, at) ? lo : hi) = mid;
                    }
                    k = lo * 0.95;
                    label += " (not to scale)";
                }
            }
            v.w = (v.p.mx.x - v.p.mn.x) * k;
            v.h = (v.p.mx.y - v.p.mn.y) * k;
            Vec2 at;
            roomFor(sheet, v.left + v.w + v.right, v.bottom + v.h + v.top, at);
            v.origin = {at.x + v.left, at.y + v.bottom};
            addProjection(d, v.p, k, v.origin);
            if (&v != &iso) dimensionView(d, v, k);
            d.text({v.origin.x + v.w / 2, v.origin.y - (v.xSide < 0 && &v != &iso ? v.bottom : kLabel) + 1.5}, label, 3.5, 1, 0);
            frameAndTitle(d, opt, sheet, ratio, std::to_string(i + 1) + "/" + std::to_string(n));
            bp.sheets.push_back(std::move(d));
            bp.names.push_back(v.name);
        }
        bp.perView = true;
    };

    const std::vector<double>& scales = standardScales();
    const double biggest = std::max({front.p.mx.x - front.p.mn.x, front.p.mx.y - front.p.mn.y, top.p.mx.y - top.p.mn.y});
    // The sheet and scale for a layout (fit: does a sheet at a scale hold it; fill: how much of it).
    auto choose = [&](const std::function<bool(int, double)>& fit, const std::function<double(int, double)>& fill, int& sheet,
                      double& ratio) {
        auto best = [&](int sh) -> double {
            if (opt.ratio > 0) return fit(sh, opt.ratio) ? opt.ratio : 0;
            for (double r : scales)
                if (fit(sh, r)) return r;
            return 0;
        };
        sheet = -1, ratio = 0;
        if (opt.sheet >= 0) {
            sheet = std::clamp(opt.sheet, 0, 4);
            ratio = best(sheet);
            return ratio > 0;
        }
        // The smallest sheet it reads well on (fills at least about half of it, the largest view 60 mm across).
        for (int sh = 0; sh <= 4 && sheet < 0; ++sh) {
            const double r = best(sh);
            if (r > 0 && fill(sh, r) >= 0.45 && biggest * r * 1000 >= 60) sheet = sh, ratio = r;
        }
        for (int sh = 0; sh <= 4 && sheet < 0; ++sh)
            if (double r = best(sh); r > 0) sheet = sh, ratio = r;
        return sheet >= 0;
    };
    auto singleFit = [&](int sh, double r) { return place(sh, r, false).fits; };
    auto singleFill = [&](int sh, double r) { return place(sh, r, false).fill; };
    auto aloneFill = [&](int sh, double r) {
        double W, H;
        sheetSize(sh, W, H);
        double f = 0;
        for (const View& v : alone)
            f = std::max(f, std::max((v.left + (v.p.mx.x - v.p.mn.x) * r * 1000 + v.right) / (W - kLeftMargin - kMargin),
                                     (v.bottom + (v.p.mx.y - v.p.mn.y) * r * 1000 + v.top) / (H - 2 * kMargin - kTitleH)));
        return f;
    };

    int sheet = -1;
    double ratio = 0;
    bool done = false;
    if (opt.layout != BlueprintOptions::PerView && choose(singleFit, singleFill, sheet, ratio)) {
        place(sheet, ratio, true);
        bp.sheets.push_back(single);
        bp.names.push_back("All views");
        done = true;
    } else if (opt.layout != BlueprintOptions::Single && choose(fitsAlone, aloneFill, sheet, ratio)) {
        drawAlone(sheet, ratio);
        done = true;
    }
    bp.fits = done;
    if (!done) {
        // Too big even so: the front view drawn anyway (over the sheet's edges), the frame and title kept.
        sheet = opt.sheet >= 0 ? std::clamp(opt.sheet, 0, 4) : 4;
        ratio = opt.ratio > 0 ? opt.ratio : scales.back();
        double W, H;
        sheetSize(sheet, W, H);
        Drawing d;
        d.width = W, d.height = H;
        addProjection(d, front.p, ratio * 1000, {kLeftMargin + 10, H / 2});
        frameAndTitle(d, opt, sheet, ratio);
        bp.sheets.push_back(std::move(d));
        bp.names.push_back(front.name);
    }
    bp.sheet = sheet;
    bp.ratio = ratio;
    return bp;
}

} // namespace animus
