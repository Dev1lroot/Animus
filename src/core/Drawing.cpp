// SPDX-License-Identifier: AGPL-3.0-or-later
#include "Drawing.h"

#include <algorithm>

namespace animus {

double lineWidthMm(LineKind k) {
    switch (k) {
    case LineKind::Visible: return 0.5;
    case LineKind::Frame: return 0.7;
    case LineKind::TitleLine: return 0.35;
    default: return 0.25;
    }
}

const char* lineLayer(LineKind k) {
    switch (k) {
    case LineKind::Visible: return "VISIBLE";
    case LineKind::Hidden: return "HIDDEN";
    case LineKind::Thin: return "DIMENSIONS";
    case LineKind::Center: return "CENTER";
    case LineKind::Frame: return "FRAME";
    case LineKind::TitleLine: return "TITLEBLOCK";
    }
    return "0";
}

void addProjection(Drawing& d, const Projection& p, double s, Vec2 origin) {
    auto at = [&](const Vec2& q) { return Vec2(origin.x + (q.x - p.mn.x) * s, origin.y + (q.y - p.mn.y) * s); };
    for (const Projection::Polygon& f : p.faces) {
        DrawingFill fill;
        fill.color = f.color;
        for (const auto& L : f.loops) {
            fill.loops.emplace_back();
            for (const Vec2& q : L) fill.loops.back().push_back(at(q));
        }
        d.fills.push_back(std::move(fill));
    }
    // Hidden lines first: the visible ones are drawn over them.
    // Pieces shorter than a line is wide (an edge peeking past a corner) would print as dots: left out.
    const double minLen = 0.3 / s;
    for (bool hidden : {true, false})
        for (const Projection::Segment& sg : p.segments) {
            const Vec2 v = sg.b - sg.a;
            if (sg.hidden == hidden && v.x * v.x + v.y * v.y >= minLen * minLen) d.line(at(sg.a), at(sg.b), hidden ? LineKind::Hidden : LineKind::Visible);
        }
}

Drawing projectionDrawing(const Projection& p, double s, double margin, double fitMm) {
    const double w = std::max(p.mx.x - p.mn.x, 1e-9), h = std::max(p.mx.y - p.mn.y, 1e-9);
    if (s <= 0) s = (fitMm > 0 ? fitMm : 200.0) / std::max(w, h);
    Drawing d;
    d.width = w * s + 2 * margin;
    d.height = h * s + 2 * margin;
    addProjection(d, p, s, Vec2(margin, margin));
    return d;
}

} // namespace animus
