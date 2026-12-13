// SPDX-License-Identifier: AGPL-3.0-or-later
// Forma - a 2D technical drawing: lines, filled shapes and text on a sheet, in
// millimetres with y up (as in CAD). Blueprints (core/Blueprint.h) and vector
// pictures of a view are made as one; io/DrawingExport.h writes it as SVG,
// DXF or PDF and paints it (the preview).
#pragma once

#include "HiddenLines.h"
#include "Math.h"
#include "Material.h"

#include <string>
#include <vector>

namespace animus {

// The line types of ISO 128-2 used here, with the widths of the 0.5 mm group.
enum class LineKind {
    Visible,   // 01.2 continuous wide (0.5): visible outlines and edges
    Hidden,    // 02.1 dashed narrow (0.25): hidden outlines and edges
    Thin,      // 01.1 continuous narrow (0.25): dimension, extension and leader lines
    Center,    // 04.1 long-dash dotted narrow (0.25): centre lines
    Frame,     // 01.2 continuous wide (0.7): the drawing frame, the title block's outline
    TitleLine, // 01.1 continuous narrow (0.35): the title block's inner lines
};
double lineWidthMm(LineKind k);
const char* lineLayer(LineKind k); // the layer (DXF) or class (SVG) name

struct DrawingLine {
    std::vector<Vec2> pts;
    LineKind kind = LineKind::Visible;
    bool closed = false;
};

struct DrawingFill {
    std::vector<std::vector<Vec2>> loops; // the outline, then holes (even-odd)
    Color color = Color(0, 0, 0, 1);
    std::string layer = "FILL";
};

struct DrawingText {
    Vec2 at;
    std::string text;
    double height = 3.5;   // mm (ISO 3098: 1.8, 2.5, 3.5, 5, 7, 10)
    double angle = 0;      // degrees, counter-clockwise
    int halign = 0;        // 0 left, 1 centre, 2 right (of `at`)
    int valign = 0;        // 0 baseline, 1 middle, 2 top
    bool bold = false;
    std::string layer = "TEXT";
};

struct Drawing {
    double width = 297, height = 210; // the sheet, mm
    std::string title;
    std::vector<DrawingFill> fills;   // drawn first
    std::vector<DrawingLine> lines;
    std::vector<DrawingText> texts;

    void line(Vec2 a, Vec2 b, LineKind k) { lines.push_back({{a, b}, k, false}); }
    void rect(Vec2 a, Vec2 b, LineKind k) { lines.push_back({{a, {b.x, a.y}, b, {a.x, b.y}}, k, true}); }
    void text(Vec2 at, const std::string& t, double h, int halign = 0, int valign = 0, double angle = 0, bool bold = false) {
        DrawingText d;
        d.at = at, d.text = t, d.height = h, d.halign = halign, d.valign = valign, d.angle = angle, d.bold = bold;
        texts.push_back(d);
    }
};

// A projection as a drawing at a scale (drawing mm per model metre: 1000 is
// 1:1, 20 is 1:50), its lower left corner at `origin` on the sheet.
void addProjection(Drawing& d, const Projection& p, double mmPerMetre, Vec2 origin);

// A picture of the projection alone: a sheet just around it (margin mm), at the
// scale given, or fitted to fitMm across when mmPerMetre is 0.
Drawing projectionDrawing(const Projection& p, double mmPerMetre, double marginMm = 5, double fitMm = 0);

} // namespace animus
