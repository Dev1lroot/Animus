// SPDX-License-Identifier: AGPL-3.0-or-later
// Forma - blueprints: a technical drawing of the selection (or the model) the
// way European standards lay it out:
//   * ISO 5457  sheet A4..A0 (landscape), frame 20 mm from the left edge (for
//               filing) and 10 mm from the others, centring marks, grid zones
//   * ISO 5456-2 first angle projection (method E): the view from above drawn
//               below the front view, the view from the left drawn on its right;
//               an isometric view where there is room; the projection symbol
//   * ISO 128-2 line types: visible edges continuous wide, hidden ones dashed
//               narrow, dimension lines continuous narrow
//   * ISO 129-1 dimensions in millimetres: chains of the features and the
//               overall sizes, filled arrowheads, values above the line
//               (readable from the bottom or the right)
//   * ISO 5455  scales 50:1 .. 1:10000 (1, 2, 5 steps), the largest that fits
//   * ISO 7200  title block, 180 mm wide, in the bottom right corner
//   * ISO 3098  lettering heights 1.8 / 2.5 / 3.5 / 5 mm
#pragma once

#include "Drawing.h"

#include <string>

namespace animus {

struct BlueprintOptions {
    std::string title;           // (empty: "Drawing")
    std::string number;          // identification number
    std::string owner;           // legal owner (company, person)
    std::string author;          // created by
    std::string approver;        // approved by
    std::string date;            // date of issue (YYYY-MM-DD)
    std::string revision = "A";
    std::string language = "en";
    std::string docType = "Assembly drawing";
    std::string status = "Released";
    int sheet = -1;              // -1: the smallest sheet the drawing reads well on; 0 A4, 1 A3, 2 A2, 3 A1, 4 A0
    double ratio = 0;            // drawing : real (0.02 is 1:50); 0: the largest standard scale that fits
    // Automatic: all views on one sheet when they fit there, else one sheet for each (a scale too big for one
    // sheet: the "bigger" drawing, each projection on its own page). Single: always one sheet. PerView: always
    // one sheet each (front, top, left, isometric), each dimensioned on its own.
    enum Layout { Automatic, Single, PerView };
    Layout layout = Automatic;
    bool hidden = true;          // hidden edges, dashed
    bool iso = true;             // an isometric view too
    bool dimensions = true;
};

struct Blueprint {
    std::vector<Drawing> sheets; // the pages: one, or one for each view (all the same sheet size and scale)
    std::vector<std::string> names; // what is on each ("Front view", ...; "All views" on a single sheet)
    bool perView = false;
    int sheet = 1;
    double ratio = 1;
    bool fits = true;            // false: even A0 at 1:10000 is too small (or the chosen sheet and scale)
    Vec3 size;                   // the drawn thing's width, depth and height, metres
};

const char* sheetName(int sheet);              // "A4" .. "A0"
void sheetSize(int sheet, double& w, double& h); // landscape, mm
// ISO 5455 scales, largest first (50:1 .. 1:10000), as drawing : real.
const std::vector<double>& standardScales();
std::string scaleText(double ratio);           // "1:50", "2:1", "1:1"
// A length in millimetres as a dimension reads: whole millimetres, else one decimal.
std::string dimensionText(double metres);

Blueprint makeBlueprint(const Document& doc, const std::vector<ProjectionPart>& parts, const BlueprintOptions& opt);

} // namespace animus
