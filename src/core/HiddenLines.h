// SPDX-License-Identifier: AGPL-3.0-or-later
// Forma - hidden line projection: the model (or part of it) seen along one
// direction in parallel projection, as 2D line segments marked visible or
// hidden, exactly (each edge split where faces in front of it start and end
// covering it). Optionally the visible faces too, as flat-shaded polygons
// back to front, for a picture rather than a line drawing.
//
// What it is for: blueprints (core/Blueprint.h), vector pictures of a view
// (SVG, DXF, PDF), plans made from the 3D model.
#pragma once

#include "Document.h"

#include <vector>

namespace animus {

// A part of the model to project: a mesh placed by xf (definition -> world),
// all of it, or only the faces and edges listed.
struct ProjectionPart {
    const Mesh* mesh = nullptr;
    Mat4 xf;
    bool all = true;
    std::vector<Id> faces, edges; // (when !all) the faces' own edges come with them
};

// The selection's parts in world coordinates (components with everything
// inside them; faces and edges of the open mesh), or the whole visible model
// when nothing is selected (or wholeModel).
std::vector<ProjectionPart> projectionParts(const Document& doc, bool wholeModel = false);

struct Projection {
    struct Segment {
        Vec2 a, b;
        bool hidden = false;
    };
    struct Polygon {
        std::vector<std::vector<Vec2>> loops; // the outline, then its holes
        Color color;
    };
    std::vector<Segment> segments;  // in metres, x to the right and y up on the picture
    std::vector<Polygon> faces;     // (with faces) back to front, each lit by its normal
    Vec2 mn, mx;                    // bounds of everything projected
    bool empty() const { return segments.empty() && faces.empty(); }
};

struct ProjectionOptions {
    Vec3 dir{0, 1, 0}; // the direction looked along (from the eye into the model)
    Vec3 up{0, 0, 1};  // up on the picture (straight down or up: +Y instead)
    bool hidden = true;  // the hidden pieces of edges too (dashed in a drawing)
    bool faces = false;  // the visible faces as filled polygons
};

// Right and up on the picture for a view direction (up adjusted to be square to it).
void projectionAxes(const Vec3& dir, const Vec3& upHint, Vec3& right, Vec3& up);

Projection projectHiddenLines(const Document& doc, const std::vector<ProjectionPart>& parts, const ProjectionOptions& opt);

// The named views of a parallel projection: front (looking along +Y at the
// side facing -Y), back, left (looking along +X), right, top, bottom, iso.
// False for another name.
bool namedView(const std::string& name, Vec3& dir, Vec3& up);

} // namespace animus
