// SPDX-License-Identifier: AGPL-3.0-or-later
// A closed skin round any heap of triangles (open, overlapping, full of holes): Solidify's way out when there is
// nothing left to repair. The skin is a closed manifold however bad the triangles are.
#pragma once

#include "Math.h"

#include <array>
#include <vector>

namespace animus {

struct Skin {
    std::vector<Vec3> verts;
    std::vector<std::array<int, 3>> tris;   // counter-clockwise seen from outside
    std::vector<int> from;                  // each one's nearest triangle of the input (-1: none near, over an opening)
};

struct WrapParams {
    int detail = 128;       // grid cells along the longest side
    double openings = 4;    // openings up to this many cells across are closed over
};

// The concave skin: what a ball as wide as `openings` cells, rolled round the outside, can touch, drawn tight onto
// the surface (its edges kept sharp) and simplified where it is flat. Single sheets become very thin plates. False:
// nothing to wrap. limited: the grid was made coarser, to fit in memory.
bool wrapTriangles(const std::vector<std::array<Vec3, 3>>& tris, const WrapParams& p, Skin& out, bool* limited = nullptr);
// The convex one: the hull of the points. False: they lie in a plane.
bool convexSkin(const std::vector<Vec3>& points, Skin& out);
// Every edge has two triangles, walked in opposite directions, and every corner one ring of them.
bool closedSkin(const Skin& s);

} // namespace animus
