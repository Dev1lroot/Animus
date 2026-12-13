// SPDX-License-Identifier: AGPL-3.0-or-later
// Forma - shadow baking: how much of the sun and of the sky reaches each part of every face, worked out once by rays
// and kept as pictures (lightmaps), saved with the model, so a game (Spatia) shows soft shadows and darkened creases
// without working them out each frame.
//
// Every face gets a chart: a grid of texels on its plane (texelsPerMeter of them a metre), packed with the others onto
// square pages. For each texel inside the face: rays to points across the sun's disc (soft shadows: the softness is
// the disc's angular radius), and rays over the half-sphere above it out to skyDistance (ambient occlusion). Its red
// is the share of the sun that reaches it (0 where the face looks away from the sun), its green the share of the sky.
// Everything visible blocks light: components that don't collide too. Texels just outside a face take its edge's. A
// face is baked on the side that faces up (a floor drawn on the ground faces down till turned: its top is its back),
// a wall on its front; both sides show it.
#pragma once

#include "Document.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace animus {

struct BakeChart {
    Id root = kNone;      // the top-level instance it is placed under (kNone: the model's loose geometry)
    Id instance = kNone;  // the instance whose definition's face it is (kNone: loose)
    Id face = kNone;      // the face, in that mesh
    int page = 0;
    // where a world point p is on the page (0..1 each way): ((p - origin) . u, (p - origin) . v)
    Vec3 origin, u, v;
};

struct BakeData {
    Vec3 sun{0, 0, 1};            // towards the sun, as baked (Z up)
    double texelsPerMeter = 8;
    int pageSize = 2048;
    std::vector<std::vector<uint8_t>> pages;   // RGBA, pageSize x pageSize, rows from the top: R sun, G sky
    std::vector<BakeChart> charts;
    uint64_t signature = 0;       // (the geometry it was baked for: bakeSignature; another: it is stale)
    const BakeChart* chart(Id root, Id instance, Id face) const;
};

struct BakeSettings {
    Vec3 sun{0, 0, 1};
    double texelsPerMeter = 8;
    int pageSize = 2048;
    int sunRays = 12;
    double sunSoftness = 1.5;     // degrees: the sun's disc as seen (bigger: softer shadow edges)
    int skyRays = 24;
    double skyDistance = 3;       // metres: how far the sky's rays look for what darkens a crease
    int threads = 0;              // (0: as many as the computer has)
};

// what the shadows depend on: the geometry, what is placed where, shown or hidden
uint64_t bakeSignature(const ModelState& st);
// the bake of a model (none open for editing); progress (0 .. 1) is called now and then and stops it by returning false
bool bakeShadows(const ModelState& st, const BakeSettings& s, BakeData& out, const std::function<bool(double)>& progress = {},
                 std::string* error = nullptr);

} // namespace animus
