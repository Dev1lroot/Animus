// SPDX-License-Identifier: AGPL-3.0-or-later
// Animus: the engine shared by Forma (the modeller) and Spatia (the game). Its geometry kernel (core/: meshes, solids,
// components, animation, baking, materials, terrain) and its physics (physics/: Jolt Physics underneath) are the
// same behind Forma's tools and Spatia's worlds, so what is made in one behaves the same in the other.
//
// Everything is in namespace animus. Forma's name still reaches it (forma::Mesh is animus::Mesh) so the code that
// grew up calling it forma:: keeps working; new code says animus::.
#pragma once

namespace animus {}
namespace forma {
using namespace animus;
}
