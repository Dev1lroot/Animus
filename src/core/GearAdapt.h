// SPDX-License-Identifier: AGPL-3.0-or-later
// Forma - Make Gears from Selected: round parts that touch become gears that mesh.
//
// Select plain round parts (cylinders, rods, discs, tubes: components made of a
// circle pushed/pulled, with or without a hole through it). Parts on parallel
// axes whose sides touch, or nearly, are made into spur gears of one tooth
// size: each keeps its size (its outside becomes the pitch circle, where gears
// roll on each other, rounded to whole teeth), its length and its hole, and
// gets teeth only where it meets another part (or all along, if asked). One
// part of each touching group stays put (the one with most teeth); the others
// move at most a little, square to their axis, to the exact distance, and turn
// about their axis so every tooth sits in a gap of the other gear.
//
// Parts can also be given a role: a rod at right angles to a disc, its side touching the disc's rim, becomes a
// worm (a threaded rod) and a worm wheel (a slanted-tooth gear) - one turn of the worm turns the wheel one tooth.
// A rod given the lead screw role gets a trapezoidal thread all along, except where it meets gears, which turn it:
// a nut on it then travels one lead per turn. Gears on parallel axes can have slanted (helical) teeth.
//
// Planning (planGears) changes nothing and says what would happen: the teeth,
// the turning ratios, what moves and by how much, and which tooth sizes fit
// with nothing moving at all. applyGears then rebuilds the parts' definitions
// and moves their placements.
#pragma once

#include "Document.h"
#include "MechParts.h"

#include <map>
#include <set>
#include <string>
#include <vector>

namespace animus {

// A plain round solid found in a mesh, in that mesh's coordinates.
struct RoundShape {
    Vec3 base;            // the centre of one end, on the axis
    Vec3 axis;            // unit: from base to the other end
    Vec3 ref;             // unit, square to the axis: where tooth 0 will point
    double length = 0;
    double radius = 0;
    double bore = 0;      // radius of the hole along the axis (0: none)
    int sides = 0;        // pieces round its outside
};
// False (and why, in plain words) when the mesh is not a plain cylinder or tube.
bool findRoundShape(const Mesh& m, RoundShape& out, std::string* why = nullptr);

// What a part becomes.
enum class GearRole {
    Auto,      // a gear; a worm or a worm wheel where it meets a part at right angles (the slimmer one is the worm)
    Gear,      // a gear (a worm wheel where a worm meets it)
    Worm,      // a threaded rod turning a wheel at right angles to it
    WormWheel, // the wheel a worm turns
    LeadScrew, // a rod with a trapezoidal thread, turned by the gears it meets
    Leave,     // left as it is
};
const char* gearRoleName(GearRole r);    // "auto", "gear", "worm", "wheel", "leadscrew", "leave"
bool gearRoleFromName(const std::string& s, GearRole& r);

struct GearUpOptions {
    double module = 0;         // tooth size, meters (0: the best one that fits)
    double depth = 1;          // tooth depth as a share of the standard one (GearParams::toothDepth)
    double pressureAngle = 20; // degrees
    double backlash = 0;       // meters
    bool wholeLength = false;  // teeth all along each part, not only where it meets another
    int flankSteps = 6;
    double reach = 0.3;        // sides this far apart (a share of the smaller radius) still count as touching
    double helixAngle = 0;     // slanted teeth on gears on parallel axes, degrees (0: straight; up to 45)
    int wormStarts = 1;        // threads side by side on a worm: the wheel turns this many teeth per turn of it
    bool leftHand = false;     // worms and lead screws threaded the other way
    double leadPitch = 0;      // a lead screw's thread pitch, meters (0: the ISO 2904 one for its diameter)
    int leadStarts = 1;        // threads side by side on a lead screw: it travels starts × pitch per turn
    std::map<Id, GearRole> roles; // by instance (not there: Auto)
};

// A stretch along a part with teeth or a worm's thread.
struct GearUpBand {
    double z0 = 0, z1 = 0;     // its definition's Z, from the base
    bool worm = false;         // a worm's thread (else gear teeth)
    double helix = 0;          // gear teeth: slant in the model, degrees (+ right hand)
    int with = -1;             // the part it meets
};

struct GearUpPart {
    Id instance = kNone, def = kNone;
    std::string name;
    RoundShape shape;          // in its definition's coordinates
    double scale = 1;          // its placement's scale across the axis
    Vec3 base, axis;           // in the model (at the level being edited), before moving
    double radius = 0, length = 0;
    bool round = false;        // false: not a round part (why: in `why`)
    std::string why;
    GearRole asked = GearRole::Auto; // the role it was given
    GearRole role = GearRole::Gear;  // what it becomes (Leave: nothing)
    bool mirrored = false;     // placed mirrored (its definition's threads and slants go the other way)
    double axialScale = 1;     // its placement's scale along the axis
    int group = -1;            // touching group (-1: touches none)
    bool anchor = false;       // the part of its group that stays put
    int teeth = 0;             // gear teeth (a worm, a lead screw: where gears meet it; 0: none)
    double pitchRadius = 0;    // meters, in the model
    int starts = 0;            // a worm's or a lead screw's threads
    double pitch = 0, lead = 0; // their pitch and lead (travel per turn), meters
    double leadAngle = 0;      // a worm's thread slant from square to its axis, degrees
    Vec3 move;                 // the placement moves this much
    double turn = 0;           // and turns this much about its axis (radians)
    int driver = -1;           // the part it is turned by (the anchor: -1)
    double speed = 1;          // turns per turn of its group's anchor, about its own axis (negative: the other way)
    std::vector<GearUpBand> bands; // where along it the teeth and worm threads go (merged with its copies')
    std::vector<ShaftPiece> pieces; // what its definition is rebuilt from (in the definition's own size)
    GearParams gear;           // its (first) teeth, in the definition's size (kind Spur, teeth 0: none)
};

struct GearUpPair {
    int a = -1, b = -1;        // parts
    double distance = 0;       // between the axes now
    double target = 0;         // between the axes as gears
    bool meshes = true;        // false: a loop of gears that cannot all mesh
    bool worm = false;         // a worm (part `a`) and its wheel (`b`), at right angles
};

struct GearUpPlan {
    double module = 0;
    std::vector<GearUpPart> parts;
    std::vector<GearUpPair> pairs;
    std::vector<std::string> notes;       // plain words on what is left out or worth knowing
    std::vector<double> fitting;          // standard tooth sizes (standardModules, meters) with which nothing moves
    std::vector<double> possible;         // standard tooth sizes that work at all (some may move parts)
    double largestMove = 0;               // meters
};

// What making the instances into gears would do. False only when it cannot be done at all (err says why):
// nothing round, or nothing touching.
bool planGears(const ModelState& st, const std::set<Id>& instances, const GearUpOptions& o, GearUpPlan& plan,
               std::string* err = nullptr);
// Does it: rebuilds the definitions and moves and turns the placements. On failure nothing changes.
bool applyGears(ModelState& st, const GearUpPlan& plan, std::string* err = nullptr);

} // namespace animus
