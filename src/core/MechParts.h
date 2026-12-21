// SPDX-License-Identifier: AGPL-3.0-or-later
// Forma - standard engineering parts: ISO metric fasteners (screws, bolts,
// threaded rods, nuts, washers) and involute gears (spur gears, racks).
//
// The sizes come from the standards' nominal dimensions (tables below), not
// from stored models: each part is generated from its size. Fasteners are
// built as a closed blank (a head and a round shank, or a nut with a round
// hole at the thread's minor diameter) and then threaded by the Screw Thread
// algorithm with the ISO 60° profile, so a screw and a nut of the same size
// and pitch mate (both at the basic profile, no clearance).
//
// Every part is a closed solid standing on the ground (lowest point z = 0),
// centred on the Z axis; screws stand on their tip with the head on top,
// gears and racks lie flat with their teeth in the XY plane.
#pragma once

#include "Mesh.h"

#include <string>
#include <vector>

namespace animus {

// One ISO metric thread size and the parts made for it. Millimetres.
struct MetricSize {
    const char* name;        // "M6"
    double d;                // nominal (major) diameter
    double pitch;            // coarse pitch (ISO 261/262)
    double finePitch;        // the usual fine pitch
    double nutS, nutM;       // hex nut ISO 4032 (M1, M1.2: DIN 934): across flats, height
    double headK;            // hex head screw ISO 4017: head height (across flats = nutS)
    double capDk, capKey;    // socket head cap screw ISO 4762: head diameter, hex key (head height = d)
    double cskDk, cskKey;    // countersunk socket screw ISO 10642: head diameter (90°), hex key
    double sqS, sqM;         // square nut DIN 557 (sizes outside M5–M16: approximate)
    double washD1, washD2, washH; // plain washer ISO 7089 (M1, M1.2: approximate)
};
const std::vector<MetricSize>& metricSizes();
int metricSizeIndex(const std::string& name); // -1 if unknown

// Lengths screws are sold in (ISO 888 preferred lengths), millimetres.
const std::vector<double>& standardScrewLengths();

// ISO 60° basic thread: depth of the thread from crest to root (5H/8).
double metricThreadDepth(double pitch);

enum class FastenerKind {
    HexBolt,      // ISO 4017 hex head screw (fully threaded)
    SocketCap,    // ISO 4762 socket head cap screw
    Countersunk,  // ISO 10642 countersunk socket screw
    ThreadedRod,  // DIN 976 stud
    HexNut,       // ISO 4032
    SquareNut,    // DIN 557
    Washer,       // ISO 7089
};
constexpr int kFastenerKindCount = 7;
const char* fastenerKindName(FastenerKind k);
const char* fastenerStandard(FastenerKind k);
bool fastenerHasLength(FastenerKind k);
bool fastenerHasThread(FastenerKind k);

struct FastenerParams {
    FastenerKind kind = FastenerKind::HexBolt;
    int size = 0;            // index into metricSizes()
    double length = 0.02;    // screws, rods: under the head (countersunk: overall), meters
    bool finePitch = false;
    bool thread = true;      // model the thread (else a plain shank or hole, much lighter)
    bool leftHand = false;
    int segments = 36;       // pieces around round surfaces
};

// Builds the part into `out` (which should be empty). `name` gets a
// descriptive name such as "Hex Bolt M6×30". Returns false (and explains in
// `err`) for bad parameters.
bool buildFastener(const FastenerParams& p, Mesh& out, std::string* name = nullptr, std::string* err = nullptr);

// ---- gears --------------------------------------------------------------------

// ISO 54 module series (millimetres), first choice and second choice mixed.
const std::vector<double>& standardModules();

enum class GearKind { Spur, Rack, Bevel };

struct GearParams {
    GearKind kind = GearKind::Spur;
    double module = 0.001;      // meters: pitch diameter = module × teeth
    int teeth = 20;
    double pressureAngle = 20;  // degrees (ISO 53: 20)
    double faceWidth = 0.008;   // thickness of the gear, meters
    double bore = 0.005;        // spur: diameter of the shaft hole (0 = none), meters
    double rackHeight = 0;      // rack: bottom to pitch line (0 = 3 × module), meters
    double backlash = 0;        // meters, taken off each tooth's thickness at the pitch line
    int flankSteps = 6;         // pieces of each involute flank
    int boreSegments = 32;
    // Bevel: the teeth of the gear it meshes with (shafts at 90°; the same
    // count makes a 45° miter pair). faceWidth is then measured along the
    // cone, 0 = a third of the cone distance.
    int mateTeeth = 0;
    // Spur gears and racks: how deep the teeth are, as a share of the standard tooth (1 × module above the pitch
    // line, 1.25 × module below). Under 1 makes stub teeth, stronger and easier to print; gears that mesh need the
    // same. Bevel gears are always standard.
    double toothDepth = 1;
    // Spur gears: teeth along a helix at this angle to the axis, degrees (0: straight; + right hand, - left hand).
    // The module and the tooth outline are then those of the end face (transverse), so a helical gear is as big as
    // a straight one of the same module and teeth; pressureAngle is in the plane square to the teeth (normal).
    // Gears on parallel shafts mesh with the same angle of the other hand.
    double helixAngle = 0;
};

struct GearInfo {
    double pitchDiameter = 0, outsideDiameter = 0, rootDiameter = 0, baseDiameter = 0; // meters (spur)
    double pitch = 0;           // circular pitch π·m, meters
    double length = 0;          // rack: length, meters
    bool undercut = false;      // spur: too few teeth for the pressure angle (real hobbed gears get undercut)
    double coneAngle = 0;       // bevel: pitch cone half-angle, degrees
    double coneDistance = 0;    // bevel: apex to the large end along the pitch cone, meters
    double faceWidth = 0;       // bevel: tooth length along the cone, meters
};

// A bevel gear's cones (meters, radians), in its own coordinates: axis Z, the
// large end on the ground, the apex up at apexHeight.
struct BevelGeometry {
    double coneAngle = 0, pitchRadius = 0, coneDistance = 0, faceWidth = 0, apexHeight = 0;
};
BevelGeometry bevelGeometry(const GearParams& p);

// The outline of a spur gear (CCW, centred on the origin, in meters) with a
// flag per point for whether the outline turns smoothly there.
std::vector<Vec2> spurGearOutline(const GearParams& p, std::vector<char>* smooth = nullptr, GearInfo* info = nullptr,
                                  std::string* err = nullptr);

bool buildGear(const GearParams& p, Mesh& out, std::string* name = nullptr, GearInfo* info = nullptr,
               std::string* err = nullptr);

// Sizing by eye: gears of one module and pressure angle all mesh, so a gear
// set keeps those and only the size changes, the tooth count following it.
// Teeth of a spur gear whose pitch diameter comes closest to `diameter`
// (at least 6), and of a rack closest to `length` long (at least 1).
int gearTeethForDiameter(double module, double diameter);
int rackTeethForLength(double module, double length);
// Distance between the centres of two meshing spur gears (meters).
double gearCentreDistance(double module, int teethA, int teethB);

// Where `b` goes to mesh with `a`, in a's own coordinates (as buildGear
// makes them): a second spur gear to the right (+X) of a spur gear, turned so
// a tooth of one sits in a gap of the other; a rack under a spur gear; a spur
// gear on top of a rack, over the tooth nearest its middle; a bevel gear's mate
// on a shaft at right angles (along +X), the cones' apexes together. False
// when the two cannot mesh (different module or pressure angle, two racks, a
// bevel gear with anything but the mate it was made for).
bool gearMeshPlacement(const GearParams& a, const GearParams& b, Mat4& out, std::string* err = nullptr);

// A thread's shape: its pitch and depth (meters), the flanks' angle to the square of the axis (degrees: 15 for a
// trapezoidal ISO 2904 thread, 20 for a worm), where its pitch line is (share of the depth from the root: there
// ridge and groove are equally wide), its starts and hand, and where it begins (in pitches along Z).
struct ThreadForm {
    double pitch = 0.002, depth = 0.001;
    double flankAngle = 15, pitchLine = 0.5;
    int starts = 1;
    bool leftHand = false;
    double phase = 0;
};
bool threadFormOk(const ThreadForm& t, std::string* err = nullptr);
// Where a groove's middle is along one pitch (share of the pitch, as `phase` counts it), at angle 0.
double threadGapCentre(const ThreadForm& t);

// One piece of a round part along Z: a plain round of `radius`, gear teeth (a spur gear's outline, helical if it
// says so, turned by `phase` radians at z = 0), or a thread (its crests at `radius`). `sides`: pieces round a
// plain piece or a thread.
struct ShaftPiece {
    enum Kind { Plain, Gear, Thread };
    Kind kind = Plain;
    double z0 = 0, z1 = 0;
    double radius = 0;
    int sides = 48;
    GearParams gear;
    double phase = 0;
    ThreadForm thread;
};
// Builds the pieces, one after the other along Z, as one closed solid with a hole of `bore` radius all through
// (0: none). Where two pieces meet, what of either stands out beyond the other gets a flat end.
bool buildShaft(const std::vector<ShaftPiece>& pieces, double bore, int boreSides, Mesh& out, std::string* err = nullptr);

// A round part with teeth where it meets other gears: the spur gear `p` along Z from 0 to `length`, toothed only
// within `bands` (Z ranges; empty: all along) and between them a plain round shaft of `shaftRadius` with
// `shaftSides` sides, which keeps the part as it was there. p.bore runs all through; p.faceWidth is not used.
// Tooth 0 points along +X, as in buildGear.
bool buildToothedShaft(const GearParams& p, double length, const std::vector<std::pair<double, double>>& bands,
                       double shaftRadius, int shaftSides, Mesh& out, GearInfo* info = nullptr, std::string* err = nullptr);

} // namespace animus
