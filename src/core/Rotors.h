// SPDX-License-Identifier: AGPL-3.0-or-later
// Forma - bladed rotors from parameters: propellers (marine, aircraft), axial
// fans, mixer turbines (pitched-blade, Rushton) and centrifugal impellers
// (open, semi-open, closed).
//
// Axial rotors have helicoidal blades: each blade section lies on a cylinder
// of radius r, its chord along the helix of the pitch (constant pitch: the
// angle is atan(P / 2πr)), or at one angle (mixer turbines). The outline
// (chord along the span), skew, rake and the section (flat plate, ogival,
// cambered airfoil) follow the kind. Centrifugal impellers have blades in the
// plane, curved from the inlet angle β1 to the outlet angle β2 (measured from
// the tangent: 90° radial, below backward-curved, above forward-curved),
// between a back disc and, for a closed impeller, a front shroud.
//
// Every rotor is one closed solid (the blades are united with the hub), axis
// Z, centred on it, the lowest point on the ground (z = 0). Right-hand rotors
// turn counter-clockwise seen from above (+Z): a propeller then pushes along
// +Z (it moves towards +Z), an impeller draws in at the top (its eye) and
// throws out at the rim.
#pragma once

#include "Mesh.h"

#include <string>

namespace animus {

enum class RotorKind {
    MarinePropeller,      // wide, skewed blades, ogival sections, a boss cap aft
    AircraftPropeller,    // slender twisted blades, airfoil sections, a spinner
    AxialFan,             // many wide blades on a large hub, sheet or airfoil
    PitchedBladeTurbine,  // mixer: flat blades at one angle (90°: a paddle)
    RushtonTurbine,       // mixer: flat radial blades on a disc
    CentrifugalImpeller,  // pump/blower: curved blades on a back disc
};
constexpr int kRotorKindCount = 6;
const char* rotorKindName(RotorKind k);
bool rotorIsAxial(RotorKind k); // helicoidal blades (the first four kinds)

enum class BladeSection {
    Flat,     // a plate of even thickness (sheet metal)
    Ogival,   // flat face, circular-arc back (marine)
    Airfoil,  // cambered airfoil (NACA four-digit thickness)
};

enum class HubNose {
    None,     // a plain cylinder
    Spinner,  // a rounded cone at the front (+Z)
    BossCap,  // a rounded cone at the back (the bottom)
};

enum class ImpellerShroud {
    Open,     // blades on the hub alone
    SemiOpen, // blades on a back disc
    Closed,   // blades between a back disc and a front shroud with an eye
};

struct RotorParams {
    RotorKind kind = RotorKind::MarinePropeller;
    int blades = 3;
    bool leftHand = false;
    // Sizes in meters, angles in degrees.
    double diameter = 0.2;
    double hubDiameter = 0.04;
    double hubLength = 0.05;
    double bore = 0.012;          // the shaft hole (0 = none)
    HubNose nose = HubNose::BossCap;

    // Axial rotors
    double pitch = 0.18;          // advance per turn (constant-pitch kinds)
    double bladeAngle = 45;       // pitched-blade turbine: from the plane of rotation
    double bladeWidth = 0.07;     // the widest chord
    double skew = 20;             // tip skewed back against the turn, about the axis
    double rake = 0;              // tips leaning aft (towards -Z)
    double rootThickness = 0.008; // section thickness at the root
    double tipThickness = 0.002;  // ... and at the tip
    double camber = 0.02;         // airfoil camber, of the chord
    BladeSection section = BladeSection::Ogival;
    bool ducted = false;          // a ring around the tips (fans, Kort nozzle)
    double ductLength = 0;        // 0 = as long as the blades reach along the axis
    double ductThickness = 0;     // 0 = 3% of the diameter

    // Centrifugal impellers (and Rushton: blade height = outletWidth)
    ImpellerShroud shroud = ImpellerShroud::Closed;
    double inletDiameter = 0.08;  // where the blades start (the eye)
    double inletWidth = 0.025;    // blade height at the inlet (b1)
    double outletWidth = 0.012;   // ... at the rim (b2)
    double inletAngle = 30;       // β1
    double outletAngle = 25;      // β2
    bool splitters = false;       // a short blade between each two
    double bladeThickness = 0.003;
    double discThickness = 0.004;

    // Pieces
    int segments = 48;            // around the hub and discs
    int spanSteps = 12;           // along each blade
    int chordSteps = 10;          // across each blade (each side)
};

// Typical proportions of a kind at a diameter (meters).
RotorParams rotorDefaults(RotorKind kind, double diameter);

struct RotorInfo {
    double pitchRatio = 0;      // axial: P / D (at 0.7 R for constant angle)
    double areaRatio = 0;       // axial: blade area (developed) / disc area
    double tipAngle = 0;        // axial: blade angle at the tip, degrees
    double rootAngle = 0;       // axial: at the hub
    double height = 0;          // overall along the axis, meters
    double outletAngle = 0;     // centrifugal: β2 as built
    double wrapAngle = 0;       // centrifugal: how far round a blade turns, degrees
};

// Builds the rotor into `out` (which should be empty). `name` gets a name such
// as "Marine Propeller 3×Ø200 P180". Returns false (and explains in `err`) for
// bad parameters.
bool buildRotor(const RotorParams& p, Mesh& out, std::string* name = nullptr, RotorInfo* info = nullptr,
                std::string* err = nullptr);

} // namespace animus
