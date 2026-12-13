// SPDX-License-Identifier: AGPL-3.0-or-later
// Forma - the Animator's timeline (like a Flash timeline): layers, each
// moving one component placement, light or camera through keyframes; a
// motion tween between two keyframes moves it smoothly, otherwise it holds.
//
// Frames are numbered from 1. A layer's pose before its first keyframe is that
// keyframe's, after the last one the last one's.
//
// A component turned by hand (the Rotate tool, the API) remembers each turn: its
// axis, the point it turned about and the whole angle, a full turn or more too.
// The keyframe made then keeps them, and a Precise tween replays them exactly,
// about that point, instead of finding the shortest way between the two poses.
#pragma once

#include "Material.h"
#include "Math.h"

#include <string>
#include <vector>

namespace animus {

struct ModelState;
using Id = int32_t;

// One turn made by hand, in the coordinates of the placement (as Instance::xf).
struct HandTurn {
    Vec3 axis = Vec3(0, 0, 1); // unit
    Vec3 pivot;                // a point on the axis
    double angle = 0;          // radians, right-handed about axis; any size (720 degrees: twice round)
};
// Adds a turn to a list: onto the last one when about the same axis line.
void addTurn(std::vector<HandTurn>& turns, const HandTurn& t);
// The turn a rigid transform makes (the shortest one; false if it does not turn).
bool turnOf(const Mat4& m, HandTurn& out);
Mat4 turnMatrix(const HandTurn& t, double fraction = 1);

struct TimelineKey {
    // How a tween goes from this keyframe to the next.
    enum Transition {
        Smooth,  // position and rotation blended separately, rotation the shortest way
        Precise, // replays the turns made by hand about their own points and by their whole angles;
                 // without any, turns about one fixed axis (a hinge stays put)
    };
    enum Easing { Linear, EaseIn, EaseOut, EaseInOut };
    int frame = 1;
    bool tween = true; // motion tween from this keyframe to the next one
    Transition transition = Precise;
    Easing easing = Linear;
    // Component placement: the turns made by hand from the keyframe before to this one.
    std::vector<HandTurn> turns;
    // Component placement: its transform.
    Mat4 xf;
    // Light or camera.
    Vec3 pos, target;
    Color color;
    double intensity = 0, range = 0, cone = 0, fov = 0;
    bool enabled = true;
};

struct TimelineLayer {
    enum Kind { Instance, Object };
    std::string name;
    Kind kind = Instance;
    Id target = -1;      // instance or scene object id
    bool locked = false; // its keyframes cannot be changed
    Color color = Color(0.3f, 0.6f, 1.0f);
    std::vector<TimelineKey> keys; // sorted by frame, one per frame
    // Keyframe at exactly this frame (index), or -1.
    int keyAt(int frame) const;
    // The keyframe at or before frame (index), or -1 (also when before the first).
    int keyBefore(int frame) const;
};

struct Timeline {
    double fps = 24;
    int length = 120; // frames shown (grows with the last keyframe)
    std::vector<TimelineLayer> layers;
    int lastKeyFrame() const;
};

// Whether a layer's target still exists.
bool layerTargetAlive(const ModelState& st, const TimelineLayer& l);
// The target's current pose as a keyframe at `frame` (tween as given).
TimelineKey captureKey(const ModelState& st, const TimelineLayer& l, int frame, bool tween = true);
// The layer's pose at a (fractional) frame; false if it has no keyframes.
bool evaluateLayer(const TimelineLayer& l, double frame, TimelineKey& out);
// Puts the target in the pose; returns true if anything changed.
bool applyKey(ModelState& st, const TimelineLayer& l, const TimelineKey& k);
// Poses every layer at the frame. Not while a component is open (its
// contents then hold world coordinates). Returns true if anything moved.
bool applyTimeline(ModelState& st, double frame);
// The pose stored in k differs from the target's current pose.
bool keyDiffers(const ModelState& st, const TimelineLayer& l, const TimelineKey& k);
// Inserts or replaces a keyframe; keeps the order. Returns its index.
int setKey(TimelineLayer& l, const TimelineKey& k);
// Keys the target's pose at the frame, with the turns made by hand since the timeline last posed it (which
// are then used up): on top of a keyframe already there, or, between two, after the part of the next
// one's turns already made. The span settings (tween, transition, easing) are the keyframe before's.
int recordKey(ModelState& st, TimelineLayer& l, int frame);
// The tween's progress, eased.
double easeTween(TimelineKey::Easing e, double t);
// The Precise way from a to b, with the turns made between them.
Mat4 preciseTransform(const Mat4& a, const Mat4& b, const std::vector<HandTurn>& turns, double t);
const char* transitionName(TimelineKey::Transition t);
const char* easingName(TimelineKey::Easing e);
bool transitionFromName(const std::string& s, TimelineKey::Transition& out);
bool easingFromName(const std::string& s, TimelineKey::Easing& out);
// Transform part way between two (with rotation, scale and position blended
// separately, so a turning component does not shrink on the way).
Mat4 interpolateTransform(const Mat4& a, const Mat4& b, double t);

} // namespace animus
