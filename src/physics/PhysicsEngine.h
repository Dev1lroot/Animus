// SPDX-License-Identifier: AGPL-3.0-or-later
// Animus - the physics engine behind Forma's Game Mode and Spatia's worlds, on Jolt Physics (Jorrit Rouwe and
// contributors, MIT licence: github.com/jrouwe/JoltPhysics), stepped at a fixed rate on a pool of its own threads.
//
// It knows bodies, not what they are to the program: each by the caller's key, its shape built from triangles once
// (by a name), and how it moves:
//   Fixed      never moves; its triangles exactly (or its moving shape)
//   Dynamic    falls, rolls, slides, bounces, is knocked: a sphere where its points are round, a box where they fill
//              their box, else the hull round them (the moving shape)
//   Kinematic  moved from outside (a hand, a script, an animation): it goes where it is put over the time that took,
//              so what it meets is hit as hard as it moved
// and two layers: Solid (meets what moves on its own) and Player (a body or a hand: pushes what moves on its own,
// nothing else, and is never pushed). Only Dynamic bodies meet anything: two fixed things never collide.
//
// Up is against gravity, whichever axis that is (Spatia: Y, Forma: Z): a floor without end, water's surface and a
// capsule stand along it. Rolling resistance (a rolled ball stops), water (a light body floats, a heavy one sinks)
// and a body fallen out of the world (back where it was put) are the engine's, the same in both programs.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace animus {

struct PVec {
    float x = 0, y = 0, z = 0;
};
struct PQuat {
    float x = 0, y = 0, z = 0, w = 1;
};
struct PPose {
    PVec pos;
    PQuat rot;
};

class PhysicsEngine {
public:
    struct Settings {
        PVec gravity{0, -9.81f, 0};
        double step = 1.0 / 60;     // seconds a step
        int maxSteps = 6;           // a call's most (behind: the world slows down rather than leaps)
        int threads = -1;           // -1: half the machine's, at most 4
        bool rolling = true;        // rolling resistance
        float fallLimit = 200;      // this far below the origin (along up): back where it was put
        size_t maxMeshTriangles = 250000;   // a shape with more: its moving form serves for its fixed one too
    };
    using Key = uint64_t;

    PhysicsEngine();
    explicit PhysicsEngine(const Settings& s);
    ~PhysicsEngine();
    PhysicsEngine(const PhysicsEngine&) = delete;
    PhysicsEngine& operator=(const PhysicsEngine&) = delete;
    const Settings& settings() const;

    // ---- shapes: built once from triangles (9 floats each, in the body's own frame), kept by name ----
    bool hasShape(const std::string& name) const;
    void addShape(const std::string& name, const std::vector<float>& tris);
    void removeShape(const std::string& name);

    // ---- what never moves: triangles in world coordinates (replacing the last); a floor without end, its top this
    // high along up; water ----
    void setStatic(const std::vector<float>& tris);
    void setFloor(bool on, float height = 0);
    struct Water {
        PVec min, max;                          // its bounds
        std::function<float(PVec)> surface;     // its surface above a point (along up), -inf where there is none
    };
    void setWater(std::vector<Water> water);

    // ---- bodies ----
    enum class Motion { Fixed, Dynamic, Kinematic };
    enum class Layer { Solid, Player };
    struct Body {
        std::string shape;          // by its name; empty: a sphere of `radius` (with `half`: a capsule along up)
        float radius = 0, half = 0;
        PPose pose;
        float scale = 1;
        Motion motion = Motion::Dynamic;
        Layer layer = Layer::Solid;
        bool exact = true;          // fixed or kinematic: its triangles as they are (false: its moving shape)
        float mass = 1, friction = 0.5f, bounce = 0.2f;
        float damping = 0.05f;      // how much of its speed it loses a second, in the air too
        uint32_t group = 0;         // (what ignoreFor names)
    };
    // made, or changed: only moved (as it is otherwise), it is put there; anything else, it is made again
    void setBody(Key key, const Body& b, PVec vel = {}, PVec spin = {});
    void removeBody(Key key);
    bool hasBody(Key key) const;
    // kinematic: towards this over the time since it was last put (the first time, or after a pause: in a step)
    void moveTo(Key key, const PPose& pose, double now);
    // its contacts with the bodies of a group passed over for a while (a throw isn't stopped by the hand)
    void ignoreFor(Key key, uint32_t group, double until);
    void impulse(Key key, PVec impulse, PVec at);   // (N s, at a point in the world; it wakes)
    void wakeAll();

    bool active(Key key) const;
    bool pose(Key key, PPose& out) const;
    PVec velocity(Key key) const;
    PVec centre(Key key) const;     // (its centre of mass)

    // dt since the last call: as many fixed steps as it holds (at most maxSteps); now: the caller's clock
    void step(double dt, double now);
    // the dynamic bodies that moved since asked, and those come to rest (once)
    struct Moved {
        Key key = 0;
        PPose pose;
        PVec vel, spin;
        bool resting = false;
    };
    void takeMoved(std::vector<Moved>& out);
    size_t bodies() const;

    // the notice of the library underneath (its MIT licence asks that it go with every copy)
    static const char* credit();

private:
    struct Impl;
    std::unique_ptr<Impl> d_;
};

} // namespace animus
