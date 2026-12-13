// SPDX-License-Identifier: AGPL-3.0-or-later
// Animus - rigid bodies for Forma's Game Mode: components that fall, slide, tumble and are knocked, on Animus'
// physics engine (physics/PhysicsEngine.h: Jolt Physics underneath), the one Spatia's worlds run on.
//
// It follows a CollisionWorld: its static triangles (and the ground below them) never move; a collision body that
// belongs to no physics body (a door, a lift, a button) is moved by whoever moves it, and what it meets is hit as
// hard as it moved; the collision bodies of a physics body move as one, by the physics. Z is up.
#pragma once

#include "Math.h"
#include "Walker.h"

#include <functional>
#include <memory>
#include <vector>

namespace animus {

class PhysicsEngine;

struct PhysicsParams {
    double mass = 10;       // kg
    double friction = 0.5;  // 0 ice .. 1 rubber
    double bounce = 0.1;    // 0 .. 1
};

class PhysicsWorld {
public:
    PhysicsWorld();
    ~PhysicsWorld();
    PhysicsWorld(PhysicsWorld&&) noexcept;
    PhysicsWorld& operator=(PhysicsWorld&&) noexcept;

    // A body made of the given collision bodies of the world, which it moves. Returns its id.
    int addBody(const PhysicsParams& params, const std::vector<int>& collisionBodies, const CollisionWorld& world);
    // Advances; moved(body) must update the collision world from transform(body).
    void step(double seconds, CollisionWorld& world, const std::function<void(int)>& moved);
    // The motion since addBody: apply it on the left of the original transforms.
    Mat4 transform(int body) const;
    int count() const { return (int)bodies_.size(); }
    bool asleep(int body) const;
    void wakeAll();
    Vec3 velocity(int body) const;
    Vec3 centre(int body) const;    // its centre of mass, where it is now
    double mass(int body) const { return bodies_[body].mass; }
    // Pushes it with an impulse (N s) at a world point; the body wakes.
    void applyImpulse(int body, const Vec3& impulse, const Vec3& at);
    const std::vector<int>& collisionBodies(int body) const { return bodies_[body].cols; }

private:
    struct Body {
        double mass = 10;
        Vec3 com0;              // where its centre was when it was made
        std::vector<int> cols;
    };
    struct Mover {              // a collision body moved from outside
        bool known = false;
        unsigned version = 0;
        Mat4 made, madeInv;     // its transform when its shape was made (and back)
        Vec3 c0;                // its shape's origin then
        Mat4 last;              // where it was last put
        int generation = 0;
    };
    void sync(const CollisionWorld& world);

    std::unique_ptr<PhysicsEngine> engine_;
    std::vector<Body> bodies_;
    std::vector<int> colOwner_; // collision body -> physics body, or -1
    std::vector<Mover> movers_;
    unsigned staticVersion_ = ~0u;
    double now_ = 0;
};

} // namespace animus
