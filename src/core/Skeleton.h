// SPDX-License-Identifier: AGPL-3.0-or-later
// Forma - bones: a skeleton the model's parts follow when it is posed.
//
// A bone runs from its head (where it turns) to its tail, in the model's own
// coordinates as it stands at rest; it may hang from a parent bone. What a
// bone moves:
//   * whole component instances bound to it (rigid: the part follows the bone
//     as it is, which suits hands, a head, a prop held), and
//   * vertices of the loose geometry, each pulled by up to four bones by
//     weight (skinned: a body that bends at its joints).
//
// A pose is a turn (and a move) of each bone about its own head, relative to
// how it hangs from its parent at rest. posed() gives each bone's matrix
// rest -> posed, in model coordinates, ready to apply to what it moves.
//
// Avatars for Spatia name their bones by the humanoid names below (head,
// hand.L, hand.R, ...): the game drives those from the headset and the
// controllers, and any other bone stays as the pose leaves it.
#pragma once

#include "Math.h"
#include "Mesh.h"

#include <map>
#include <set>
#include <string>
#include <vector>

namespace animus {

struct Bone {
    std::string name;
    Id parent = kNone;
    Vec3 head;              // rest pose, model coordinates
    Vec3 tail{0, 0, 0.1};
    double roll = 0;        // radians about head -> tail (which way the bone's X faces)
    bool alive = true;
    bool hidden = false;    // not drawn in the view, nor picked (Hierarchy)
    bool locked = false;    // drawn, but selection passes it by (Hierarchy)
    // A passive bone (a tail, ears, hair): in Spatia it swings after its parent, springing back to its rest.
    bool physics = false;
    double stiffness = 0.35; // 0 limp .. 1 stiff
    double damping = 0.25;   // 0 bouncy .. 1 dead
    double gravity = 0.3;    // how much it hangs (-1 .. 1)
};

// One vertex of the loose geometry pulled by up to four bones.
struct VertexWeights {
    Id vertex = kNone;
    Id bone[4] = {kNone, kNone, kNone, kNone};
    float weight[4] = {0, 0, 0, 0};
    bool operator==(const VertexWeights&) const = default;
};

// A component instance that follows one bone as a rigid part.
struct BoneBinding {
    Id instance = kNone;
    Id bone = kNone;
    bool operator==(const BoneBinding&) const = default;
};

// A bone's turn and move from its rest, about its head, in its own rest frame.
struct BonePose {
    Vec3 axis{0, 0, 1};
    double angle = 0;       // radians
    Vec3 offset;            // moved by this much (model units, along the bone's own axes)
};

struct Skeleton {
    std::vector<Bone> bones;
    std::vector<BoneBinding> bindings;
    std::vector<VertexWeights> weights;

    bool empty() const;
    Id find(const std::string& name) const;         // kNone if there is none
    Id add(Bone b);                                  // a unique name is made from b.name
    void remove(Id bone);                            // its children hang from its parent; what it moved, unbound
    // It hangs from `parent` from now on (kNone: from nothing); where it is stays. False if parent is it or
    // hangs from it (a loop), or nothing changes.
    bool setParent(Id bone, Id parent);
    // Every bone's head and tail moved by xf (a component opened or closed, a rig packed into one).
    void transform(const Mat4& xf);
    // These bones (with what hangs from them only if listed too) copied into `to`, placed by xf, then removed here.
    // Their weights go too, matched by position (a vertex of fromMesh, placed by xf, found in toMesh); and their
    // bindings, of instances that are inside `to`'s level now (bindInto). Returns old -> new bone ids.
    std::map<Id, Id> moveInto(Skeleton& to, const std::set<Id>& which, const Mat4& xf, const Mesh* fromMesh = nullptr,
                              const Mesh* toMesh = nullptr, const std::set<Id>* bindInto = nullptr);
    // The instances bound (rigid parts) renumbered (old -> new; those missing are let go).
    void remapInstances(const std::map<Id, Id>& m);
    void bind(Id instance, Id bone);                 // (kNone bone: unbind)
    Id boneOf(Id instance) const;                    // the bone an instance follows, or kNone
    // Gives a vertex this share (0..1) of a bone (0: takes it away); its other bones share the rest as they did.
    // The four that weigh most are kept, summing to 1.
    void setWeight(Id vertex, Id bone, float w);
    const VertexWeights* weightsOf(Id vertex) const;
    // Every vertex of the mesh to its nearest bones (by distance to their segments): the nearest one, and near a
    // joint the others about as near too (within half as far again, or a twentieth of the bone's length), nearer
    // ones weighing more, so the skin bends smoothly there.
    void autoWeights(const Mesh& mesh);
    // Bones parents first (a parent's index before its children's); a bone whose parent chain loops is cut free.
    std::vector<Id> order() const;
    // The bone's frame at rest: origin at its head, Y along head -> tail, turned by its roll.
    Mat4 restFrame(Id bone) const;
    // rest -> posed for each bone (indexed as bones); missing poses are rest.
    std::vector<Mat4> posed(const std::vector<BonePose>& pose) const;
    // the same from each bone's turn as a matrix (in its own frame, after its rest; identity: as at rest)
    std::vector<Mat4> posedTurns(const std::vector<Mat4>& turns) const;
    // every bone's point (head 0, tail 1) at p: the joints that move together (bones joined there stay joined)
    std::vector<std::pair<Id, int>> pointsAt(const Vec3& p, double tol = 1e-6) const;
};

// The humanoid names the Spatia avatar uses (any of them may be missing).
namespace humanoid {
inline constexpr const char* kHips = "hips";
inline constexpr const char* kSpine = "spine";
inline constexpr const char* kChest = "chest";
inline constexpr const char* kNeck = "neck";
inline constexpr const char* kHead = "head";
inline constexpr const char* kShoulderL = "shoulder.L";
inline constexpr const char* kUpperArmL = "upper_arm.L";
inline constexpr const char* kLowerArmL = "lower_arm.L";
inline constexpr const char* kHandL = "hand.L";
inline constexpr const char* kShoulderR = "shoulder.R";
inline constexpr const char* kUpperArmR = "upper_arm.R";
inline constexpr const char* kLowerArmR = "lower_arm.R";
inline constexpr const char* kHandR = "hand.R";
inline constexpr const char* kUpperLegL = "upper_leg.L";
inline constexpr const char* kLowerLegL = "lower_leg.L";
inline constexpr const char* kFootL = "foot.L";
inline constexpr const char* kUpperLegR = "upper_leg.R";
inline constexpr const char* kLowerLegR = "lower_leg.R";
inline constexpr const char* kFootR = "foot.R";
inline constexpr const char* kToesL = "toes.L";
inline constexpr const char* kToesR = "toes.R";
// fingers: "<finger>.<01|02|03>.<L|R>", 01 at the hand
inline constexpr const char* kFingers[5] = {"thumb", "index", "middle", "ring", "little"};
std::string fingerName(int finger, int segment, bool left);
// A whole humanoid skeleton (hips, spine, chest, neck, head; shoulders, arms, hands with five fingers of three
// segments; legs, feet, toes), standing in a T-pose facing +Y, its feet at `base`, `height` tall. Bones already
// there by those names are kept as they are (hung from their parents if they hang from nothing). Returns how many
// it added.
int addHumanoid(Skeleton& sk, const Vec3& base, double height);
} // namespace humanoid

// Mat4 helpers this needs (rigid matrices only).
Mat4 rigidInverse(const Mat4& m);

} // namespace animus
