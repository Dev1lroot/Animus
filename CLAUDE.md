# Animus: rules for working in this repository

Animus is the engine underneath Forma (the modeller, ../Forma) and Spatia (the VR game, ../Spatia): Forma's geometry
kernel (src/core) and the physics (src/physics, on Jolt Physics). Both build it from beside them.

## One engine for both

What it does, it does the same for both programs. A body's behaviour (its shape, how it rolls, floats or is thrown)
belongs here, not in Forma's Game Mode or Spatia's host, which only say what their things are to it. Neither
program's names (Qt, Spatia's props and peers) come in here.

After a change, run `./build.sh test` here, then build and test both programs:
- Forma: `./build.sh test`, and `tools/headless-selftest.sh` for Game Mode;
- Spatia: `./build.sh test` and `./build.sh windows test` (Spatia ships for Windows: MinGW-w64, its tests under Wine).

## The kernel

- No Qt: plain C++20, -Wall -Wextra clean.
- Everything goes in `namespace animus`. core/Animus.h lets `forma::` reach it; keep that.
- Forma's file formats are read through this kernel. When it gains something a file holds, Forma's NativeFormat and
  Spatia's readers both gain it, with their tests.
- Models come from other players, so never trust their bytes. Cap sizes, check indices, and avoid recursion a file
  can deepen.

## The physics

- PhysicsEngine (physics/PhysicsEngine.h) is the only place Jolt is named: nothing else includes it.
- Physics.h (Game Mode's PhysicsWorld) follows a CollisionWorld on top of it, Z up.
- Jolt Physics is Jorrit Rouwe's and its contributors', under the MIT licence. Keep its credit (README,
  PhysicsEngine::credit()) and its licence going with every copy (animus_copy_licenses).

## Public repository

No one's own content (avatars, props, worlds made by or for people) goes into code, tests or docs. Use made-up names
(Fox, Davy).
