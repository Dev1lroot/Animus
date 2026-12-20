# Animus: rules for working in this repository

Animus is the engine underneath Forma (the modeller, ../Forma) and Spatia (the VR game, ../Spatia): Forma's geometry
kernel (src/core), the physics (src/physics, on Jolt Physics) and the shading (src/render). Both build it from
beside them.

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

## The shading

- render/Shading.h is GLSL 3.3 core text and plain C++; it makes no GL calls and includes no GL headers. Each program
  puts the chunks together in the order the header gives, and sets the uniforms its own way.
- Its GLSL is Z up. Spatia turns its Y up into Z up around it (its render.cpp: zUp, yUp).
- Uniforms only of types both can set: Spatia's GL functions are listed in its engine/gl_functions.hpp, and it has
  no glUniform4fv. Use float, vec3 and int or bool (glUniform1i), and float or vec3 arrays.
- A program supplies what differs: an_shadowed(), an_sunShadow() and an_lightShadow().
- A change to the look shows in both programs. Check Forma's pictures (`forma --thumbnail` of its samples and
  examples, `--surface-samples`) before and after, and Spatia's (`spatia --screenshot`, on Vulkan and `--opengl`).

## The mesh builder

- render/MeshDraw.h turns a Mesh into triangles to draw: no GL either. Forma's Renderer::buildMesh (its chunks, mask
  pages, upload) and Spatia's appendFormaMesh (Y up, its batches) both use it; what a face is drawn as is decided
  there, once.
- Forma's pictures must stay the same, pixel for pixel, through a change that means no new look: compare its
  thumbnails before and after, as for the shading. Its self-test paints with the Material Brush and checks the colour.

## The GPU

- render/Gpu.h is the only way Animus draws: no GL or Vulkan calls elsewhere. A change to it is made in both backends
  (GpuVulkan.cpp, GpuGL.cpp) and checked by tests/test_render.cpp, which runs on Vulkan and on OpenGL (headless EGL).
- Pictures lie as OpenGL's on both: a texture's first row is its bottom, clip space z from -1 to 1, counter-clockwise
  faces in front. Keep it so: the shaders are written once.

## Public repository

No one's own content (avatars, props, worlds made by or for people) goes into code, tests or docs. Use made-up names
(Fox, Davy).
