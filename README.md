# Animus

The engine shared by [Forma](https://github.com/Dev1lroot/Forma), the modeller, and
[Spatia](https://github.com/Dev1lroot/Spatia), the social VR game. What is made in one behaves the same in the
other, because both run the same code underneath: Forma's tools and Spatia's worlds are only different faces of it.

- **`src/core`** is the geometry kernel, with no Qt. It covers meshes (a B-rep with face inference), triangulation,
  booleans and solids, components and their animation, skeletons, baking, materials and their node graphs, terrain,
  effects, primitives, the walker and Game Mode's rigid bodies.
- **`src/core/Mechanism.h`** simulates machines for engineering (gears, springs, cams, latches, screwed joints): double precision,
  its own implicit solver, not Jolt. **`src/core/Ballistics.h`** is flight through the air with drag.
- **`src/physics`** is the physics engine (`PhysicsEngine`), on Jolt Physics. Bodies fall, roll, slide, bounce and are
  knocked; kinematic bodies are moved from outside. It also handles rolling resistance, water and a world without
  end. It steps at a fixed rate on a pool of threads, either way up (Spatia: Y; Forma: Z). Spatia's host runs every
  player's props on it, and Forma's Game Mode runs its physics entities.

- **`src/render`** is how a surface is shaded (`render/Shading.h`), one look for both: the GLSL that lights a surface
  (Forma's plain look, and its physically based one with the sky's reflection), the sun and the sky, the scene's
  lights, Material Brush paint and what a material's surface makes (tile variation, relief, grass). It also has the
  numbers those shaders take (the sun's colour by its height, the lights packed). It makes no GL calls: Forma sets the
  uniforms through Qt, and Spatia through GL 3.3 (over Vulkan). Each keeps its own extras around it (Forma's editor
  styles and ray-traced shadows; Spatia's exposure, fog, baked shadows and skinning).

  What a mesh is drawn as is there too (`render/MeshDraw.h`): its faces in triangles, smoothed and textured as Forma
  lays them out, its Material Brush paint (painted layers and masks) and what its materials' surfaces make, in batches
  by material and drawing order. Forma puts them in its chunks' buffers, and Spatia in its models' batches.

- **The GPU** (`render/Gpu.h`): buffers, textures, pipelines and passes, the same calls on Vulkan 1.3 (written for it:
  dynamic rendering, push descriptors) and on OpenGL 3.3 where there is no Vulkan (Windows builds, old GPUs). Shaders
  are OpenGL's GLSL, compiled for Vulkan by glslang. Its test draws on both and reads the pictures back.

- **The scene renderer** (`render/SceneRenderer.h`), on the GPU layer: a model drawn as Forma draws it (its meshes,
  materials, Material Brush paint, surfaces, sun shadows, ambient occlusion, sky, lights, antialiasing), from a
  `Camera` (`render/Camera.h`: Forma's orbiting camera, or matrices set from outside). Forma's viewport, Game Mode and
  pictures draw with it, on Vulkan or on OpenGL. Spatia draws a Forma level with it too, on Spatia's own Vulkan device
  (`VulkanSetup::shared`): into a picture and its depth that Spatia's frame then takes (`vulkanImage`), so a level
  looks in Spatia as it does in Forma.

  For a world walked in (Spatia, Forma's Game Mode; never while modelling), `setDetailReach` leaves far detail out:
  a `func_detail` (the trees and rocks the Surface Painter plants) is drawn within 55 m a metre of its size, a
  surface's grass cards within 70 m and its strewn things within 35 m (Spatia's distances). Each thins out over the last 30% of its reach, dithered so
  nothing pops. Its components are culled against the view, and its pictures have mipmaps.

  The sun's shadow maps are drawn only when what casts into them changes (a mesh, a material, where a component
  is, the sun): the whole model's once for a world that stands still, the soft one near the eye every few metres
  walked. Each draws only what falls within its square. A world walked in shows faces' fronts only (their backs are
  for modelling; grass cards and cut-out leaves, one plane seen from both sides, excepted), foliage is matte, and cut-out
  pictures keep their colour in their mipmaps (`bleedTransparent`). `setShadowMapSize` sets their sides (Spatia: by its Video
  settings).
- Light probes (`setReflections`, Source's cubemaps): reflections and the light around (shade lit by what is near,
  rooms darker than the open) from the scene itself. A probe of the sky alone, and one for each 50 m square of the
  level near the eye (the 16 nearest, standing at head height over its ground), each every direction folded into an
  octahedral square, filtered into six roughnesses and the diffuse light, in one texture array. They are taken a face
  a frame (no hitch), again when the sky, the sun or a lamp changes (at once) or the level does (a second after),
  without far detail nor what moves. Reflections are corrected to the square's box. Its size: Forma's View > Render >
  Reflections, Spatia's Video settings (Off, 64, 128, 256).
- Global illumination (`setGlobalIllumination`, DDGI): a grid of 32 x 32 x 12 probes round the eye (0.5 .. 1.5 m
  apart, by the model's size; half a cell off round numbers; 3 m of it at least below the eye) traces rays into the
  scene each frame through the ray scene's tree (`rtTrace`: the nearest hit, its normal and its face's colour): the
  sun and the lamps there (a shadow ray each), the light already bounced there, the sky where they miss. Each probe
  keeps the light from every direction (6 x 6 texels) and how far it sees (16 x 16), so light does not leak through
  walls; the point lit is taken off its face towards the eye. A probe moves itself (at most 0.45 of a cell) out of
  what it is inside and off faces it is too near; one still inside something counts for nothing. Light rays take
  every triangle 0.5 mm wider all round (`RayScene::kSeal`), so cracks between faces meant to meet let no light in.
  A sealed room goes dark, one with a way in as light as what comes in. It stops tracing once nothing has changed for
  90 frames. It needs the light probes (their sky). Forma: View > Render > Global Illumination; Spatia: Video
  settings (16, 32, 64 rays a probe).
- A face turned from a light gets none of it, whatever its normal map bends its normal to.
- Hardware ray tracing: where the GPU has Vulkan's ray queries (VK_KHR_ray_query: NVIDIA's RTX, AMD's RDNA 2 and
  later, Intel's Arc, even llvmpipe; no SDK needed), the rays of global illumination, the cinematic look's sun and lamp
  shadows trace through the GPU's own structures (`gpu::Device::createMeshAccel`, `createSceneAccel`, `accel`; built
  in `SceneRenderer::uploadHwRays`: a mesh's once, its corners within 0.5 mm welded, the scene whenever anything
  moves) instead of Animus' own tree in the shader. Elsewhere (OpenGL, Windows, older GPUs) Animus' own tracing does
  the same. `ANIMUS_SOFTWARE_RAYS=1` forces Animus' own, `ANIMUS_NO_RAY_QUERY=1` keeps the device from turning them on.
  A device shared with a host (Spatia's) says whether it has them on (`VulkanSetup::Shared::rayQuery`).

`func_detail` and `func_water` are still: Game Mode never takes them apart into moving parts (`EntityProps::moves`).
Detail collides if its component does, and water never does, so it is swum in.

Shaders' varyings are given their locations by name (`GpuShader.cpp`), so a vertex shader may write what a fragment
shader doesn't read.

Animus fetches glslang (Khronos, BSD-style licences) and AMD's VulkanMemoryAllocator (MIT licence) when it builds with
Vulkan.

## Using it

Forma and Spatia build it from beside them (`../Animus`) with `add_subdirectory`, or fetch it from GitHub when it
isn't there. Link the `animus` target and include `core/...` or `physics/...`. Forma builds it as a shared library
(`ANIMUS_SHARED=ON`: its plugins share one copy), and Spatia builds it statically.

```sh
./build.sh test      # on its own: the library and its tests (Forma's kernel tests, the physics engine's)
```

Everything is in `namespace animus`. `forma::` still reaches it, so code written against Forma's kernel keeps
compiling.

## License

Copyright (C) 2026 David Eichendorf

Animus is free software: you can redistribute it and/or modify it under the terms of the GNU Affero General Public
License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later
version. This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the
implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See [LICENSE](LICENSE).

Its physics is built on [Jolt Physics](https://github.com/jrouwe/JoltPhysics), Copyright (c) 2021 Jorrit Rouwe
and its contributors, under the MIT licence. Jolt is fetched when Animus is built, and its licence must go with every
copy. `animus_copy_licenses(<dir>)` copies it, as `JoltPhysics-LICENSE.txt`, beside whatever is built with Animus.
