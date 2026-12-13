# Animus

The engine shared by [Forma](https://github.com/Dev1lroot/Forma), the modeller, and
[Spatia](https://github.com/Dev1lroot/Spatia), the social VR game. What is made in one behaves the same in the
other, because both run the same code underneath: Forma's tools and Spatia's worlds are only different faces of it.

- **`src/core`** is the geometry kernel, with no Qt. It covers meshes (a B-rep with face inference), triangulation,
  booleans and solids, components and their animation, skeletons, baking, materials and their node graphs, terrain,
  effects, primitives, the walker and Game Mode's rigid bodies.
- **`src/physics`** is the physics engine (`PhysicsEngine`), on Jolt Physics. Bodies fall, roll, slide, bounce and are
  knocked; kinematic bodies are moved from outside. It also handles rolling resistance, water and a world without
  end. It steps at a fixed rate on a pool of threads, either way up (Spatia: Y; Forma: Z). Spatia's host runs every
  player's props on it, and Forma's Game Mode runs its physics entities.

- **`src/render`** is how a surface is shaded (`render/Shading.h`), one look for both: the GLSL that lights a surface
  (Forma's plain look, and its physically based one with the sky's reflection), the sun and the sky, the scene's
  lights, Texture Brush paint and what a material's surface makes (tile variation, relief, grass). It also has the
  numbers those shaders take (the sun's colour by its height, the lights packed). It makes no GL calls: Forma sets the
  uniforms through Qt, and Spatia through GL 3.3 (over Vulkan). Each keeps its own extras around it (Forma's editor
  styles and ray-traced shadows; Spatia's exposure, fog, baked shadows and skinning).

One renderer for both (the meshes on the GPU, shadows, the rest of the frame) is to come.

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
