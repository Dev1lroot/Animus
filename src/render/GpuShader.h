// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
// render/Gpu.h's shaders for Vulkan: OpenGL's GLSL (loose uniforms, in/out by name) compiled to SPIR-V by glslang
// under its relaxed Vulkan rules, with where everything ended up: the uniforms gathered in one block (binding 0),
// each sampler a binding of its own, each vertex input a location. (Vulkan builds only.)

#include <cstdint>
#include <string>
#include <vector>

namespace animus::gpu {

struct ShaderUniform {
    std::string name;      // (an array's without its [0])
    uint32_t offset = 0;   // in the block
    uint32_t stride = 0;   // an array's elements apart (0: not an array)
    int count = 1;         // an array's elements
    int columns = 0;       // a matrix's (each 16 bytes apart), else 0
    int rows = 0;
    bool integer = false;  // int, bool
};
struct ShaderSampler {
    std::string name;
    uint32_t binding = 0;
    bool array = false, shadow = false;
};
struct ShaderAccel {   // a ray-traced scene (Device::accel): `layout(binding = n) uniform accelerationStructureEXT name;`
    std::string name;
    uint32_t binding = 0;
};
struct ShaderInput {
    std::string name;
    uint32_t location = 0;
};
struct CompiledShader {
    std::vector<uint32_t> vertex, fragment;   // SPIR-V
    uint32_t blockSize = 0;                   // the uniforms' block (0: none)
    std::vector<ShaderUniform> uniforms;
    std::vector<ShaderSampler> samplers;
    std::vector<ShaderAccel> accels;
    std::vector<ShaderInput> inputs;
};

// The bodies as Gpu.h takes them (no #version). false: why, in error (with the line it is on).
bool compileShader(const std::string& vertex, const std::string& fragment, CompiledShader& out, std::string& error);

} // namespace animus::gpu
