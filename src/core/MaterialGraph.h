// SPDX-License-Identifier: AGPL-3.0-or-later
// Forma - a material's node graph (made in Materia, the ecosystem's material editor) and the surface shader it
// stands for. The graph is turned into an ordinary custom surface shader (GLSL, see surfaceShaderTemplate()), so
// whatever runs Forma's custom shaders (Forma, Spatia) draws a graph material without knowing about graphs.
// No Qt: Spatia builds this file with the rest of Forma's core.
#pragma once

#include "Animus.h"

#include <array>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace animus {

// One socket of a node. size: 1 float, 2..4 vec2..vec4; 0 = "any": as wide as the widest thing linked into the
// node's "any" inputs (so one Add adds floats or colours).
struct PortDef {
    std::string name;
    int size = 1;
    std::array<float, 4> def{0, 0, 0, 0};
    bool color = false;      // edited with a colour picker; written into the shader in linear light
    std::string implicit;    // unlinked: this GLSL instead of the value (an input UV takes s.uv)
    bool socket = true;      // false: a value only edited on the node (a constant's own number)
};

// A setting of a node that is no input.
struct NodeOption {
    enum Kind { Choice, Text, Number, Code };
    std::string key, label;
    Kind kind = Text;
    std::vector<std::string> choices;   // (Choice: stored as the chosen index, as text)
    std::string def;
};

// What a node's code generator is given: its inputs as GLSL expressions (already turned to each input's size),
// its working size (of the "any" sockets) and its options.
struct NodeEmit {
    std::vector<std::string> in;
    int width = 1;            // the "any" size
    std::string type;         // GLSL type of that size: float, vec2 ...
    std::string var;          // the node's own prefix ("n12"), for temporaries
    const std::map<std::string, std::string>* options = nullptr;
    std::string option(const std::string& key) const;
};
struct NodeCode {
    std::string pre;                  // statements before its outputs (temporaries)
    std::vector<std::string> outs;    // one GLSL expression per output
};

struct NodeType {
    std::string id, title, category, help;
    std::vector<PortDef> inputs, outputs;
    std::vector<NodeOption> options;
    std::vector<std::string> helpers;   // shared GLSL functions it calls (mt_noise ...)
    std::function<NodeCode(const NodeEmit&)> generate;   // (not "emit": a Qt macro)
};

// Every kind of node, in the order the editor lists them.
const std::vector<NodeType>& nodeTypes();
const NodeType* nodeType(const std::string& id);
// The categories, in order.
std::vector<std::string> nodeCategories();

struct GraphNode {
    int id = 0;
    std::string type;
    double x = 0, y = 0;                              // where it sits in the editor
    std::vector<std::array<float, 4>> values;         // each input's value while nothing is linked into it
    std::map<std::string, std::string> options;
    bool operator==(const GraphNode&) const = default;
};

struct GraphLink {
    int from = 0, out = 0;   // node id, its output number
    int to = 0, in = 0;      // node id, its input number
    bool operator==(const GraphLink&) const = default;
};

struct MaterialGraph {
    std::vector<GraphNode> nodes;
    std::vector<GraphLink> links;
    int nextId = 1;

    bool empty() const { return nodes.empty(); }
    GraphNode* node(int id);
    const GraphNode* node(int id) const;
    // A new node of that type with its defaults; its id (0 for an unknown type).
    int add(const std::string& type, double x = 0, double y = 0);
    void remove(int id);   // (and its links)
    // Links an output to an input, replacing what went into that input. False (and why) for a link that would
    // make a loop or names no such socket.
    bool connect(int from, int out, int to, int in, std::string* why = nullptr);
    void disconnect(int to, int in);
    const GraphLink* linkInto(int to, int in) const;
    // Whether `to` depends on `from` (follows links forwards).
    bool reaches(int from, int to) const;
    // The size of each output (resolving the "any" sockets): [node id][output number].
    std::map<int, std::vector<int>> outputSizes() const;
    // The Surface Output node's id (0 if none).
    int outputNode() const;
    // Puts any node made by an older Materia right: values for every input, known options.
    void normalize();
    bool operator==(const MaterialGraph&) const = default;
};

// The custom surface shader the graph stands for. False with a reason when it cannot be made (no Surface
// Output, a loop, a bad parameter name); the GLSL compiler has the last word on custom code.
bool compileGraph(const MaterialGraph& g, std::string& glsl, std::string* error = nullptr);

// What a new material starts with: the Surface Inputs straight into the Surface Output.
MaterialGraph defaultGraph();

// A few graphs to start from, by name ("Plain", "Glow Pulse", "Bricks", ...).
std::vector<std::string> graphTemplates();
MaterialGraph graphTemplate(const std::string& name);

// The first line of a shader compiled from a graph (a reader can tell it apart from hand-written code).
const char* graphShaderMark();

} // namespace animus
