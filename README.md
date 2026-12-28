# L-system Visualizer

![the main program window with controls on the left and the generated l-system on the right](assets/img/preview.png)

# About

This repo contains a program for editing and viewing 3D L-systems. The generated L-system updates in realtime as variables, axioms, and rules are adjusted.

# Features

- Create and edit axioms and rules to define L-systems.
- Assign 3D transformations to L-system variables to create a 3D mesh from the L-system.
- Edit axioms, rules, and transformations and watch the generated mesh update in real time.

# Dependencies

must be installed manually:

- [CMake](https://cmake.org/) >= 3.21
- [Ninja](https://ninja-build.org/)
- [Vulkan SDK](https://vulkan.lunarg.com/sdk/home) and [slangc](https://github.com/shader-slang/slang), which ships with the Vulkan SDK
- [SDL2](https://www.libsdl.org/)

fetched automatically by CMake:

- [spdlog](https://github.com/gabime/spdlog)
- [Dear ImGui](https://github.com/ocornut/imgui)
- [GLM](https://github.com/g-truc/glm)
- [vk-bootstrap](https://github.com/charles-lunarg/vk-bootstrap)
- [Vulkan Memory Allocator](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator)

# Building

Run the following commands at the repo root:

`source path/to/VulkanSDK/1.4.xxx.y/setup-env.sh`

`./build.sh debug`

`./build/debug/l-system-visualizer`
