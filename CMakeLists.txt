cmake_minimum_required(VERSION 3.22)
project(apex)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# One cache option + a matching NAME=value compile define per config parameter.
function(apex_add_config_define NAME DEFAULT DOC)
    set(${NAME} "${DEFAULT}" CACHE STRING "${DOC}")
    add_compile_definitions(${NAME}=${${NAME}})
endfunction()

# The backend is the exception: its define is APEX_BACKEND_<value>, so the code can #if defined() it.
set(APEX_BACKEND "CPU" CACHE STRING "Inference backend: CPU or GPU")
set_property(CACHE APEX_BACKEND PROPERTY STRINGS CPU GPU)
add_compile_definitions(APEX_BACKEND_${APEX_BACKEND})

apex_add_config_define(APEX_CPU_THREADS "-1" "CPU inference threads; -1 = get_cpu_count() - 2")
apex_add_config_define(APEX_GPU_DEVICE  "-1" "Vulkan device index; -1 = the default device")
apex_add_config_define(APEX_BLOCKTIME   "20" "OpenMP busy-wait ms before threads sleep (Intel/LLVM OpenMP only)")

find_package(Threads REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(ncnn REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs highgui)

add_subdirectory(src)
add_subdirectory(app)
