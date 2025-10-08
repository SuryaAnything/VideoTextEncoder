cmake_minimum_required(VERSION 3.20)
project(runnable LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)

include_directories(${PROJECT_SOURCE_DIR}/include)

# Add .cu files here
add_executable(runnable
    src/main.cu
)

# Link CUDA (usually not needed explicitly)
# target_link_libraries(runnable CUDA::cudart)
