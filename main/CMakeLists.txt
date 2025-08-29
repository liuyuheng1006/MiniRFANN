cmake_minimum_required(VERSION 3.10)
project(BPTree VERSION 1.0 LANGUAGES CXX)

# 设置C++标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mavx -mavx2 -msse4.1")

set(SOURCES
    bptree_common.cpp
    bptree_disk_attr.cpp
    bptree_disk_clus.cpp
    bptree_manager.cpp
)

set(HEADERS
    bptree_common.h
    bptree_disk_attr.h
    bptree_disk_clus.h
)

set(CNPY_LIB_DIR "/home/liuyuheng/.local/gcc-10.1.0/cnpy/lib")
set(CNPY_INCLUDE_DIR "/home/liuyuheng/.local/gcc-10.1.0/cnpy/include")
# find_library(CNPY_LIBRARY NAMES cnpy PATHS /home/liuyuheng/.local/gcc-10.1.0/cnpy/lib REQUIRED)
# find_path(CNPY_INCLUDE_DIR NAMES cnpy.h PATHS /home/liuyuheng/.local/gcc-10.1.0/cnpy/include REQUIRED)


# find_library(CNPY_LIBRARY NAMES cnpy REQUIRED)
# find_path(CNPY_INCLUDE_DIR NAMES cnpy.h REQUIRED)

# 添加可执行文件
add_executable(bp_tree ${SOURCES} ${HEADERS})

target_include_directories(bp_tree PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CNPY_INCLUDE_DIR})
target_link_libraries(bp_tree PRIVATE 
    ${CNPY_LIB_DIR}/libcnpy.so
    z
)
# 设置编译选项
target_compile_options(bp_tree PRIVATE -Wall -Wextra)

# 为调试构建添加调试信息
set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -g")
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3")

file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/output)
file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/output_attr)