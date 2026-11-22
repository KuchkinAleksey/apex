add_library(${PROJECT_NAME}
    inference.cpp
    local_graph.cpp
    global_graph.cpp
    localization_impl.cpp
)
target_link_libraries(${PROJECT_NAME}
    PUBLIC Eigen3::Eigen
    PRIVATE ncnn::ncnn
    PRIVATE Threads::Threads
)
target_include_directories(${PROJECT_NAME}
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include> $<INSTALL_INTERFACE:include>
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
)
