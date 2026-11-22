foreach(demo dynamic static)
    add_executable(run_kitti_${demo} EXCLUDE_FROM_ALL run_kitti_${demo}.cpp)
    target_link_libraries(run_kitti_${demo}
        PUBLIC ${OpenCV_LIBS}
        PUBLIC ${PROJECT_NAME}
    )
    target_include_directories(run_kitti_${demo} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endforeach()
