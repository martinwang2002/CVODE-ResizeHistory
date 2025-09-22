include(ExternalProject)

# Enable debug flags for C++
set(CMAKE_CXX_FLAGS "-g")

ExternalProject_Add(cvode
    PREFIX ${CMAKE_BINARY_DIR}/_build/cvode-prefix
    SOURCE_DIR ${CMAKE_SOURCE_DIR}/lib/CVODE
    BINARY_DIR ${CMAKE_BINARY_DIR}/_build/cvode_build
    INSTALL_DIR ${CMAKE_BINARY_DIR}/_build/cvode_install

    CMAKE_ARGS
        -DCMAKE_INSTALL_PREFIX=<INSTALL_DIR>
        -DCMAKE_INSTALL_LIBDIR=lib
        -DEXAMPLES_INSTALL=OFF
        -DENABLE_OPENMP=$<IF:$<BOOL:${ENABLE_PARALLEL}>,ON,OFF>
        # disable all library warnings
        -DCMAKE_C_FLAGS:STRING=-w
        -DCMAKE_CXX_FLAGS:STRING=-w

    BUILD_BYPRODUCTS
        <INSTALL_DIR>/include/cvode/cvode.h
        <INSTALL_DIR>/lib/libsundials_cvode.a
)


set(CVODE_INSTALL_DIR "${CMAKE_BINARY_DIR}/_build/cvode_install")

# library link path
set(CVODE_LIB_DIR "${CVODE_INSTALL_DIR}/lib")

# all static libraries we used
set(CVODE_LIBS
  "${CVODE_LIB_DIR}/libsundials_cvode.a"
  "${CVODE_LIB_DIR}/libsundials_core.a"
  "${CVODE_LIB_DIR}/libsundials_nvecserial.a"
  "${CVODE_LIB_DIR}/libsundials_sunlinsolband.a"
  "${CVODE_LIB_DIR}/libsundials_sunlinsoldense.a"
  "${CVODE_LIB_DIR}/libsundials_sunnonlinsolnewton.a"
)


add_library(cvode_interface INTERFACE)
target_include_directories(cvode_interface INTERFACE
  "${CVODE_INSTALL_DIR}/include"
)
target_link_libraries(cvode_interface INTERFACE
  ${CVODE_LIBS}
)

add_executable(main main.cpp)
add_dependencies(main cvode)

target_link_libraries(main PRIVATE cvode_interface)



target_include_directories(main PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../include cvode_interface)
