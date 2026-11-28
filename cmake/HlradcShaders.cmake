# Compiles GLSL compute shaders to SPIR-V at build time and embeds the binaries
# in C++ headers, so a test or tool never has to find a .spv on disk.
#
#   hlradc_embed_shaders(<target>
#       SOURCES      shaders/a.comp shaders/b.comp
#       INCLUDE_DIRS shaders/include            # #include search path for the shaders
#       NAMESPACE    hlradc::baker::shaders     # C++ namespace of the generated arrays
#       [TARGET_ENV  vulkan1.1])                # default vulkan1.1
#
# For every shader <name>.comp this produces, under <build>/generated/baker/shaders/:
#   <name>_spv.h            constexpr std::uint32_t words + std::span (k<CamelName>Spirv)
# and adds it to <target>, plus  embedded_shaders.inc  (name -> span table consumed
# by the shader registry) and, when spirv-val is available, a CTest
# `spirv_val.<name>` that validates the module against TARGET_ENV.
#
# Compiler: glslangValidator is preferred (it is what this project's machines
# have); glslc is used if only that is installed. If neither is found,
# HLRADC_GLSL_COMPILER is empty and src/lib/VkBakerLib/CMakeLists.txt stops the configure step.

set(_hlradc_vulkan_bin_hints)
if(DEFINED ENV{VULKAN_SDK} AND NOT "$ENV{VULKAN_SDK}" STREQUAL "")
    list(APPEND _hlradc_vulkan_bin_hints "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin")
endif()

find_program(HLRADC_GLSLANG_VALIDATOR NAMES glslangValidator HINTS ${_hlradc_vulkan_bin_hints})
find_program(HLRADC_GLSLC NAMES glslc HINTS ${_hlradc_vulkan_bin_hints})
find_program(HLRADC_SPIRV_VAL NAMES spirv-val HINTS ${_hlradc_vulkan_bin_hints})

if(HLRADC_GLSLANG_VALIDATOR)
    set(HLRADC_GLSL_COMPILER "${HLRADC_GLSLANG_VALIDATOR}")
    set(HLRADC_GLSL_COMPILER_KIND "glslang")
elseif(HLRADC_GLSLC)
    set(HLRADC_GLSL_COMPILER "${HLRADC_GLSLC}")
    set(HLRADC_GLSL_COMPILER_KIND "glslc")
else()
    set(HLRADC_GLSL_COMPILER "")
    set(HLRADC_GLSL_COMPILER_KIND "")
endif()

set(_HLRADC_EMBED_SCRIPT "${CMAKE_CURRENT_LIST_DIR}/EmbedSpirv.cmake")

# snake_case -> CamelCase ("bvh_layout_probe" -> "BvhLayoutProbe")
function(_hlradc_camel_case out text)
    string(REPLACE "_" ";" parts "${text}")
    set(result "")
    foreach(part IN LISTS parts)
        string(SUBSTRING "${part}" 0 1 head)
        string(SUBSTRING "${part}" 1 -1 tail)
        string(TOUPPER "${head}" head)
        string(APPEND result "${head}${tail}")
    endforeach()
    set(${out} "${result}" PARENT_SCOPE)
endfunction()

function(hlradc_embed_shaders target)
    cmake_parse_arguments(ARG "" "NAMESPACE;TARGET_ENV" "SOURCES;INCLUDE_DIRS" ${ARGN})
    if(NOT HLRADC_GLSL_COMPILER)
        message(FATAL_ERROR "hlradc_embed_shaders: no GLSL compiler (glslangValidator or glslc) found")
    endif()
    if(NOT ARG_SOURCES)
        message(FATAL_ERROR "hlradc_embed_shaders: SOURCES is required")
    endif()
    if(NOT ARG_NAMESPACE)
        message(FATAL_ERROR "hlradc_embed_shaders: NAMESPACE is required")
    endif()
    if(NOT ARG_TARGET_ENV)
        set(ARG_TARGET_ENV vulkan1.1)
    endif()

    set(generated_root "${CMAKE_CURRENT_BINARY_DIR}/generated")
    set(header_dir "${generated_root}/baker/shaders")
    set(spirv_dir "${CMAKE_CURRENT_BINARY_DIR}/spirv")
    file(MAKE_DIRECTORY "${header_dir}" "${spirv_dir}")

    # Every shader depends on every shared include file (cheap and always correct).
    set(include_flags)
    set(include_files)
    foreach(dir IN LISTS ARG_INCLUDE_DIRS)
        get_filename_component(abs_dir "${dir}" ABSOLUTE)
        if(HLRADC_GLSL_COMPILER_KIND STREQUAL "glslang")
            list(APPEND include_flags "-I${abs_dir}")
        else()
            list(APPEND include_flags "-I" "${abs_dir}")
        endif()
        file(GLOB_RECURSE found CONFIGURE_DEPENDS "${abs_dir}/*.glsl" "${abs_dir}/*.glslh")
        list(APPEND include_files ${found})
    endforeach()

    set(generated_headers)
    set(table_includes "")
    set(table_entries "")

    foreach(source IN LISTS ARG_SOURCES)
        get_filename_component(abs_source "${source}" ABSOLUTE)
        get_filename_component(stem "${source}" NAME_WE)
        _hlradc_camel_case(camel "${stem}")
        set(spv "${spirv_dir}/${stem}.spv")
        set(header "${header_dir}/${stem}_spv.h")

        if(HLRADC_GLSL_COMPILER_KIND STREQUAL "glslang")
            set(compile_command "${HLRADC_GLSL_COMPILER}" -V --target-env ${ARG_TARGET_ENV}
                ${include_flags} -o "${spv}" "${abs_source}")
        else()
            set(compile_command "${HLRADC_GLSL_COMPILER}" --target-env=${ARG_TARGET_ENV}
                ${include_flags} -o "${spv}" "${abs_source}")
        endif()

        add_custom_command(
            OUTPUT "${spv}"
            COMMAND ${compile_command}
            DEPENDS "${abs_source}" ${include_files}
            COMMENT "Compiling ${stem}.comp to SPIR-V (${ARG_TARGET_ENV})"
            VERBATIM)

        add_custom_command(
            OUTPUT "${header}"
            COMMAND "${CMAKE_COMMAND}"
                "-DINPUT=${spv}" "-DOUTPUT=${header}" "-DSYMBOL=k${camel}" "-DNAMESPACE=${ARG_NAMESPACE}"
                -P "${_HLRADC_EMBED_SCRIPT}"
            DEPENDS "${spv}" "${_HLRADC_EMBED_SCRIPT}"
            COMMENT "Embedding ${stem}.spv as ${stem}_spv.h"
            VERBATIM)

        list(APPEND generated_headers "${header}")
        string(APPEND table_includes "#include <baker/shaders/${stem}_spv.h>\n")
        string(APPEND table_entries "    {\"${stem}\", ${ARG_NAMESPACE}::k${camel}Spirv},\n")

        if(HLRADC_SPIRV_VAL AND HLRADC_BUILD_TESTS)
            add_test(NAME spirv_val.${stem}
                COMMAND "${HLRADC_SPIRV_VAL}" --target-env ${ARG_TARGET_ENV} "${spv}")
            # The shaders are the Vulkan baker's: label baker, so quick.sh's tiers run spirv-val on a shader edit.
            set_tests_properties(spirv_val.${stem} PROPERTIES LABELS baker)
        endif()
    endforeach()

    # name -> SPIR-V table, regenerated only when the shader list changes.
    file(CONFIGURE OUTPUT "${header_dir}/embedded_shaders.inc" @ONLY NEWLINE_STYLE UNIX CONTENT
"// Generated by hlradc_embed_shaders(). DO NOT EDIT.
// Included by ShaderRegistry.cpp after the EmbeddedShader type is declared.
@table_includes@
namespace hlradc::baker {
namespace {
inline constexpr EmbeddedShader kEmbeddedShaderTable[] = {
@table_entries@};
}  // namespace
}  // namespace hlradc::baker
")

    target_sources(${target} PRIVATE ${generated_headers})
    target_include_directories(${target} PUBLIC "${generated_root}")
endfunction()
