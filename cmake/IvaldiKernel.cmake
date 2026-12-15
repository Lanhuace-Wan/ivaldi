# IvaldiKernel.cmake — Zero-LLM, Pure-CMake (>= 3.19) Multi-ISA Kernel Integration Module
#
# Consumes plain-text `ivaldi.lock.json` bundles directly inside CMake / Android Gradle NDK
# builds with ZERO Python, ZERO Rust, and ZERO LLM dependencies at build time.
#
# Usage:
#   include(/path/to/IvaldiKernel.cmake)
#   ivaldi_add_kernel(my_kernel
#       BUNDLE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/bundles/my_kernel"
#       [EXPECTED_LOCK_SHA256 "<64-hex-lf-canonical-sha256>"]
#   )
#   target_link_libraries(my_app PRIVATE my_kernel)

include_guard(GLOBAL)

if(CMAKE_VERSION VERSION_LESS 3.19)
    message(FATAL_ERROR "IvaldiKernel.cmake requires CMake >= 3.19 (found ${CMAKE_VERSION})")
endif()

function(_ivaldi_read_lf_sha256 file_path out_lf_var out_sha_var)
    if(NOT EXISTS "${file_path}" OR IS_DIRECTORY "${file_path}")
        message(FATAL_ERROR "[Ivaldi] Required file missing or unreadable: ${file_path}")
    endif()
    file(READ "${file_path}" _raw)
    string(REGEX REPLACE "\r\n?" "\n" _lf "${_raw}")
    string(SHA256 _sha "${_lf}")
    set(${out_lf_var} "${_lf}" PARENT_SCOPE)
    set(${out_sha_var} "${_sha}" PARENT_SCOPE)
endfunction()

function(_ivaldi_write_if_changed out_path content)
    if(EXISTS "${out_path}")
        file(READ "${out_path}" _existing)
        if("${_existing}" STREQUAL "${content}")
            return()
        endif()
    endif()
    file(WRITE "${out_path}" "${content}")
endfunction()

function(_ivaldi_resolve_contained_path bundle_real rel_path label out_path_var)
    if("${rel_path}" STREQUAL "")
        message(FATAL_ERROR "[Ivaldi] Lockfile ${label} must be a non-empty relative POSIX path")
    endif()
    string(FIND "${rel_path}" "\\" _bs_pos)
    if(NOT _bs_pos EQUAL -1)
        message(FATAL_ERROR "[Ivaldi] Lockfile ${label} must use POSIX '/' separators, got '${rel_path}'")
    endif()
    if(IS_ABSOLUTE "${rel_path}")
        message(FATAL_ERROR "[Ivaldi] Lockfile ${label} must be relative to BUNDLE_DIR, got '${rel_path}'")
    endif()
    if("${rel_path}" MATCHES "(^|/)\\.\\.(/|$)")
        message(FATAL_ERROR "[Ivaldi] Lockfile ${label} path traversal blocked: '${rel_path}'")
    endif()

    set(_cand "${bundle_real}/${rel_path}")
    if(NOT EXISTS "${_cand}" OR IS_DIRECTORY "${_cand}")
        message(FATAL_ERROR "[Ivaldi] Locked ${label} missing or is a directory: '${_cand}'")
    endif()

    file(REAL_PATH "${_cand}" _resolved)
    set(_prefix "${bundle_real}/")
    if(CMAKE_HOST_WIN32)
        string(TOLOWER "${_resolved}" _cmp_res)
        string(TOLOWER "${_prefix}" _cmp_pref)
    else()
        set(_cmp_res "${_resolved}")
        set(_cmp_pref "${_prefix}")
    endif()
    string(FIND "${_cmp_res}" "${_cmp_pref}" _pref_pos)
    if(NOT _pref_pos EQUAL 0)
        message(FATAL_ERROR "[Ivaldi] Lockfile ${label} symlink/path escape blocked: '${_resolved}' escapes '${bundle_real}'")
    endif()

    set(${out_path_var} "${_resolved}" PARENT_SCOPE)
endfunction()

function(_ivaldi_detect_target_arch out_arch_var)
    if(DEFINED ANDROID_ABI AND NOT "${ANDROID_ABI}" STREQUAL "")
        if("${ANDROID_ABI}" STREQUAL "arm64-v8a")
            set(_arch "aarch64")
        elseif("${ANDROID_ABI}" STREQUAL "x86_64")
            set(_arch "x86_64")
        elseif("${ANDROID_ABI}" STREQUAL "armeabi-v7a")
            set(_arch "armv7")
        elseif("${ANDROID_ABI}" STREQUAL "x86")
            set(_arch "x86")
        else()
            set(_arch "other")
        endif()
    else()
        set(_proc "${CMAKE_SYSTEM_PROCESSOR}")
        if(APPLE AND DEFINED CMAKE_OSX_ARCHITECTURES)
            list(LENGTH CMAKE_OSX_ARCHITECTURES _n_osx)
            if(_n_osx EQUAL 1)
                set(_proc "${CMAKE_OSX_ARCHITECTURES}")
            endif()
        endif()
        string(TOLOWER "${_proc}" _low)
        if(_low MATCHES "^(aarch64|arm64|arm64e)$")
            set(_arch "aarch64")
        elseif(_low MATCHES "^(x86_64|amd64|x64)$")
            set(_arch "x86_64")
        elseif(_low MATCHES "^(armv7.*|armv8l|arm)$")
            set(_arch "armv7")
        elseif(_low MATCHES "^(i[3-6]86|x86)$")
            set(_arch "x86")
        else()
            set(_arch "other")
        endif()
    endif()
    set(${out_arch_var} "${_arch}" PARENT_SCOPE)
endfunction()

function(_ivaldi_param_c_decl p_name p_kind p_dtype p_dir out_decl_var)
    if(NOT "${p_name}" MATCHES "^[A-Za-z_][A-Za-z0-9_]*$")
        message(FATAL_ERROR "[Ivaldi] Invalid C identifier param name '${p_name}'")
    endif()
    if("${p_dtype}" STREQUAL "i8")
        set(_ct "int8_t")
    elseif("${p_dtype}" STREQUAL "u8")
        set(_ct "uint8_t")
    elseif("${p_dtype}" STREQUAL "i16")
        set(_ct "int16_t")
    elseif("${p_dtype}" STREQUAL "u16")
        set(_ct "uint16_t")
    elseif("${p_dtype}" STREQUAL "i32")
        set(_ct "int32_t")
    elseif("${p_dtype}" STREQUAL "u32")
        set(_ct "uint32_t")
    elseif("${p_dtype}" STREQUAL "i64")
        set(_ct "int64_t")
    elseif("${p_dtype}" STREQUAL "u64")
        set(_ct "uint64_t")
    elseif("${p_dtype}" STREQUAL "f32")
        set(_ct "float")
    elseif("${p_dtype}" STREQUAL "f64")
        set(_ct "double")
    else()
        message(FATAL_ERROR "[Ivaldi] Unsupported dtype '${p_dtype}' on param '${p_name}'")
    endif()

    if("${p_kind}" STREQUAL "buffer" AND "${p_dir}" STREQUAL "in")
        set(_decl "const ${_ct}* ${p_name}")
    elseif("${p_kind}" STREQUAL "buffer" AND ("${p_dir}" STREQUAL "out" OR "${p_dir}" STREQUAL "inout"))
        set(_decl "${_ct}* ${p_name}")
    elseif("${p_kind}" STREQUAL "scalar" AND "${p_dir}" STREQUAL "in")
        set(_decl "${_ct} ${p_name}")
    elseif("${p_kind}" STREQUAL "scalar" AND ("${p_dir}" STREQUAL "out" OR "${p_dir}" STREQUAL "inout"))
        set(_decl "${_ct}* ${p_name}")
    else()
        message(FATAL_ERROR "[Ivaldi] Unsupported kind/direction (${p_kind}, ${p_dir}) on param '${p_name}'")
    endif()
    set(${out_decl_var} "${_decl}" PARENT_SCOPE)
endfunction()

function(_ivaldi_compute_tier_flags arch tier_name math_mode extra_flags_list out_flags_var)
    set(_flags "-O3" "-fno-ident" "-ffile-prefix-map=.=.")
    set(_is_win_target FALSE)
    if(WIN32 AND NOT ANDROID AND NOT UNIX)
        set(_is_win_target TRUE)
    endif()
    if(_is_win_target)
        if(CMAKE_C_COMPILER_ID MATCHES "Clang")
            list(APPEND _flags "-mno-incremental-linker-compatible")
        endif()
    else()
        list(APPEND _flags "-fPIC")
    endif()

    set(_allow_fma FALSE)
    if("${arch}" STREQUAL "x86_64" AND "${tier_name}" STREQUAL "generic")
        list(APPEND _flags
            "-march=x86-64"
            "-mno-sse3" "-mno-ssse3" "-mno-sse4.1" "-mno-sse4.2"
            "-mno-avx" "-mno-avx2" "-mno-avx512f" "-mno-fma"
            "-mno-bmi" "-mno-bmi2" "-mno-f16c" "-mno-lzcnt" "-mno-popcnt"
        )
    elseif("${arch}" STREQUAL "x86_64" AND "${tier_name}" STREQUAL "x86-64-v3")
        list(APPEND _flags
            "-march=x86-64-v3"
            "-mno-avx512f" "-mno-avx512vl" "-mno-avx512bw" "-mno-avx512dq" "-mno-avx512cd"
        )
        set(_allow_fma TRUE)
    elseif("${arch}" STREQUAL "x86_64" AND "${tier_name}" STREQUAL "x86-64-v4")
        list(APPEND _flags
            "-march=x86-64-v4"
            "-mno-avx512vbmi" "-mno-avx512vbmi2" "-mno-avx512vnni"
            "-mno-avx512bitalg" "-mno-avx512vpopcntdq" "-mno-avx512vp2intersect"
            "-mno-gfni" "-mno-vaes" "-mno-vpclmulqdq"
        )
        set(_allow_fma TRUE)
    elseif("${arch}" STREQUAL "aarch64" AND "${tier_name}" STREQUAL "generic")
        if(NOT APPLE)
            list(APPEND _flags "-march=armv8-a")
        endif()
    elseif("${arch}" STREQUAL "aarch64" AND "${tier_name}" STREQUAL "armv8.2-dotprod")
        list(APPEND _flags "-march=armv8.2-a+fp16+dotprod")
    elseif("${arch}" STREQUAL "aarch64" AND "${tier_name}" STREQUAL "armv9-sve2")
        list(APPEND _flags "-march=armv8.2-a+fp16+dotprod+i8mm+sve2")
    elseif(NOT "${tier_name}" STREQUAL "generic")
        message(FATAL_ERROR "[Ivaldi] Tier '${tier_name}' is not supported for target arch '${arch}'")
    endif()

    set(_saw_no_math_errno FALSE)
    set(_saw_fma FALSE)
    foreach(_ef IN LISTS extra_flags_list)
        if("${_ef}" STREQUAL "-fno-math-errno")
            set(_saw_no_math_errno TRUE)
        elseif("${_ef}" STREQUAL "-mfma")
            set(_saw_fma TRUE)
        endif()
    endforeach()

    if("${math_mode}" STREQUAL "ieee_strict")
        if(_saw_no_math_errno)
            list(APPEND _flags "-fno-math-errno")
        endif()
        list(APPEND _flags "-fno-fast-math")
        if(_saw_fma AND _allow_fma AND "${arch}" STREQUAL "x86_64")
            list(APPEND _flags "-mfma")
        endif()
        list(APPEND _flags "-ffp-contract=off")
    elseif("${math_mode}" STREQUAL "fma_fast")
        if(_allow_fma AND "${arch}" STREQUAL "x86_64")
            list(APPEND _flags "-mfma")
        endif()
        list(APPEND _flags "-ffp-contract=fast" "-fno-math-errno")
    else()
        message(FATAL_ERROR "[Ivaldi] Unsupported compile_profile.math_mode '${math_mode}'")
    endif()

    set(${out_flags_var} "${_flags}" PARENT_SCOPE)
endfunction()

function(ivaldi_add_kernel target_name)
    if("${target_name}" STREQUAL "")
        message(FATAL_ERROR "ivaldi_add_kernel: <target_name> is required")
    endif()
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.31)
        cmake_policy(SET CMP0174 NEW)
    endif()

    set(_has_pin_kw FALSE)
    if("EXPECTED_LOCK_SHA256" IN_LIST ARGN)
        set(_has_pin_kw TRUE)
    endif()

    cmake_parse_arguments(IVALDI "" "BUNDLE_DIR;EXPECTED_LOCK_SHA256" "" ${ARGN})
    if(IVALDI_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR "ivaldi_add_kernel(${target_name}): unexpected arguments: ${IVALDI_UNPARSED_ARGUMENTS}")
    endif()
    if("EXPECTED_LOCK_SHA256" IN_LIST IVALDI_KEYWORDS_MISSING_VALUES OR (_has_pin_kw AND "${IVALDI_EXPECTED_LOCK_SHA256}" STREQUAL ""))
        message(FATAL_ERROR "ivaldi_add_kernel(${target_name}): EXPECTED_LOCK_SHA256 cannot be empty")
    endif()
    if(NOT DEFINED IVALDI_BUNDLE_DIR OR "${IVALDI_BUNDLE_DIR}" STREQUAL "")
        message(FATAL_ERROR "ivaldi_add_kernel(${target_name}): BUNDLE_DIR is required")
    endif()
    if(NOT IS_DIRECTORY "${IVALDI_BUNDLE_DIR}")
        message(FATAL_ERROR "ivaldi_add_kernel(${target_name}): BUNDLE_DIR does not exist: ${IVALDI_BUNDLE_DIR}")
    endif()

    file(REAL_PATH "${IVALDI_BUNDLE_DIR}" _bundle_real)
    set(_lock_path "${_bundle_real}/ivaldi.lock.json")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_lock_path}")

    # 1. Read lockfile ONCE, normalize LF, verify optional SHA-256 pin
    _ivaldi_read_lf_sha256("${_lock_path}" _lock_json _lock_sha)
    if(DEFINED IVALDI_EXPECTED_LOCK_SHA256)
        string(STRIP "${IVALDI_EXPECTED_LOCK_SHA256}" _pin_clean)
        string(TOLOWER "${_pin_clean}" _pin_lower)
        string(LENGTH "${_pin_lower}" _pin_len)
        if(NOT _pin_len EQUAL 64 OR NOT "${_pin_lower}" MATCHES "^[0-9a-f]+$" OR NOT "${_lock_sha}" STREQUAL "${_pin_lower}")
            message(FATAL_ERROR
                "[Ivaldi] Lockfile SHA-256 mismatch for '${_lock_path}': expected '${IVALDI_EXPECTED_LOCK_SHA256}', got '${_lock_sha}'"
            )
        endif()
    endif()

    # 2. Validate lockfile schema, symbol_name, compile_profile, and params
    string(JSON _schema ERROR_VARIABLE _jerr GET "${_lock_json}" "schema")
    if(_jerr OR NOT "${_schema}" STREQUAL "ivaldi.lock/v1")
        message(FATAL_ERROR "[Ivaldi] Unsupported or missing lockfile schema '${_schema}' in '${_lock_path}'")
    endif()

    string(JSON _sym ERROR_VARIABLE _jerr GET "${_lock_json}" "symbol_name")
    if(_jerr OR NOT "${_sym}" MATCHES "^[A-Za-z_][A-Za-z0-9_]*$")
        message(FATAL_ERROR "[Ivaldi] Invalid or missing C symbol_name '${_sym}' in '${_lock_path}'")
    endif()

    string(JSON _math_mode ERROR_VARIABLE _mm_err GET "${_lock_json}" "spec_snapshot" "compile_profile" "math_mode")
    if(_mm_err)
        set(_math_mode "ieee_strict")
    endif()
    if(NOT "${_math_mode}" STREQUAL "ieee_strict" AND NOT "${_math_mode}" STREQUAL "fma_fast")
        message(FATAL_ERROR "[Ivaldi] Unsupported compile_profile.math_mode '${_math_mode}'")
    endif()

    set(_extra_flags "")
    string(JSON _ef_len ERROR_VARIABLE _ef_err LENGTH "${_lock_json}" "spec_snapshot" "compile_profile" "extra_flags")
    if(NOT _ef_err AND _ef_len GREATER 0)
        math(EXPR _ef_last "${_ef_len} - 1")
        foreach(_efi RANGE 0 ${_ef_last})
            string(JSON _ef_raw ERROR_VARIABLE _ef_i_err GET "${_lock_json}" "spec_snapshot" "compile_profile" "extra_flags" ${_efi})
            if(NOT _ef_i_err AND NOT "${_ef_raw}" STREQUAL "")
                string(FIND "${_ef_raw}" ";" _semi_pos)
                if(NOT _semi_pos EQUAL -1)
                    message(FATAL_ERROR "[Ivaldi] Forbidden semicolon in compile_profile.extra_flags: '${_ef_raw}'")
                endif()
                separate_arguments(_ef_parts UNIX_COMMAND "${_ef_raw}")
                foreach(_ef_tok IN LISTS _ef_parts)
                    if("${_ef_tok}" MATCHES "^(-fplugin|-include|-imacros|-Xclang|-B|--sysroot|-specs=|-Wl,)")
                        message(FATAL_ERROR "[Ivaldi] Forbidden unsafe flag in compile_profile.extra_flags: '${_ef_tok}'")
                    endif()
                endforeach()
                list(APPEND _extra_flags ${_ef_parts})
            endif()
        endforeach()
    endif()

    string(JSON _p_len ERROR_VARIABLE _jerr LENGTH "${_lock_json}" "spec_snapshot" "params")
    if(_jerr)
        message(FATAL_ERROR "[Ivaldi] Lockfile missing spec_snapshot.params array in '${_lock_path}'")
    endif()
    set(_param_decls_list "")
    set(_param_names_list "")
    if(_p_len GREATER 0)
        math(EXPR _p_last "${_p_len} - 1")
        foreach(_pi RANGE 0 ${_p_last})
            string(JSON _pn ERROR_VARIABLE _e1 GET "${_lock_json}" "spec_snapshot" "params" ${_pi} "name")
            string(JSON _pk ERROR_VARIABLE _e2 GET "${_lock_json}" "spec_snapshot" "params" ${_pi} "kind")
            string(JSON _pd ERROR_VARIABLE _e3 GET "${_lock_json}" "spec_snapshot" "params" ${_pi} "dtype")
            string(JSON _pdir ERROR_VARIABLE _e4 GET "${_lock_json}" "spec_snapshot" "params" ${_pi} "direction")
            if(_e1 OR _e2 OR _e3 OR _e4)
                message(FATAL_ERROR "[Ivaldi] Malformed param entry at index ${_pi} in '${_lock_path}'")
            endif()
            _ivaldi_param_c_decl("${_pn}" "${_pk}" "${_pd}" "${_pdir}" _p_cdecl)
            list(APPEND _param_decls_list "${_p_cdecl}")
            list(APPEND _param_names_list "${_pn}")
        endforeach()
    endif()
    if(_param_decls_list)
        string(JOIN ", " _param_decls ${_param_decls_list})
        string(JOIN ", " _param_names ${_param_names_list})
        set(_call_tier_decls "int32_t ivaldi_requested_tier, ${_param_decls}")
    else()
        set(_param_decls "void")
        set(_param_names "")
        set(_call_tier_decls "int32_t ivaldi_requested_tier")
    endif()

    # 3. Verify EVERY locked tier source file (even non-target tiers) & select target-matching tiers
    _ivaldi_detect_target_arch(_target_arch)
    string(JSON _t_len ERROR_VARIABLE _jerr LENGTH "${_lock_json}" "tiers")
    if(_jerr OR _t_len LESS 1)
        message(FATAL_ERROR "[Ivaldi] Lockfile 'tiers' must be a non-empty array in '${_lock_path}'")
    endif()

    set(_gen_dir "${CMAKE_CURRENT_BINARY_DIR}/ivaldi_gen_${target_name}")
    file(MAKE_DIRECTORY "${_gen_dir}")

    set(_export_preamble
"#ifndef IVALDI_EXPORT
#if defined(_WIN32) || defined(__CYGWIN__)
#  if defined(IVALDI_STATIC_OBJECT)
#    define IVALDI_EXPORT
#  else
#    define IVALDI_EXPORT __declspec(dllexport)
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define IVALDI_EXPORT __attribute__((visibility(\"default\")))
#else
#  define IVALDI_EXPORT
#endif
#endif
")

    set(_seen_tiers "")
    set(_seen_levels "")
    set(_active_tiers "")
    set(_active_sources "")
    set(_has_generic FALSE)
    set(_has_x86_v3 FALSE)
    set(_has_x86_v4 FALSE)
    set(_has_arm_dp FALSE)
    set(_has_arm_sve2 FALSE)

    math(EXPR _t_last "${_t_len} - 1")
    foreach(_ti RANGE 0 ${_t_last})
        string(JSON _t_name ERROR_VARIABLE _e1 GET "${_lock_json}" "tiers" ${_ti} "tier")
        string(JSON _t_lvl ERROR_VARIABLE _e2 GET "${_lock_json}" "tiers" ${_ti} "level")
        string(JSON _t_ident ERROR_VARIABLE _e3 GET "${_lock_json}" "tiers" ${_ti} "c_ident")
        string(JSON _t_rel ERROR_VARIABLE _e4 GET "${_lock_json}" "tiers" ${_ti} "source_relpath")
        string(JSON _t_exp_sha ERROR_VARIABLE _e5 GET "${_lock_json}" "tiers" ${_ti} "source_sha256")
        if(_e1 OR _e2 OR _e3 OR _e4 OR _e5)
            message(FATAL_ERROR "[Ivaldi] Malformed tier entry at index ${_ti} in '${_lock_path}'")
        endif()

        if("${_t_name}" IN_LIST _seen_tiers)
            message(FATAL_ERROR "[Ivaldi] Duplicate tier '${_t_name}' in '${_lock_path}'")
        endif()
        list(APPEND _seen_tiers "${_t_name}")

        set(_tuple_ok FALSE)
        set(_t_arch_key "")
        if("${_t_name}" STREQUAL "generic" AND "${_t_lvl}" STREQUAL "1" AND "${_t_ident}" STREQUAL "generic")
            set(_tuple_ok TRUE)
            set(_t_arch_key "any:${_t_lvl}")
        elseif("${_t_name}" STREQUAL "x86-64-v3" AND "${_t_lvl}" STREQUAL "3" AND "${_t_ident}" STREQUAL "x86_64_v3")
            set(_tuple_ok TRUE)
            set(_t_arch_key "x86_64:${_t_lvl}")
        elseif("${_t_name}" STREQUAL "x86-64-v4" AND "${_t_lvl}" STREQUAL "4" AND "${_t_ident}" STREQUAL "x86_64_v4")
            set(_tuple_ok TRUE)
            set(_t_arch_key "x86_64:${_t_lvl}")
        elseif("${_t_name}" STREQUAL "armv8.2-dotprod" AND "${_t_lvl}" STREQUAL "2" AND "${_t_ident}" STREQUAL "armv8_2_dotprod")
            set(_tuple_ok TRUE)
            set(_t_arch_key "aarch64:${_t_lvl}")
        elseif("${_t_name}" STREQUAL "armv9-sve2" AND "${_t_lvl}" STREQUAL "3" AND "${_t_ident}" STREQUAL "armv9_sve2")
            set(_tuple_ok TRUE)
            set(_t_arch_key "aarch64:${_t_lvl}")
        endif()
        if(NOT _tuple_ok)
            message(FATAL_ERROR "[Ivaldi] Non-canonical tier tuple (${_t_name}, level=${_t_lvl}, c_ident=${_t_ident})")
        endif()

        if("${_t_arch_key}" IN_LIST _seen_levels)
            message(FATAL_ERROR "[Ivaldi] Duplicate tier level '${_t_arch_key}' in '${_lock_path}'")
        endif()
        list(APPEND _seen_levels "${_t_arch_key}")

        string(TOLOWER "${_t_exp_sha}" _t_exp_sha_lower)
        string(LENGTH "${_t_exp_sha_lower}" _t_sha_len)
        if(NOT _t_sha_len EQUAL 64 OR NOT "${_t_exp_sha_lower}" MATCHES "^[0-9a-f]+$")
            message(FATAL_ERROR "[Ivaldi] Invalid source_sha256 '${_t_exp_sha}' for tier '${_t_name}'")
        endif()

        _ivaldi_resolve_contained_path("${_bundle_real}" "${_t_rel}" "tier '${_t_name}' source" _t_src_abs)
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_t_src_abs}")
        _ivaldi_read_lf_sha256("${_t_src_abs}" _t_src_lf _t_src_sha)
        if(NOT "${_t_src_sha}" STREQUAL "${_t_exp_sha_lower}")
            message(FATAL_ERROR
                "[Ivaldi] Source SHA-256 tamper/mismatch for tier '${_t_name}' ('${_t_src_abs}'): "
                "expected '${_t_exp_sha_lower}', got '${_t_src_sha}'"
            )
        endif()

        # Check whether this tier applies to the active build target architecture
        set(_tier_selected FALSE)
        if("${_t_name}" STREQUAL "generic")
            set(_tier_selected TRUE)
            set(_has_generic TRUE)
        elseif("${_target_arch}" STREQUAL "aarch64" AND ("${_t_name}" STREQUAL "armv8.2-dotprod" OR "${_t_name}" STREQUAL "armv9-sve2"))
            set(_tier_selected TRUE)
            if("${_t_name}" STREQUAL "armv8.2-dotprod")
                set(_has_arm_dp TRUE)
            elseif("${_t_name}" STREQUAL "armv9-sve2")
                set(_has_arm_sve2 TRUE)
            endif()
        elseif("${_target_arch}" STREQUAL "x86_64" AND ("${_t_name}" STREQUAL "x86-64-v3" OR "${_t_name}" STREQUAL "x86-64-v4"))
            set(_tier_selected TRUE)
            if("${_t_name}" STREQUAL "x86-64-v3")
                set(_has_x86_v3 TRUE)
            elseif("${_t_name}" STREQUAL "x86-64-v4")
                set(_has_x86_v4 TRUE)
            endif()
        endif()

        if(_tier_selected)
            set(_inner_file "inner_${_t_ident}.c")
            set(_wrap_file "${_gen_dir}/tier_${_t_ident}.c")
            _ivaldi_write_if_changed("${_gen_dir}/${_inner_file}" "${_t_src_lf}")
            set(_wrap_code
"/* Auto-generated Ivaldi portable ISA tier translation unit wrapper */
#define IVALDI_STATIC_OBJECT 1
${_export_preamble}#define ${_sym} ${_sym}_ivaldi_${_t_ident}
#include \"${_inner_file}\"
")
            _ivaldi_write_if_changed("${_wrap_file}" "${_wrap_code}")
            _ivaldi_compute_tier_flags("${_target_arch}" "${_t_name}" "${_math_mode}" "${_extra_flags}" _t_flags)
            set_source_files_properties("${_wrap_file}" PROPERTIES COMPILE_OPTIONS "${_t_flags}")
            list(APPEND _active_tiers "${_t_name}")
            list(APPEND _active_sources "${_wrap_file}")
        endif()
    endforeach()

    if(NOT _has_generic)
        message(FATAL_ERROR "[Ivaldi] Lockfile '${_lock_path}' lacks mandatory 'generic' tier for arch '${_target_arch}'")
    endif()

    # 4. Generate stateless, zero-.bss target-matched runtime ISA dispatcher
    set(_disp_code
"/* Auto-generated Ivaldi Zero-Dependency Cross-Device Runtime ISA Dispatcher */
#include <stdint.h>
#define IVALDI_STATIC_OBJECT 1
${_export_preamble}
extern int32_t ${_sym}_ivaldi_generic(${_param_decls});
")
    if(_has_arm_dp)
        string(APPEND _disp_code "extern int32_t ${_sym}_ivaldi_armv8_2_dotprod(${_param_decls});\n")
    endif()
    if(_has_arm_sve2)
        string(APPEND _disp_code "extern int32_t ${_sym}_ivaldi_armv9_sve2(${_param_decls});\n")
    endif()
    if(_has_x86_v3)
        string(APPEND _disp_code "extern int32_t ${_sym}_ivaldi_x86_64_v3(${_param_decls});\n")
    endif()
    if(_has_x86_v4)
        string(APPEND _disp_code "extern int32_t ${_sym}_ivaldi_x86_64_v4(${_param_decls});\n")
    endif()

    if(_has_arm_dp OR _has_arm_sve2)
        set(_ret_arm_sve2_fallback 1)
        if(_has_arm_dp)
            set(_ret_arm_sve2_fallback 2)
        endif()
        set(_ret_arm_sve2_compile ${_ret_arm_sve2_fallback})
        if(_has_arm_sve2)
            set(_ret_arm_sve2_compile 3)
        endif()
        string(APPEND _disp_code "
#if defined(__aarch64__) || defined(_M_ARM64)
#if defined(__ANDROID__) || defined(__linux__)
#include <sys/auxv.h>
#ifndef AT_HWCAP
#define AT_HWCAP 16
#endif
#ifndef AT_HWCAP2
#define AT_HWCAP2 26
#endif
#ifndef HWCAP_ASIMD
#define HWCAP_ASIMD (1UL << 1)
#endif
#ifndef HWCAP_CRC32
#define HWCAP_CRC32 (1UL << 7)
#endif
#ifndef HWCAP_ATOMICS
#define HWCAP_ATOMICS (1UL << 8)
#endif
#ifndef HWCAP_FPHP
#define HWCAP_FPHP (1UL << 9)
#endif
#ifndef HWCAP_ASIMDHP
#define HWCAP_ASIMDHP (1UL << 10)
#endif
#ifndef HWCAP_ASIMDRDM
#define HWCAP_ASIMDRDM (1UL << 12)
#endif
#ifndef HWCAP_DCPOP
#define HWCAP_DCPOP (1UL << 16)
#endif
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1UL << 20)
#endif
#ifndef HWCAP_SVE
#define HWCAP_SVE (1UL << 22)
#endif
#ifndef HWCAP2_SVE2
#define HWCAP2_SVE2 (1UL << 1)
#endif
#ifndef HWCAP2_SVEI8MM
#define HWCAP2_SVEI8MM (1UL << 9)
#endif
#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM (1UL << 13)
#endif
static inline int32_t ivaldi_detect_host_tier(void) {
    const unsigned long hwcap = getauxval(AT_HWCAP);
    const unsigned long need_dp =
        (unsigned long)(HWCAP_ASIMD) | (unsigned long)(HWCAP_CRC32) |
        (unsigned long)(HWCAP_ATOMICS) | (unsigned long)(HWCAP_FPHP) |
        (unsigned long)(HWCAP_ASIMDHP) | (unsigned long)(HWCAP_ASIMDRDM) |
        (unsigned long)(HWCAP_DCPOP) | (unsigned long)(HWCAP_ASIMDDP);
    if ((hwcap & need_dp) != need_dp) return 1;
")
        if(_has_arm_sve2)
            string(APPEND _disp_code "    if ((hwcap & (unsigned long)(HWCAP_SVE)) != 0UL) {
        const unsigned long hwcap2 = getauxval(AT_HWCAP2);
        const unsigned long need_sve2 =
            (unsigned long)(HWCAP2_SVE2) | (unsigned long)(HWCAP2_SVEI8MM) |
            (unsigned long)(HWCAP2_I8MM);
        if ((hwcap2 & need_sve2) == need_sve2) {
            return 3;
        }
    }
")
        endif()
        string(APPEND _disp_code "    return ${_ret_arm_sve2_fallback};
}
#else
static inline int32_t ivaldi_detect_host_tier(void) { return 1; }
#endif
#else
static inline int32_t ivaldi_detect_host_tier(void) { return 1; }
#endif
")
    elseif(_has_x86_v3 OR _has_x86_v4)
        string(APPEND _disp_code "
#if defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER) && !defined(__clang__) && !defined(__GNUC__)
#include <intrin.h>
static __inline void ivaldi_cpuid_query(uint32_t leaf, uint32_t subleaf, uint32_t out[4]) {
    int regs[4];
    __cpuidex(regs, (int)leaf, (int)subleaf);
    out[0] = (uint32_t)regs[0];
    out[1] = (uint32_t)regs[1];
    out[2] = (uint32_t)regs[2];
    out[3] = (uint32_t)regs[3];
}
static __inline uint64_t ivaldi_xgetbv_query(uint32_t idx) {
    return (uint64_t)_xgetbv((unsigned int)idx);
}
#else
static inline void ivaldi_cpuid_query(uint32_t leaf, uint32_t subleaf, uint32_t out[4]) {
    __asm__ __volatile__(\"cpuid\"
                         : \"=a\"(out[0]), \"=b\"(out[1]), \"=c\"(out[2]), \"=d\"(out[3])
                         : \"a\"(leaf), \"c\"(subleaf));
}
static inline uint64_t ivaldi_xgetbv_query(uint32_t idx) {
    uint32_t eax, edx;
    __asm__ __volatile__(\"xgetbv\" : \"=a\"(eax), \"=d\"(edx) : \"c\"(idx));
    return ((uint64_t)edx << 32) | eax;
}
#endif
static inline int32_t ivaldi_detect_host_tier(void) {
    uint32_t r0[4];
    ivaldi_cpuid_query(0u, 0u, r0);
    if (r0[0] < 7u) return 1;
    uint32_t r1[4];
    ivaldi_cpuid_query(1u, 0u, r1);
    const uint32_t need_ecx1 = (1u << 27) | (1u << 28) | (1u << 12) | (1u << 22) | (1u << 29) | (1u << 23) | (1u << 20);
    if ((r1[2] & need_ecx1) != need_ecx1) return 1;
    const uint64_t xcr0 = ivaldi_xgetbv_query(0u);
    if ((xcr0 & 0x6ULL) != 0x6ULL) return 1;
    uint32_t r7[4];
    ivaldi_cpuid_query(7u, 0u, r7);
    const uint32_t need_ebx7_v3 = (1u << 3) | (1u << 5) | (1u << 8);
    if ((r7[1] & need_ebx7_v3) != need_ebx7_v3) return 1;
    uint32_t r_ext[4];
    ivaldi_cpuid_query(0x80000000u, 0u, r_ext);
    if (r_ext[0] < 0x80000001u) return 1;
    ivaldi_cpuid_query(0x80000001u, 0u, r_ext);
    if ((r_ext[2] & (1u << 5)) == 0u) return 1;
")
        if(_has_x86_v4)
            string(APPEND _disp_code "    const uint32_t need_ebx7_v4 = (1u << 16) | (1u << 17) | (1u << 28) | (1u << 30) | (1u << 31);
    if (((r7[1] & need_ebx7_v4) == need_ebx7_v4) && ((xcr0 & 0xE6ULL) == 0xE6ULL)) {
        return 4;
    }
")
        endif()
        if(_has_x86_v3)
            string(APPEND _disp_code "    return 3;\n")
        else()
            string(APPEND _disp_code "    return 1;\n")
        endif()
        string(APPEND _disp_code "}
#else
static inline int32_t ivaldi_detect_host_tier(void) { return 1; }
#endif
")
    else()
        string(APPEND _disp_code "
static inline int32_t ivaldi_detect_host_tier(void) { return 1; }
")
    endif()

    string(APPEND _disp_code "
IVALDI_EXPORT int32_t ${_sym}_ivaldi_tier_level(void) {
    return ivaldi_detect_host_tier();
}

IVALDI_EXPORT int32_t ${_sym}_ivaldi_call_tier(${_call_tier_decls}) {
    const int32_t host_max = ivaldi_detect_host_tier();
    if (ivaldi_requested_tier > host_max) {
        return -2;
    }
")
    if(_has_x86_v4)
        string(APPEND _disp_code "    if (ivaldi_requested_tier == 4) return ${_sym}_ivaldi_x86_64_v4(${_param_names});\n")
    endif()
    if(_has_x86_v3)
        string(APPEND _disp_code "    if (ivaldi_requested_tier == 3) return ${_sym}_ivaldi_x86_64_v3(${_param_names});\n")
    endif()
    if(_has_arm_sve2)
        string(APPEND _disp_code "    if (ivaldi_requested_tier == 3) return ${_sym}_ivaldi_armv9_sve2(${_param_names});\n")
    endif()
    if(_has_arm_dp)
        string(APPEND _disp_code "    if (ivaldi_requested_tier == 2) return ${_sym}_ivaldi_armv8_2_dotprod(${_param_names});\n")
    endif()
    string(APPEND _disp_code "    if (ivaldi_requested_tier == 1) return ${_sym}_ivaldi_generic(${_param_names});
    return -2;
}

IVALDI_EXPORT int32_t ${_sym}(${_param_decls}) {
    const int32_t tier = ivaldi_detect_host_tier();
")
    if(_has_x86_v4)
        string(APPEND _disp_code "    if (tier >= 4) return ${_sym}_ivaldi_x86_64_v4(${_param_names});\n")
    endif()
    if(_has_x86_v3)
        string(APPEND _disp_code "    if (tier >= 3) return ${_sym}_ivaldi_x86_64_v3(${_param_names});\n")
    endif()
    if(_has_arm_sve2)
        string(APPEND _disp_code "    if (tier >= 3) return ${_sym}_ivaldi_armv9_sve2(${_param_names});\n")
    endif()
    if(_has_arm_dp)
        string(APPEND _disp_code "    if (tier >= 2) return ${_sym}_ivaldi_armv8_2_dotprod(${_param_names});\n")
    endif()
    string(APPEND _disp_code "    return ${_sym}_ivaldi_generic(${_param_names});
}
")

    set(_disp_file "${_gen_dir}/dispatch.c")
    _ivaldi_write_if_changed("${_disp_file}" "${_disp_code}")
    _ivaldi_compute_tier_flags("${_target_arch}" "generic" "ieee_strict" "" _disp_flags)
    set_source_files_properties("${_disp_file}" PROPERTIES COMPILE_OPTIONS "${_disp_flags}")

    # 5. Create STATIC library target with -fPIC and clean public header include dir
    add_library("${target_name}" STATIC "${_disp_file}" ${_active_sources})
    set_target_properties("${target_name}" PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        LINKER_LANGUAGE C
    )
    if(UNIX OR ANDROID)
        target_link_libraries("${target_name}" PUBLIC m)
    endif()

    string(JSON _hdr_rel ERROR_VARIABLE _hdr_err GET "${_lock_json}" "header_file")
    if(NOT _hdr_err AND NOT "${_hdr_rel}" STREQUAL "")
        _ivaldi_resolve_contained_path("${_bundle_real}" "${_hdr_rel}" "header_file" _hdr_abs)
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_hdr_abs}")
        get_filename_component(_hdr_name "${_hdr_abs}" NAME)
        set(_inc_dir "${_gen_dir}/include")
        file(MAKE_DIRECTORY "${_inc_dir}")
        _ivaldi_read_lf_sha256("${_hdr_abs}" _hdr_lf _hdr_sha)
        string(JSON _exp_hdr_sha ERROR_VARIABLE _exp_hdr_err GET "${_lock_json}" "header_sha256")
        if(NOT _exp_hdr_err AND NOT "${_exp_hdr_sha}" STREQUAL "")
            string(TOLOWER "${_exp_hdr_sha}" _exp_hdr_lower)
            string(LENGTH "${_exp_hdr_lower}" _exp_hdr_len)
            if(NOT _exp_hdr_len EQUAL 64 OR NOT "${_exp_hdr_lower}" MATCHES "^[0-9a-f]+$" OR NOT "${_hdr_sha}" STREQUAL "${_exp_hdr_lower}")
                message(FATAL_ERROR
                    "[Ivaldi] Header SHA-256 tamper/mismatch for '${_hdr_abs}': expected '${_exp_hdr_sha}', got '${_hdr_sha}'"
                )
            endif()
        endif()
        _ivaldi_write_if_changed("${_inc_dir}/${_hdr_name}" "${_hdr_lf}")
        target_include_directories("${target_name}" PUBLIC "${_inc_dir}")
    endif()

    string(JOIN ", " _active_tiers_str ${_active_tiers})
    message(STATUS "[Ivaldi] Configured kernel target '${target_name}' (symbol=${_sym}, arch=${_target_arch}, tiers=[${_active_tiers_str}])")
endfunction()
