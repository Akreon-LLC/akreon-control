include(FetchContent)
# Overrides are checked before installed packages. Existing targets are reused.
# Keep the source pin independent of the minimum compatible installed version.
function(akreon_resolve_dependency name package target minimum_version source_tag)
  string(TOUPPER "${name}" upper)
  set(AKREON_${upper}_GIT_REPOSITORY "https://github.com/Akreon-LLC/akreon-${name}.git" CACHE STRING "Dependency repository URL (HTTPS or SSH)")
  set(AKREON_${upper}_GIT_TAG "${source_tag}" CACHE STRING "Compatible dependency tag or immutable commit")
  if(TARGET ${target})
    return()
  endif()
  if(NOT FETCHCONTENT_SOURCE_DIR_AKREON_${upper})
    find_package(${package} ${minimum_version} CONFIG QUIET)
    if(TARGET ${target})
      return()
    endif()
  endif()
  FetchContent_Declare(akreon_${name}
    GIT_REPOSITORY "${AKREON_${upper}_GIT_REPOSITORY}"
    GIT_TAG "${AKREON_${upper}_GIT_TAG}")
  FetchContent_MakeAvailable(akreon_${name})
endfunction()
