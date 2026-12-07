add_library(qwengine_cache STATIC
  kv_allocator.cpp
  gdn_pool_allocator.cpp
  radix_tree.cpp
  scheduler.cpp
)
qwengine_internal_includes(qwengine_cache)
target_include_directories(qwengine_cache PUBLIC
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src)
