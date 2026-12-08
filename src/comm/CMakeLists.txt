find_library(IBVERBS_LIB ibverbs REQUIRED)

add_library(qwengine_comm STATIC
  idle_heartbeat.cpp
  rdma_transport.cpp
  allreduce_kernels.cu
)
qwengine_cuda_target(qwengine_comm)
qwengine_internal_includes(qwengine_comm)
target_include_directories(qwengine_comm PUBLIC
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/include
)
target_link_libraries(qwengine_comm PUBLIC
  CUDA::cudart
  Threads::Threads
  ${IBVERBS_LIB}
)
