add_executable(qwengine-rdma-bench qwengine_rdma_bench.cu)
qwengine_cuda_target(qwengine-rdma-bench)
qwengine_internal_includes(qwengine-rdma-bench)
target_link_libraries(qwengine-rdma-bench PRIVATE
  qwengine_comm
  CUDA::cudart
  Threads::Threads
)
