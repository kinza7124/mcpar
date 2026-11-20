// M0 smoke binary: every rank/thread reports itself.
#include <mpi.h>
#include <omp.h>
#include <cstdio>

int main(int argc, char** argv) {
  int provided = 0;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
  int rank = 0, size = 1, len = 0;
  char host[MPI_MAX_PROCESSOR_NAME];
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  MPI_Get_processor_name(host, &len);
#pragma omp parallel
  {
#pragma omp critical
    std::printf("hello from rank %d/%d thread %d/%d on %s\n", rank, size, omp_get_thread_num(),
                omp_get_num_threads(), host);
  }
  MPI_Finalize();
  return 0;
}
