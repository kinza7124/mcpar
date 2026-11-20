// Catch2 main that initialises MPI (singleton mode works without mpirun).
#include <mpi.h>

#include <catch2/catch_session.hpp>

int main(int argc, char** argv) {
  int provided = 0;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
  const int rc = Catch::Session().run(argc, argv);
  MPI_Finalize();
  return rc;
}
