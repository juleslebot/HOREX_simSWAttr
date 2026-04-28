INPUT: Run name, path to config, source, mesh, nb of cpu (, cpu or gpu?)
OUTPUT: specfem2d output files

# # ! ./configure --with-mpi FLAGS_CHECK="-O2 -Wall -Wno-do-subscript -Wno-conversion -Wno-maybe-uninitialized" MPI_INC=/opt/homebrew/Cellar/open-mpi/5.0.9/include
# ! ./configure CC=icc FC=ifort MPIFC=mpif90 MPI_INC=/opt/homebrew/Cellar/open-mpi/5.0.9/include
# # parallel version w/ CUDA support
# # --with-cuda=cuda10 CUDA_LIB=/usr/local/cuda/lib64 ==> CUDA INSTALLER DOES NOT WORK ON MACOS, BUT GPU COMPILER SEEMS TO BE FINE

# ! make clean
# ! make -j2 all

# ! ./bin/xmeshfem2D
# ! mpirun -np 8 ./bin/xmeshfem2D > OUTPUT_FILES/xmeshfem2D.log

# ! ./bin/xspecfem2D
# ! mpirun -np 8 ./bin/xspecfem2D > OUTPUT_FILES/xspecfem2D.log

# %cd /Users/mantle8/
# if os.path.exists(f"run_specfem2d/{run_name}"):
#     print("Warning: OVERWRITING A PREVIOUS SAVE")
# shutil.copytree('specfem2d/OUTPUT_FILES', f"run_specfem2d/{run_name}/OUTPUT_FILES/",dirs_exist_ok=True)
# shutil.copytree('specfem2d/DATA', f"run_specfem2d/{run_name}/DATA/",dirs_exist_ok=True)

# %cd /Users/mantle8/specfem2d/
# ! rm OUTPUT_FILES/*
# ! rm DATA/proc*_rho_vp_vs.dat
# ! rm DATA/STATIONS
