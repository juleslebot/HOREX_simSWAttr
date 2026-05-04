#!/bin/bash
# INPUT: Run name (-n), path to config (-c), source (-s), mesh (-m), nb of cpu, processors (-p), (, cpu or gpu?)
# OUTPUT: specfem2d output files

ENV=""
SPECFEM_DIRECTORY="specfem2d"
SAVE_DIRECTORY="run_specfem2d"
PYTHON=which python

mamba activate $ENV
echo "succesfully activated $ENV"

PYTHON_SCRIPT=$0

PYTHON 

# INPUT: run_name, root path for specfem output, Periods to compute for
# OUTPUT: Figures sk + dispersion, netcdf of theorical results