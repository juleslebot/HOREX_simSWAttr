#!/usr/bin/env bash
set -euo pipefail

# INPUT: run name (-n), Par_file/config (-c), SOURCE file (-s), mesh/model file or directory (-m), CPUs (-p)
# OUTPUT: SPECFEM2D DATA and OUTPUT_FILES copied to ${SAVE_DIRECTORY}/${RUN_NAME}

PYTHON="${PYTHON:-python}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
export PYTHONPATH="$PROJECT_ROOT/src:${PYTHONPATH:-}"

CONFIG_PATH="${HOREX_CONFIG:-$PROJECT_ROOT/config/horex_config.toml}"

config_value() {
    "$PYTHON" -m SWanalyz.config value "$1" --config "$CONFIG_PATH"
}

config_path() {
    "$PYTHON" -m SWanalyz.config path "$1" --config "$CONFIG_PATH"
}

ENV_NAME="${SPECFEM_ENV:-${HOREX_ENV:-$(config_value environment.mamba_env)}}"
SPECFEM_DIRECTORY="${SPECFEM_DIRECTORY:-$(config_path paths.specfem2d_root)}"
SAVE_DIRECTORY="${SAVE_DIRECTORY:-$(config_path paths.run_root)}"
CC_BIN="${CC:-$(config_value build.cc)}"
FC_BIN="${FC:-$(config_value build.fc)}"
MPIFC_BIN="${MPIFC:-$(config_value build.mpifc)}"
MPI_INC="${MPI_INC:-$(config_path build.mpi_include)}"
NB_CPU=1

RUN_NAME=""
CONFIG=""
SOURCE=""
MESH=""
CALLING_DIRECTORY="$PWD"

usage() {
    cat <<EOF
Usage: $(basename "$0") -n RUN_NAME [-c PAR_FILE] [-s SOURCE_FILE] [-m MESH_FILE_OR_DIR] [-p NB_CPU]

Environment overrides:
  SPECFEM_ENV          Optional mamba environment to activate.
  HOREX_CONFIG         Workflow TOML config. Default: config/horex_config.toml
  SPECFEM_DIRECTORY   SPECFEM2D checkout. Default: config paths.specfem2d_root
  SAVE_DIRECTORY      Output archive root. Default: config paths.run_root
  CC, FC, MPIFC       Compilers. Defaults: config build.cc/fc/mpifc
  MPI_INC             MPI include directory. Default: config build.mpi_include
EOF
}

die() {
    echo "Error: $*" >&2
    exit 1
}

need_command() {
    command -v "$1" >/dev/null 2>&1 || die "required command not found: $1"
}

make_absolute_path() {
    local path="$1"

    if [[ "$path" == "~" || "$path" == "~/"* ]]; then
        path="${path/#\~/$HOME}"
    fi
    if [[ "$path" == /* ]]; then
        printf '%s\n' "$path"
    else
        printf '%s/%s\n' "$CALLING_DIRECTORY" "$path"
    fi
}

copy_file() {
    local source_path="$1"
    local destination_path="$2"
    local label="$3"

    [[ -f "$source_path" ]] || die "$label file not found: $source_path"
    cp "$source_path" "$destination_path"
}

stage_mesh() {
    local mesh_path="$1"

    [[ -e "$mesh_path" ]] || die "mesh path not found: $mesh_path"
    if [[ -d "$mesh_path" ]]; then
        cp -R "$mesh_path" "DATA/"
    else
        cp "$mesh_path" "DATA/"
    fi
}

while getopts ":n:c:s:m:p:h" opt; do
    case "$opt" in
        n) RUN_NAME="$OPTARG" ;;
        c) CONFIG="$OPTARG" ;;
        s) SOURCE="$OPTARG" ;;
        m) MESH="$OPTARG" ;;
        p) NB_CPU="$OPTARG" ;;
        h)
            usage
            exit 0
            ;;
        :)
            usage >&2
            die "option -$OPTARG requires an argument"
            ;;
        \?)
            usage >&2
            die "invalid option: -$OPTARG"
            ;;
    esac
done
shift $((OPTIND - 1))

[[ $# -eq 0 ]] || die "unexpected argument(s): $*"
[[ -n "$RUN_NAME" ]] || die "run name is required. Use -n RUN_NAME"
[[ "$NB_CPU" =~ ^[1-9][0-9]*$ ]] || die "CPU count must be a positive integer: $NB_CPU"

SPECFEM_DIRECTORY="$(make_absolute_path "$SPECFEM_DIRECTORY")"
SAVE_DIRECTORY="$(make_absolute_path "$SAVE_DIRECTORY")"
if [[ -n "$CONFIG" ]]; then
    CONFIG="$(make_absolute_path "$CONFIG")"
fi
if [[ -n "$SOURCE" ]]; then
    SOURCE="$(make_absolute_path "$SOURCE")"
fi
if [[ -n "$MESH" ]]; then
    MESH="$(make_absolute_path "$MESH")"
fi

[[ -d "$SPECFEM_DIRECTORY" ]] || die "SPECFEM directory not found: $SPECFEM_DIRECTORY"
[[ -x "$SPECFEM_DIRECTORY/configure" ]] || die "SPECFEM configure script not found or not executable: $SPECFEM_DIRECTORY/configure"

if [[ -n "$ENV_NAME" ]]; then
    need_command mamba
    eval "$(mamba shell hook --shell bash)"
    set +u
    mamba activate "$ENV_NAME"
    set -u
    echo "Activated mamba environment: $ENV_NAME"
fi

need_command "$CC_BIN"
need_command "$FC_BIN"
need_command "$MPIFC_BIN"
need_command make
if (( NB_CPU > 1 )); then
    need_command mpirun
fi

cd "$SPECFEM_DIRECTORY"
mkdir -p DATA OUTPUT_FILES

rm -f OUTPUT_FILES/*
rm -f DATA/proc*_rho_vp_vs.dat

if [[ -n "$CONFIG" ]]; then
    copy_file "$CONFIG" "DATA/Par_file" "config"
fi
if [[ -n "$SOURCE" ]]; then
    copy_file "$SOURCE" "DATA/SOURCE" "source"
fi
if [[ -n "$MESH" ]]; then
    stage_mesh "$MESH"
fi

configure_env=("CC=$CC_BIN" "FC=$FC_BIN" "MPIFC=$MPIFC_BIN")
if [[ -n "$MPI_INC" ]]; then
    configure_env+=("MPI_INC=$MPI_INC")
fi

if (( NB_CPU > 1 )); then
    env "${configure_env[@]}" ./configure --with-mpi
else
    env "${configure_env[@]}" ./configure
fi

make clean
make -j2 all

if (( NB_CPU == 1 )); then
    echo "Starting meshing in serial..."
    ./bin/xmeshfem2D
    echo "Running simulation in serial..."
    ./bin/xspecfem2D
else
    echo "Starting meshing with $NB_CPU CPUs..."
    mpirun -np "$NB_CPU" ./bin/xmeshfem2D > OUTPUT_FILES/xmeshfem2D.log
    echo "Running simulation with $NB_CPU CPUs..."
    mpirun -np "$NB_CPU" ./bin/xspecfem2D > OUTPUT_FILES/xspecfem2D.log
fi

run_save_directory="$SAVE_DIRECTORY/$RUN_NAME"
mkdir -p "$run_save_directory/OUTPUT_FILES" "$run_save_directory/DATA"
cp -R OUTPUT_FILES/. "$run_save_directory/OUTPUT_FILES/"
cp -R DATA/. "$run_save_directory/DATA/"

echo "Saved SPECFEM2D output to: $run_save_directory"
