#!/usr/bin/env bash
set -euo pipefail

# Initialize useful variables.
PYTHON="${PYTHON:-python}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON_SCRIPT="$SCRIPT_DIR/1_build_1d_simulation.py"
export PYTHONPATH="$PROJECT_ROOT/src:${PYTHONPATH:-}"

CONFIG_PATH="${HOREX_CONFIG:-$PROJECT_ROOT/config/horex_config.toml}"

config_value() {
    "$PYTHON" -m SWanalyz.config value "$1" --config "$CONFIG_PATH"
}

ENV="${BUILD_1D_ENV:-${HOREX_ENV:-}}"

RUN_NAME=""
REFX=""
REFY=""
TLOG=false
NBT=""
TMIN=""
TMAX=""
PER_SK=""
RESAMPLE_DZ_KM=""
SOURCE_ROOT=""
OUTPUT_ROOT=""

usage() {
    cat <<EOF
Usage:
  $(basename "$0") RUN_NAME REFX [options]
  $(basename "$0") -n RUN_NAME -x REFX [options]

Options:
  -n, --name RUN_NAME          SPECFEM run name.
  -x, --refx REFX              X index for reference site.
  -y, --refy REFY              Y index for reference site. Default: config prediction.refy.
      --tlog                  Pass --tlog to the Python script.
      --nbt NBT               Length of period vector. Default: config prediction.nbt.
      --tmin TMIN             Minimum period. Default: config prediction.tmin.
      --tmax TMAX             Maximum period. Default: config prediction.tmax.
      --resample_dz_km DZ     Vertical resampling step in km. Default: config prediction.resample_dz_km.
      --per_sk PERIOD         Period for sensitivity-kernel figure.
      --source_root PATH      SPECFEM save directory. Default: config paths.run_root.
      --output_root PATH      Directory for figures and netCDF. Default: config paths.output_root.
      --config PATH           Workflow TOML config. Default: HOREX_CONFIG or config/horex_config.toml.
  -e, --env ENV               Mamba environment. Default: config environment.mamba_env.
  -h, --help                  Show this help.
EOF
}

die() {
    echo "Error: $*" >&2
    exit 1
}

need_value() {
    local option="$1"
    local value="${2:-}"

    [[ -n "$value" && "$value" != -* ]] || die "$option requires a value"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -n|--name)
            need_value "$1" "${2:-}"
            RUN_NAME="$2"
            shift 2
            ;;
        -x|--refx)
            need_value "$1" "${2:-}"
            REFX="$2"
            shift 2
            ;;
        -y|--refy)
            need_value "$1" "${2:-}"
            REFY="$2"
            shift 2
            ;;
        --tlog)
            TLOG=true
            shift
            ;;
        --nbt)
            need_value "$1" "${2:-}"
            NBT="$2"
            shift 2
            ;;
        --tmin)
            need_value "$1" "${2:-}"
            TMIN="$2"
            shift 2
            ;;
        --tmax)
            need_value "$1" "${2:-}"
            TMAX="$2"
            shift 2
            ;;
        --per_sk|--per-sk)
            need_value "$1" "${2:-}"
            PER_SK="$2"
            shift 2
            ;;
        --resample_dz_km|--resample-dz-km)
            need_value "$1" "${2:-}"
            RESAMPLE_DZ_KM="$2"
            shift 2
            ;;
        --source_root|--source-root)
            need_value "$1" "${2:-}"
            SOURCE_ROOT="$2"
            shift 2
            ;;
        --output_root|--output-root)
            need_value "$1" "${2:-}"
            OUTPUT_ROOT="$2"
            shift 2
            ;;
        --config)
            need_value "$1" "${2:-}"
            CONFIG_PATH="$2"
            shift 2
            ;;
        -e|--env)
            need_value "$1" "${2:-}"
            ENV="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            break
            ;;
        -*)
            die "unknown option: $1"
            ;;
        *)
            if [[ -z "$RUN_NAME" ]]; then
                RUN_NAME="$1"
            elif [[ -z "$REFX" ]]; then
                REFX="$1"
            else
                die "unexpected positional argument: $1"
            fi
            shift
            ;;
    esac
done

[[ $# -eq 0 ]] || die "unexpected argument(s): $*"
[[ -n "$RUN_NAME" ]] || die "missing SPECFEM run name"
[[ -n "$REFX" ]] || die "missing reference x-index"
[[ "$REFX" =~ ^-?[0-9]+$ ]] || die "reference x-index must be an integer: $REFX"
if [[ -n "$REFY" ]]; then
    [[ "$REFY" =~ ^-?[0-9]+$ ]] || die "reference y-index must be an integer: $REFY"
fi
if [[ -n "$NBT" ]]; then
    [[ "$NBT" =~ ^[1-9][0-9]*$ ]] || die "period-vector length must be a positive integer: $NBT"
fi
[[ -f "$PYTHON_SCRIPT" ]] || die "Python script not found: $PYTHON_SCRIPT"

if [[ -z "$ENV" ]]; then
    ENV="$(config_value environment.mamba_env)"
fi

# Activate mamba environment.
command -v mamba >/dev/null 2>&1 || die "mamba command not found"
eval "$(mamba shell hook --shell bash)"
set +u
mamba activate "$ENV"
set -u
echo "Successfully activated $ENV"

command -v "$PYTHON" >/dev/null 2>&1 || die "Python command not found: $PYTHON"
PYTHON_CMD="$(command -v "$PYTHON")"

python_args=("$RUN_NAME" "$REFX" --config "$CONFIG_PATH")
if [[ -n "$REFY" ]]; then
    python_args+=(--refy "$REFY")
fi
if [[ "$TLOG" == true ]]; then
    python_args+=(--tlog)
fi
if [[ -n "$NBT" ]]; then
    python_args+=(--nbt "$NBT")
fi
if [[ -n "$TMIN" ]]; then
    python_args+=(--tmin "$TMIN")
fi
if [[ -n "$TMAX" ]]; then
    python_args+=(--tmax "$TMAX")
fi
if [[ -n "$PER_SK" ]]; then
    python_args+=(--per_sk "$PER_SK")
fi
if [[ -n "$RESAMPLE_DZ_KM" ]]; then
    python_args+=(--resample_dz_km "$RESAMPLE_DZ_KM")
fi
if [[ -n "$SOURCE_ROOT" ]]; then
    python_args+=(--source_root "$SOURCE_ROOT")
fi
if [[ -n "$OUTPUT_ROOT" ]]; then
    python_args+=(--output_root "$OUTPUT_ROOT")
fi

# Call the main python script.
"$PYTHON_CMD" "$PYTHON_SCRIPT" "${python_args[@]}"
