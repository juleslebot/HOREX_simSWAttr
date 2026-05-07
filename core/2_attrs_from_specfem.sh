#!/usr/bin/env bash
set -euo pipefail

# Input:
#   Run name, reference station index, optional AFTAN window, optional plot station index.
# Output:
#   Figures and netCDF with observed and predicted attribute values.

ENV="${ATTRS_ENV:-ftan}"
PYTHON="${PYTHON:-python}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_SCRIPT="$SCRIPT_DIR/2_attrs_from_specfem.py"

RUN_NAME=""
REFX=""
REFY=""
NBGAUSS=""
TSTART=""
TEND=""
CHANNEL=""
INDPLOT=""
SOURCE_ROOT=""
OUTPUT_ROOT=""
CHECK_INPUT=true

usage() {
    cat <<EOF
Usage:
  $(basename "$0") RUN_NAME REFX [options]
  $(basename "$0") -n RUN_NAME -x REFX [options]

Options:
  -n, --name RUN_NAME          SPECFEM run name.
  -x, --refx REFX              X index for reference site.
  -y, --refy REFY              Y index for reference site. Python default: 0.
      --nbgauss NBGAUSS        Number of Gaussian filters. Python default: 50.
      --tstart TSTART          Start time for ellipticity window.
      --tend TEND              End time for ellipticity window.
      --channel CHANNEL        SPECFEM channel selector. Python default: '*'.
      --indplot INDPLOT        Station index for diagnostic plots.
      --source_root PATH       SPECFEM save directory. Python default: /Users/mantle8/run_specfem2d.
      --output_root PATH       Directory for figures and netCDF. Python default: /Users/mantle8/run_specfem2d.
      --no-input-check         Skip preflight check for prediction netCDF.
  -e, --env ENV                Mamba environment. Default: $ENV.
  -h, --help                   Show this help.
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
        --nbgauss)
            need_value "$1" "${2:-}"
            NBGAUSS="$2"
            shift 2
            ;;
        --tstart)
            need_value "$1" "${2:-}"
            TSTART="$2"
            shift 2
            ;;
        --tend)
            need_value "$1" "${2:-}"
            TEND="$2"
            shift 2
            ;;
        --channel)
            need_value "$1" "${2:-}"
            CHANNEL="$2"
            shift 2
            ;;
        --indplot)
            need_value "$1" "${2:-}"
            INDPLOT="$2"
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
        --no-input-check)
            CHECK_INPUT=false
            shift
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
if [[ -n "$NBGAUSS" ]]; then
    [[ "$NBGAUSS" =~ ^[1-9][0-9]*$ ]] || die "number of Gaussian filters must be a positive integer: $NBGAUSS"
fi
if [[ -n "$INDPLOT" ]]; then
    [[ "$INDPLOT" =~ ^-?[0-9]+$ ]] || die "plot index must be an integer: $INDPLOT"
fi
[[ -f "$PYTHON_SCRIPT" ]] || die "Python script not found: $PYTHON_SCRIPT"

effective_source_root="${SOURCE_ROOT:-/Users/mantle8/run_specfem2d}"
effective_output_root="${OUTPUT_ROOT:-/Users/mantle8/run_specfem2d}"
source_run_dir="$effective_source_root/$RUN_NAME"
prediction_nc="$effective_output_root/$RUN_NAME/dispertion_pred_refx$REFX.netcdf"
legacy_prediction_nc="$effective_output_root/$RUN_NAME/dispertion_refx$REFX.netcdf"

if [[ "$CHECK_INPUT" == true ]]; then
    [[ -d "$source_run_dir" ]] || die "SPECFEM run directory not found: $source_run_dir"
    if [[ ! -f "$prediction_nc" ]]; then
        if [[ -f "$legacy_prediction_nc" ]]; then
            die "prediction netCDF expected by Python is missing: $prediction_nc. Found $legacy_prediction_nc instead."
        fi
        die "prediction netCDF missing: $prediction_nc. Run the 1D prediction step first."
    fi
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

python_args=("$RUN_NAME" "$REFX")
if [[ -n "$REFY" ]]; then
    python_args+=(--refy "$REFY")
fi
if [[ -n "$NBGAUSS" ]]; then
    python_args+=(--nbgauss "$NBGAUSS")
fi
if [[ -n "$TSTART" ]]; then
    python_args+=(--tstart "$TSTART")
fi
if [[ -n "$TEND" ]]; then
    python_args+=(--tend "$TEND")
fi
if [[ -n "$CHANNEL" ]]; then
    python_args+=(--channel "$CHANNEL")
fi
if [[ -n "$INDPLOT" ]]; then
    python_args+=(--indplot "$INDPLOT")
fi
if [[ -n "$SOURCE_ROOT" ]]; then
    python_args+=(--source_root "$SOURCE_ROOT")
fi
if [[ -n "$OUTPUT_ROOT" ]]; then
    python_args+=(--output_root "$OUTPUT_ROOT")
fi

# Call the main python script.
"$PYTHON_CMD" "$PYTHON_SCRIPT" "${python_args[@]}"
