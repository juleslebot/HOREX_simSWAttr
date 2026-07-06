#!/usr/bin/env bash
set -euo pipefail

# Input:
#   Run name, reference station index, optional AFTAN window, optional plot station index.
# Output:
#   Figures and netCDF with observed and predicted attribute values.

PYTHON="${PYTHON:-python}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON_SCRIPT="$SCRIPT_DIR/2_attrs_from_specfem.py"
export PYTHONPATH="$PROJECT_ROOT/src:${PYTHONPATH:-}"

CONFIG_PATH="${HOREX_CONFIG:-$PROJECT_ROOT/config/horex_config.toml}"

config_value() {
    "$PYTHON" -m SWanalyz.config value "$1" --config "$CONFIG_PATH"
}

config_path() {
    "$PYTHON" -m SWanalyz.config path "$1" --config "$CONFIG_PATH"
}

ENV="${ATTRS_ENV:-${HOREX_ENV:-}}"

RUN_NAME=""
REFX=""
REFY=""
NBGAUSS=""
VMIN=""
VMAX=""
TMIN=""
TMAX=""
LAMBDA_L=""
IGNORE_RECEIV=""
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
  -y, --refy REFY              Y index for reference site. Default: config prediction.refy.
      --nbgauss NBGAUSS        Number of Gaussian filters. Default: config aftan.nbgauss.
      --vmin VMIN              Minimum AFTAN velocity in km/s. Default: config aftan.vmin.
      --vmax VMAX              Maximum AFTAN velocity in km/s. Default: config aftan.vmax.
      --tmin TMIN              Minimum AFTAN period. Default: config aftan.tmin.
      --tmax TMAX              Maximum AFTAN period. Default: config aftan.tmax.
      --lambda_l VALUE         Local inversion damping or l_curve. Default: config inversion.lambda_l.
      --ignore_receiv N        Near-source receivers ignored. Default: config inversion.ignore_receiv.
      --tstart TSTART          Start time for ellipticity window.
      --tend TEND              End time for ellipticity window.
      --channel CHANNEL        SPECFEM channel selector. Default: config aftan.channel.
      --indplot INDPLOT        Station index for diagnostic plots.
      --source_root PATH       SPECFEM save directory. Default: config paths.run_root.
      --output_root PATH       Directory for figures and netCDF. Default: config paths.output_root.
      --config PATH            Workflow TOML config. Default: HOREX_CONFIG or config/horex_config.toml.
      --no-input-check         Skip preflight check for prediction netCDF.
  -e, --env ENV                Mamba environment. Default: config environment.mamba_env.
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
        --vmin)
            need_value "$1" "${2:-}"
            VMIN="$2"
            shift 2
            ;;
        --vmax)
            need_value "$1" "${2:-}"
            VMAX="$2"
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
        --lambda_l|--lambda-l)
            need_value "$1" "${2:-}"
            LAMBDA_L="$2"
            shift 2
            ;;
        --ignore_receiv|--ignore-receiv)
            need_value "$1" "${2:-}"
            IGNORE_RECEIV="$2"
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
        --config)
            need_value "$1" "${2:-}"
            CONFIG_PATH="$2"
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

if [[ -z "$ENV" ]]; then
    ENV="$(config_value environment.mamba_env)"
fi

effective_source_root="${SOURCE_ROOT:-$(config_path paths.run_root)}"
effective_output_root="${OUTPUT_ROOT:-$(config_path paths.output_root)}"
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

python_args=("$RUN_NAME" "$REFX" --config "$CONFIG_PATH")
if [[ -n "$REFY" ]]; then
    python_args+=(--refy "$REFY")
fi
if [[ -n "$NBGAUSS" ]]; then
    python_args+=(--nbgauss "$NBGAUSS")
fi
if [[ -n "$VMIN" ]]; then
    python_args+=(--vmin "$VMIN")
fi
if [[ -n "$VMAX" ]]; then
    python_args+=(--vmax "$VMAX")
fi
if [[ -n "$TMIN" ]]; then
    python_args+=(--tmin "$TMIN")
fi
if [[ -n "$TMAX" ]]; then
    python_args+=(--tmax "$TMAX")
fi
if [[ -n "$LAMBDA_L" ]]; then
    python_args+=(--lambda_l "$LAMBDA_L")
fi
if [[ -n "$IGNORE_RECEIV" ]]; then
    python_args+=(--ignore_receiv "$IGNORE_RECEIV")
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
