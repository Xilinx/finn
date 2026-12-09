# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
#
# AMD's environment for one release, sourced (POSIX sh) by the container's profile
# (docker/profile.sh) and by a native shell, such as CI's local setup stage:
#
#   FINN_XILINX_PATH=/tools/Xilinx FINN_XILINX_VERSION=2025.2 . scripts/xilinx-release.sh
#
# With XILINX_VIVADO, XILINX_VITIS or XILINX_HLS set (a sourced settings64.sh, a site
# module, a launcher), the settings64.sh of each. Without XILINX_VIVADO, a job written
# for run-docker.sh names the release with FINN_XILINX_PATH and FINN_XILINX_VERSION, in
# either of AMD's layouts: <path>/<version>/Vivado (from 2025.1) or
# <path>/Vivado/<version> (separate trees per tool); with neither, a return status of
# 1 and a message. This sources that release's settings64.sh, and its Vitis and
# (before 2024.2) Vitis HLS beside it, as run-docker.sh's entrypoint did. It sets
# run-docker.sh's names for the release (VIVADO_PATH, VITIS_PATH, HLS_PATH), which a
# site's LSF wrapper forwards. With none of these set, it does nothing.
finn_vitis=
finn_hls=
if [ -z "${XILINX_VIVADO:-}" ] && [ -n "${FINN_XILINX_PATH:-}" ] \
    && [ -n "${FINN_XILINX_VERSION:-}" ]; then
    for finn_vivado in "$FINN_XILINX_PATH/$FINN_XILINX_VERSION/Vivado" \
        "$FINN_XILINX_PATH/Vivado/$FINN_XILINX_VERSION"; do
        if [ -f "$finn_vivado/settings64.sh" ]; then
            export XILINX_VIVADO="$finn_vivado"
            # Vitis and Vitis HLS are its siblings, in either layout.
            finn_vitis=$(dirname "$finn_vivado")/Vitis
            finn_hls=$(dirname "$finn_vivado")/Vitis_HLS
            case $finn_vivado in
                */Vivado/"$FINN_XILINX_VERSION")
                    finn_vitis=$FINN_XILINX_PATH/Vitis/$FINN_XILINX_VERSION
                    finn_hls=$FINN_XILINX_PATH/Vitis_HLS/$FINN_XILINX_VERSION
                    ;;
            esac
            break
        fi
    done
    unset finn_vivado
    if [ -z "${XILINX_VIVADO:-}" ]; then
        echo "finn: no settings64.sh for FINN_XILINX_VERSION=$FINN_XILINX_VERSION under" \
            "FINN_XILINX_PATH=$FINN_XILINX_PATH (in <path>/<version>/Vivado or" \
            "<path>/Vivado/<version>)" >&2
        unset finn_vitis finn_hls
        return 1
    fi
fi
finn_vitis=${XILINX_VITIS:-$finn_vitis}
finn_hls=${XILINX_HLS:-$finn_hls}
finn_given_vitis=${XILINX_VITIS:-}
finn_given_hls=${XILINX_HLS:-}
# One settings64.sh may set up several tools (from 2025.1 Vivado's sets up Vitis and
# HLS too): a tree is sourced only when none sourced before it set its variable to that
# tree. A given tree other than that one is sourced after, and the names given are kept,
# whatever a later settings64.sh set (Vitis's sets XILINX_HLS too, and the reverse).
unset XILINX_VITIS XILINX_HLS
# AMD's scripts may return non-zero; that does not fail the caller.
if [ -n "${XILINX_VIVADO:-}" ] && [ -f "$XILINX_VIVADO/settings64.sh" ]; then
    . "$XILINX_VIVADO/settings64.sh" >/dev/null 2>&1 || true
fi
if [ -n "$finn_vitis" ] && [ "${XILINX_VITIS:-}" != "$finn_vitis" ] \
    && [ -f "$finn_vitis/settings64.sh" ]; then
    export XILINX_VITIS="$finn_vitis"
    . "$finn_vitis/settings64.sh" >/dev/null 2>&1 || true
fi
if [ -n "$finn_hls" ] && [ "${XILINX_HLS:-}" != "$finn_hls" ] \
    && [ -f "$finn_hls/settings64.sh" ]; then
    export XILINX_HLS="$finn_hls"
    . "$finn_hls/settings64.sh" >/dev/null 2>&1 || true
fi
if [ -n "$finn_given_vitis" ]; then
    export XILINX_VITIS="$finn_given_vitis"
fi
if [ -n "$finn_given_hls" ]; then
    export XILINX_HLS="$finn_given_hls"
fi
unset finn_vitis finn_hls finn_given_vitis finn_given_hls
if [ -n "${XILINX_VIVADO:-}" ]; then
    export VIVADO_PATH="${VIVADO_PATH:-$XILINX_VIVADO}"
fi
if [ -n "${XILINX_VITIS:-}" ]; then
    export VITIS_PATH="${VITIS_PATH:-$XILINX_VITIS}"
fi
if [ -n "${XILINX_HLS:-${XILINX_VITIS:-}}" ]; then
    export HLS_PATH="${HLS_PATH:-${XILINX_HLS:-$XILINX_VITIS}}"
fi
true
