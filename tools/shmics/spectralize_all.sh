#!/bin/bash
# Convert every downloaded scene: spectralize_all.sh <mitsuba_scenes dir> [names...]
# Light levels come from <mitsuba_scenes dir>/levels.csv (light_levels.py), or
# are the original ones if a scene is not listed there or RAW_LEVELS=1 is set.
export RAW_LEVELS
export SHMICS_SCENES=${SHMICS_SCENES:-$(readlink -f "$1/../dataset/scenes")}
here=$(dirname "$(readlink -f "$0")"); root=$1; shift
[ $# -gt 0 ] || set -- $(cd "$root/original" && ls -d */ | tr -d /)
printf '%s\n' "$@" | xargs -P 6 -I{} sh -c '
  [ -f "$2/original/{}/{}/LICENSE.txt" ] || { echo "{}: not downloaded yet"; exit; }
  scale=; [ -n "$RAW_LEVELS" ] || scale=$(awk -F, -v s={} "\$1 == s { print \$5 }" "$2/levels.csv" 2>/dev/null)
  "$1/../../build-venv/bin/python" "$1/spectralize.py" "$2/original/{}/{}" "$2/spectral/{}" --scale "${scale:-1}" 2>&1 | tail -1' _ "$here" "$root"
