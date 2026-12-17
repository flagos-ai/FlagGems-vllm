#!/usr/bin/env bash
set -euo pipefail

mode="${1:?expected pip or uv}"
python_bin="${2:?expected a Python interpreter}"
shift 2

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
registry="${script_dir}/../src/flaggems_vllm/backends.yaml"
registry_value() {
  awk -v key="$1" '$1 == key ":" {gsub(/"/, "", $2); print $2; exit}' "${registry}"
}
version="${FLAG_GEMS_VERSION:-$(registry_value flag_gems_version)}"
index="$(registry_value flag_gems_index)"
: "${version:?missing flag_gems_version in backend registry}"
: "${index:?missing flag_gems_index in backend registry}"

case "${mode}" in
  pip)
    command=(env -u PIP_EXTRA_INDEX_URL -u PIP_FIND_LINKS -u PIP_NO_INDEX
      -u PIP_CONSTRAINT -u PIP_REQUIREMENT -u PIP_EDITABLE PIP_CONFIG_FILE=/dev/null
      "${python_bin}" -m pip install --disable-pip-version-check --force-reinstall
      --timeout "${PIP_HTTP_TIMEOUT:-120}" --retries "${PIP_RETRIES:-5}"
      --index-url "${index}")
    ;;
  uv)
    command=(env -u UV_INDEX -u UV_INDEX_URL -u UV_DEFAULT_INDEX -u UV_EXTRA_INDEX_URL
      -u UV_FIND_LINKS -u UV_NO_INDEX -u UV_CONSTRAINT -u UV_OVERRIDE
      uv pip install --python "${python_bin}" --no-config --reinstall
      --default-index "${index}")
    ;;
  *) printf 'Unknown FlagGems installer: %s\n' "${mode}" >&2; exit 2 ;;
esac
command+=(--no-deps --only-binary=:all: "$@" "flag-gems==${version}")

if [ "${DRY_RUN:-0}" = "1" ]; then
  printf '[dry-run]'
  printf ' %q' "${command[@]}"
  printf '\n'
else
  exec "${command[@]}"
fi
