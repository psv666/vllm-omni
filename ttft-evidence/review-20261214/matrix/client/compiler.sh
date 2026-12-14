#!/usr/bin/env bash
set -e
args=()
for arg in "$@"; do
    if [[ "$arg" == "-std=c++17" ]]; then arg=-std=c++20; fi
    args+=("$arg")
done
exec "$ASCEND_HOME_PATH/bin/bisheng" --driver-mode=g++ "${args[@]}"
