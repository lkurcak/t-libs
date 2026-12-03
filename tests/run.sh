#!/bin/sh
# Checks every package here, as CI does: each type-checks on its own with
# no warnings, it's formatted, and the tests in its tests/lib.t (a
# dependent, by path) pass. Run from anywhere; `t` must be on PATH.
set -eu
cd "$(dirname "$0")/.."

for lib in */lib.t; do
    pkg=$(dirname "$lib")
    echo "== $pkg"
    t check --deny-warnings "$lib"
    find "$pkg" -name '*.t' -exec t fmt --check {} +
    if [ -f "$pkg/tests/lib.t" ]; then
        # A package that links a C library, as `cuda` links NVIDIA's
        # driver, is tested only where it's installed: CI has no GPU.
        missing=""
        for name in $(sed -n 's/^links = \[\(.*\)\]/\1/p' "$pkg/t.toml" | tr -d '",'); do
            ldconfig -p 2>/dev/null | grep -q "lib$name\.so " || missing="$missing $name"
        done
        if [ -n "$missing" ]; then
            echo "(its tests need$missing, which isn't here)"
        else
            t test --deny-warnings "$pkg/tests/lib.t"
        fi
    fi
done
