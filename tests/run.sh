#!/bin/sh
# Checks every package here, as CI does: each type-checks on its own with
# no warnings, the examples in its doc comments work, it's formatted, and
# the tests in its tests/lib.t (a dependent, by path) pass. Run from
# anywhere; `t` must be on PATH.
set -eu
cd "$(dirname "$0")/.."

for lib in */lib.t; do
    pkg=$(dirname "$lib")
    echo "== $pkg"
    t test --deny-warnings "$lib"
    find "$pkg" -name '*.t' -exec t fmt --check {} +
    # A program of a package's tests, as `regex`'s differential driver,
    # checks too, so it's still there to run.
    for prog in "$pkg"/tests/*/main.t; do
        if [ -f "$prog" ]; then
            t check --deny-warnings "$prog"
        fi
    done
    if [ -f "$pkg/tests/lib.t" ]; then
        # A package that links a C library, as `cuda` links NVIDIA's
        # driver, or depends on one here that does, as `nn_gpu` does, is
        # tested only where it's installed: CI has no GPU.
        tomls="$pkg/t.toml"
        for dep in $(sed -n 's/.*path = "\.\.\/\([^"]*\)".*/\1/p' "$pkg/t.toml"); do
            tomls="$tomls $dep/t.toml"
        done
        missing=""
        for name in $(sed -n 's/^links = \[\(.*\)\]/\1/p' $tomls | tr -d '",'); do
            ldconfig -p 2>/dev/null | grep -q "lib$name\.so " || missing="$missing $name"
        done
        if [ -n "$missing" ]; then
            echo "(its tests need$missing, which isn't here)"
        else
            t test --deny-warnings "$pkg/tests/lib.t"
        fi
    fi
done
