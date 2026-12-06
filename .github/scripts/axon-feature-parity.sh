#!/usr/bin/env bash
# Fork-only (daxis-io): checks that the feature sets upstream CI builds resolve to exactly the
# package features they resolve to at upstream v0.31.0. The fork's new kernel features
# (`arrow-only`, `parquet-read-plan`) may appear only where every feature is requested. See
# AXON.md.
#
# Usage: .github/scripts/axon-feature-parity.sh [upstream-ref]
# The ref defaults to the v0.31.0 tag commit and must be present in the local repository.
set -euo pipefail

upstream_ref="${1:-33ffcb922ceee20428116c40514c760024cf3dc7}"
new_kernel_features=(arrow-only parquet-read-plan)

repo_root="$(git rev-parse --show-toplevel)"
work_dir="$(mktemp -d)"
cleanup() {
  git -C "$repo_root" worktree remove --force "$work_dir/upstream" >/dev/null 2>&1 || true
  rm -rf "$work_dir"
}
trap cleanup EXIT
git -C "$repo_root" worktree add --quiet --detach "$work_dir/upstream" "$upstream_ref"

# Each entry is `name|cargo tree arguments`. Names ending in `all-features` may additionally carry
# the fork's new kernel features.
feature_sets=(
  # build.yml: clippy, tests, docs and coverage with every feature
  "workspace all-features|--workspace --all-features"
  # build.yml: msrv-run-tests and the ffi/miri jobs' default builds
  "workspace default|--workspace"
  "kernel all-features|-p delta_kernel --all-features"
  "ffi all-features|-p delta_kernel_ffi --all-features"
  # build.yml: no-default-features split (cargo aliases in .cargo/config.toml)
  "no-default kernel dependents|--workspace --no-default-features --exclude delta_kernel --exclude delta_kernel_ffi --exclude delta_kernel_derive --exclude delta_kernel_ffi_macros"
  "no-default kernel|-p delta_kernel --no-default-features"
  "no-default kernel leaves|-p delta_kernel_ffi -p delta_kernel_derive -p delta_kernel_ffi_macros --no-default-features"
  "no-default engine + arrow|-p delta_kernel_default_engine --no-default-features --features arrow"
  "kernel test-utils|-p delta_kernel --no-default-features --features test-utils"
  "kernel test-utils + declarative-plans|-p delta_kernel --no-default-features --features test-utils,declarative-plans,vendored-protoc"
  "kernel declarative-plans|-p delta_kernel --no-default-features --features declarative-plans,vendored-protoc"
  "feature_tests native-tls|-p feature_tests --features default-engine-native-tls"
  "feature_tests rustls|-p feature_tests --features default-engine-rustls"
  "no-declarative-plans tests|-p delta_kernel -p acceptance --no-default-features --features internal-api,prettyprint,test-utils,integration-test,arrow,arrow-conversion,arrow-expression,schema-diff,check-constraints-in-dev,adaptive-metadata-in-dev,default-engine-base"
  "ffi internal-api|-p delta_kernel_ffi --features internal-api"
  "ffi c tests|-p delta_kernel_ffi --features default-engine-rustls,test-ffi,tracing,delta-kernel-unity-catalog,geo-type-in-dev,udt-in-dev"
  "ffi miri|-p delta_kernel_ffi --features default-engine-rustls,delta-kernel-unity-catalog,declarative-plans,vendored-protoc,geo-type-in-dev"
  # Arrow version and Arrow interop combinations a downstream crate can select
  "kernel arrow-60|-p delta_kernel --no-default-features --features arrow-60"
  "kernel arrow-59|-p delta_kernel --no-default-features --features arrow-59"
  "kernel arrow-60 + conversion|-p delta_kernel --no-default-features --features arrow-60,arrow-conversion"
  "kernel arrow-59 + expression|-p delta_kernel --no-default-features --features arrow-59,arrow-expression"
  "kernel arrow-60 + expression|-p delta_kernel --no-default-features --features arrow-60,arrow-expression"
  "kernel arrow-59 + default-engine-base|-p delta_kernel --no-default-features --features arrow-59,default-engine-base"
  "default engine arrow-59 + rustls|-p delta_kernel_default_engine --no-default-features --features arrow-59,rustls"
)

# Prints `<package> <version> <features>` for every package in the resolved graph, without local
# paths, in a stable order.
resolve() {
  local dir="$1"
  shift
  # shellcheck disable=SC2086 # the arguments are intentionally word-split
  (cd "$dir" && cargo tree --locked --prefix none --format '{p} [{f}]' $*) |
    sed -E -e 's/ \((\/|[A-Za-z]:)[^)]*\)//' -e 's/ \(\*\)$//' |
    sort -u
}

strip_new_kernel_features() {
  local pattern
  pattern="$(IFS='|'; echo "${new_kernel_features[*]}")"
  sed -E "/^delta_kernel v/ { s/(\[|,)($pattern)(,|\])/\1\3/g; s/,,/,/g; s/\[,/[/; s/,\]/]/; }"
}

failed=0
for entry in "${feature_sets[@]}"; do
  name="${entry%%|*}"
  # Library builds resolve features without dev-dependencies; test builds unify them in (kernel's
  # dev-dependency on itself and on test_utils adds features). Compare both.
  for edges in "-e no-dev" ""; do
    args="${entry#*|} $edges"
    if [[ -n "$edges" ]]; then label="$name (lib)"; else label="$name (tests)"; fi
    upstream="$(resolve "$work_dir/upstream" "$args")"
    fork="$(resolve "$repo_root" "$args")"
    if [[ "$name" == *all-features ]]; then
      fork="$(printf '%s\n' "$fork" | strip_new_kernel_features)"
    fi
    if diff_output="$(diff -u <(printf '%s\n' "$upstream") <(printf '%s\n' "$fork"))"; then
      echo "ok       $label"
    else
      echo "MISMATCH $label: cargo tree $args"
      printf '%s\n' "$diff_output" | sed -n '3,$p' | grep -E '^[-+]'
      failed=1
    fi
  done
done
exit "$failed"
