#!/usr/bin/env bash
# Fork-only (daxis-io): checks that the feature sets upstream CI builds resolve to exactly the
# package features they resolve to at the upstream commit this branch line is based on. The fork's
# new kernel features (`arrow-only`, `parquet-read-plan`) may appear only where kernel itself is
# built with every feature. See AXON.md.
#
# Usage: .github/scripts/axon-feature-parity.sh [--self-test] [upstream-ref]
# The ref defaults to the `AXON_UPSTREAM_BASE=<commit>` line in AXON.md, the single record of the
# upstream base, and must be present in the local repository.
#
# --self-test is a negative control: it runs only the production "ffi all-features" row below,
# after injecting `arrow-only` into the fork's resolved kernel features. It must report the
# mismatch and exit 1. Exit 0 means the check cannot see a leaked kernel feature, for example
# because that row is marked as building kernel with every feature; exit 3 means the row is
# missing.
#
# Exit status: 0 parity holds, 1 a mismatch was found, 3 the self-test row is missing; any other
# status is a setup failure.
set -euo pipefail

self_test=false
if [[ "${1:-}" == "--self-test" ]]; then
  self_test=true
  shift
fi
repo_root="$(git rev-parse --show-toplevel)"
upstream_base="$(sed -n -E 's/^AXON_UPSTREAM_BASE=([0-9a-f]{40})$/\1/p' "$repo_root/AXON.md")"
if [[ ! "$upstream_base" =~ ^[0-9a-f]{40}$ ]]; then
  echo "AXON.md must contain exactly one line AXON_UPSTREAM_BASE=<40-hex commit>" >&2
  exit 2
fi
upstream_ref="${1:-$upstream_base}"
new_kernel_features=(arrow-only parquet-read-plan)

work_dir="$(mktemp -d)"
cleanup() {
  git -C "$repo_root" worktree remove --force "$work_dir/upstream" >/dev/null 2>&1 || true
  rm -rf "$work_dir"
}
trap cleanup EXIT
git -C "$repo_root" worktree add --quiet --detach "$work_dir/upstream" "$upstream_ref"

# Each entry is `name|kernel-all-features|cargo tree arguments`. Only entries whose middle field is
# `yes` select kernel itself with `--all-features`, so only they may carry the fork's new kernel
# features. A dependent crate's `--all-features` (such as the FFI's) must not enable them.
feature_sets=(
  # build.yml: clippy, tests, docs and coverage with every feature
  "workspace all-features|yes|--workspace --all-features"
  # build.yml: msrv-run-tests and the ffi/miri jobs' default builds
  "workspace default|no|--workspace"
  "kernel all-features|yes|-p delta_kernel --all-features"
  "ffi all-features|no|-p delta_kernel_ffi --all-features"
  # build.yml: no-default-features split (cargo aliases in .cargo/config.toml)
  "no-default kernel dependents|no|--workspace --no-default-features --exclude delta_kernel --exclude delta_kernel_ffi --exclude delta_kernel_derive --exclude delta_kernel_ffi_macros"
  "no-default kernel|no|-p delta_kernel --no-default-features"
  "no-default kernel leaves|no|-p delta_kernel_ffi -p delta_kernel_derive -p delta_kernel_ffi_macros --no-default-features"
  "no-default engine + arrow|no|-p delta_kernel_default_engine --no-default-features --features arrow"
  "kernel test-utils|no|-p delta_kernel --no-default-features --features test-utils"
  "kernel test-utils + declarative-plans|no|-p delta_kernel --no-default-features --features test-utils,declarative-plans,vendored-protoc"
  "kernel declarative-plans|no|-p delta_kernel --no-default-features --features declarative-plans,vendored-protoc"
  "feature_tests native-tls|no|-p feature_tests --features default-engine-native-tls"
  "feature_tests rustls|no|-p feature_tests --features default-engine-rustls"
  "no-declarative-plans tests|no|-p delta_kernel -p acceptance --no-default-features --features internal-api,prettyprint,test-utils,integration-test,arrow,arrow-conversion,arrow-expression,schema-diff,check-constraints-in-dev,adaptive-metadata-in-dev,default-engine-base"
  "ffi internal-api|no|-p delta_kernel_ffi --features internal-api"
  "ffi c tests|no|-p delta_kernel_ffi --features default-engine-rustls,test-ffi,tracing,delta-kernel-unity-catalog,geo-type-in-dev,udt-in-dev"
  "ffi miri|no|-p delta_kernel_ffi --features default-engine-rustls,delta-kernel-unity-catalog,declarative-plans,vendored-protoc,geo-type-in-dev"
  # build.yml unified-kernel job: unified-kernel/build-native.sh's FFI library
  "ffi unified-kernel native|no|-p delta_kernel_ffi --features default-engine-rustls,declarative-plans,delta-kernel-unity-catalog,alloc-tracking,geo-type-in-dev,tracing,vendored-protoc,adaptive-metadata-in-dev,internal-api"
  # Arrow version and Arrow interop combinations a downstream crate can select
  "kernel arrow-60|no|-p delta_kernel --no-default-features --features arrow-60"
  "kernel arrow-59|no|-p delta_kernel --no-default-features --features arrow-59"
  "kernel arrow-60 + conversion|no|-p delta_kernel --no-default-features --features arrow-60,arrow-conversion"
  "kernel arrow-59 + expression|no|-p delta_kernel --no-default-features --features arrow-59,arrow-expression"
  "kernel arrow-60 + expression|no|-p delta_kernel --no-default-features --features arrow-60,arrow-expression"
  "kernel arrow-59 + default-engine-base|no|-p delta_kernel --no-default-features --features arrow-59,default-engine-base"
  "default engine arrow-59 + rustls|no|-p delta_kernel_default_engine --no-default-features --features arrow-59,rustls"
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

# Simulates a leak for --self-test: adds `arrow-only` to the resolved kernel features.
inject_new_kernel_feature() {
  sed -E '/^delta_kernel v/ s/\[/[arrow-only,/; /^delta_kernel v/ s/,\]/]/'
}

if "$self_test"; then
  self_test_row="ffi all-features"
  selected=()
  for entry in "${feature_sets[@]}"; do
    if [[ "${entry%%|*}" == "$self_test_row" ]]; then
      selected+=("$entry")
    fi
  done
  if [[ "${#selected[@]}" -ne 1 ]]; then
    echo "self-test: expected one production row named '$self_test_row'" >&2
    exit 3
  fi
  feature_sets=("${selected[@]}")
fi

failed=0
for entry in "${feature_sets[@]}"; do
  name="${entry%%|*}"
  rest="${entry#*|}"
  kernel_all_features="${rest%%|*}"
  # Library builds resolve features without dev-dependencies; test builds unify them in (kernel's
  # dev-dependency on itself and on test_utils adds features). Compare both.
  for edges in "-e no-dev" ""; do
    args="${rest#*|} $edges"
    if [[ -n "$edges" ]]; then label="$name (lib)"; else label="$name (tests)"; fi
    upstream="$(resolve "$work_dir/upstream" "$args")"
    # Omit the fork-only example's own row. Its resolved dependencies still participate.
    fork="$(resolve "$repo_root" "$args" | sed -E '/^dv-decode v[^ ]+ \[\]$/d')"
    if "$self_test"; then
      fork="$(printf '%s\n' "$fork" | inject_new_kernel_feature)"
    fi
    if [[ "$kernel_all_features" == yes ]]; then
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
