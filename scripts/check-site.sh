#!/usr/bin/env bash
# Build the site and assert on the rendered output.
# Usage: bash scripts/check-site.sh   (exit 0 and "ALL CHECKS PASSED" when everything holds)
set -u

cd "$(dirname "$0")/.." || exit 1

REQUIRED_HUGO="v0.171.0"
PUBLIC="public"
failures=0

version="$(hugo version 2>/dev/null)"
# Hugo 0.170.0 folded the extended edition into the single standard binary, so
# "+extended" no longer appears in the version string; only the version is checked.
case "$version" in
  "hugo $REQUIRED_HUGO-"*) ;;
  *)
    echo "FAIL: hugo must be $REQUIRED_HUGO (found: ${version:-no hugo on PATH})"
    exit 1
    ;;
esac

if ! build_log="$(hugo --gc --minify --cleanDestinationDir --destination "$PUBLIC" 2>&1)"; then
  echo "$build_log"
  echo "FAIL: hugo build failed"
  exit 1
fi

# has <file-under-public> <fixed-string>: the file exists and contains the string
has() {
  local file="$PUBLIC/$1"
  if [ ! -f "$file" ]; then
    echo "FAIL: $1 does not exist"
    failures=$((failures + 1))
  elif ! grep -qF -- "$2" "$file"; then
    echo "FAIL: $1 lacks \"$2\""
    failures=$((failures + 1))
  fi
}

# lacks <file-under-public> <fixed-string>: the file exists and does not contain the string
lacks() {
  local file="$PUBLIC/$1"
  if [ ! -f "$file" ]; then
    echo "FAIL: $1 does not exist"
    failures=$((failures + 1))
  elif grep -qF -- "$2" "$file"; then
    echo "FAIL: $1 contains \"$2\""
    failures=$((failures + 1))
  fi
}

# --- checks ---

# Baseline: pages that existed before the theme upgrade still render.
has index.html "News & Updates"
has index.html "Passed my PhD Viva"
has zh-cn/index.html "新闻与动态"
has about/index.html "Professional Services"
has about/index.html "typeit"
has publications/index.html "CRCE"
has blogs/index.html "ViosClaw"
has gamedev/why-silkroad/index.html "Slipways"
has zh-cn/gamedev/why-silkroad/index.html "Slipways"

# Projects section: list pages, shortcode output, menus.
has projects/index.html "Research & Lab Tools"
has projects/research/index.html "kubmonitor_cli"
has projects/research/kubmonitor-cli/index.html "v0.4.0"
has projects/research/kubmonitor-cli/index.html "https://pypi.org/project/kubmonitor-cli/"
has projects/research/kubmonitor-cli/index.html "project-status"
has zh-cn/projects/research/kubmonitor-cli/index.html "v0.4.0"
has zh-cn/projects/index.html "研究与实验室工具"
has index.html "/projects/"
has zh-cn/index.html "/zh-cn/projects/"

# --- end checks ---

if [ "$failures" -gt 0 ]; then
  echo "$failures check(s) failed"
  exit 1
fi
echo "ALL CHECKS PASSED"
