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

build_site() {
  local build_log
  if ! build_log="$(hugo --gc --minify --cleanDestinationDir --destination "$PUBLIC" 2>&1)"; then
    echo "$build_log"
    echo "FAIL: hugo build failed"
    exit 1
  fi
}

build_site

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
# (Blogs and GameDev are hidden for now; see the "Hidden sections" checks below.)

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

# About, author headline, 2026 news.
has about/index.html "Postdoctoral"
has about/index.html "VIOS"
has about/index.html "CHAI"
has about/index.html "/projects/research/"
has about/index.html "/projects/personal/"
has about/index.html "Professional Services"
has about/index.html "Yuyang_CV.pdf"
has zh-cn/about/index.html "博士后"
has zh-cn/about/index.html "机器遗忘"
has zh-cn/about/index.html "/zh-cn/projects/research/"
has zh-cn/about/index.html "/zh-cn/projects/personal/"
lacks about/index.html "Dr. Yuyang Xue"
lacks zh-cn/about/index.html "薛雨阳博士"
has index.html "Postdoctoral Researcher, VIOS, University of Edinburgh"
has zh-cn/index.html "爱丁堡大学 VIOS 组博士后"
lacks index.html "ko-fi.com/username"
lacks zh-cn/index.html "ko-fi.com/username"
has index.html "released on the App Store for Apple Watch"
has index.html "https://chromewebstore.google.com/detail/enhanced-elm/edofogjhmphlpkmldacibdbibfamnnbp"
has index.html "kubmonitor_cli v0.4.0"
has zh-cn/index.html "https://chromewebstore.google.com/detail/enhanced-elm/edofogjhmphlpkmldacibdbibfamnnbp"
has zh-cn/index.html "Purrfect Tap（完美喵击）</a> 上架"
has zh-cn/index.html "kubmonitor_cli v0.4.0"

# Homepage project rows and jump links (only non-empty rows render).
# Minified output drops attribute quotes, so the strings below match the unquoted form.
has index.html '<section id=research '
has index.html 'href=#research>'
has index.html "/projects/research/kubmonitor-cli/"
has zh-cn/index.html "/zh-cn/projects/research/kubmonitor-cli/"

# All seven projects: both languages, listed on the homepage.
for p in research/vioscope-agent research/educagent personal/purrfect-tap personal/calabash personal/linnet personal/skills-charter; do
  has "projects/$p/index.html" "project-status"
  has "zh-cn/projects/$p/index.html" "project-status"
  has index.html "/projects/$p/"
  has zh-cn/index.html "/zh-cn/projects/$p/"
done
has index.html 'id=builds'
has zh-cn/index.html "个人作品"
has projects/personal/purrfect-tap/index.html "https://apps.apple.com/app/id6801478096"
has projects/personal/purrfect-tap/index.html "https://guesswhat-studio.github.io/purrfect-tap-site/"
has projects/personal/purrfect-tap/index.html "Guesswhat Studio"
lacks projects/personal/purrfect-tap/index.html "github.com/Guesswhat-Studio/purrfect-tap/"
has projects/personal/skills-charter/index.html "0.1.0"
has projects/personal/calabash/index.html "v0.5.7"
for p in calabash linnet skills-charter; do lacks "projects/personal/$p/index.html" "Guesswhat Studio"; done
for p in calabash linnet skills-charter; do lacks "zh-cn/projects/personal/$p/index.html" "Guesswhat Studio"; done
has projects/research/educagent/index.html "postdoc"

# lacks_anywhere <fixed-string>: no HTML file under public/ contains the string
lacks_anywhere() {
  local hits
  hits="$(grep -rlF --include='*.html' -- "$1" "$PUBLIC" | head -3)"
  if [ -n "$hits" ]; then
    echo "FAIL: \"$1\" found in: $hits"
    failures=$((failures + 1))
  fi
}
has zh-cn/projects/personal/purrfect-tap/index.html "完美喵击"
# The Chinese store name is 完美喵击; 撸猫高手 was a wrong name and must not return.
lacks_anywhere "撸猫高手"
# Unpublished games and teaching material must never appear on the site.
for banned in "中医模拟器" "CMSimulator" "荆棘兽盟" "Thorn Pact" "BlackSector" "黑域航线" "OpenKitchen" "百川埠" "SilkRoad-Astra" "BARTender"; do
  lacks_anywhere "$banned"
done

# Hidden sections: Blogs and GameDev have no section pages and no menu links.
# Old blog posts still resolve so existing inbound links keep working;
# GameDev (about an unreleased game) is not published at all.
absent() {
  if [ -e "$PUBLIC/$1" ]; then
    echo "FAIL: $1 should not be published"
    failures=$((failures + 1))
  fi
}
absent blogs/index.html
absent gamedev
absent zh-cn/gamedev
for page in index.html zh-cn/index.html about/index.html projects/index.html; do
  lacks "$page" "/blogs/"
  lacks "$page" "/gamedev/"
done
lacks_anywhere "why-silkroad"
lacks sitemap.xml "/blogs/"
has blogs/20260319-building-viosclaw-writing-my-own-claw/index.html "ViosClaw"

# Fixture: a featured personal project with no cover image and no Chinese translation.
# It must show on the English homepage without a broken <img>, and be skipped on /zh-cn/.
FIXTURE="content/projects/personal/zz-fixture"
remove_fixture() { rm -rf "$FIXTURE"; }
check_fixtures() {
  trap remove_fixture EXIT
  trap 'remove_fixture; exit 130' INT TERM
  mkdir -p "$FIXTURE"
  cat > "$FIXTURE/index.md" <<'MD'
---
title: "zz-fixture"
summary: "Fixture project with no cover and no translation."
status: "fixture"
featured: true
weight: 99
---
Fixture body.
MD
  build_site
  has index.html "zz-fixture"
  has index.html '<section id=builds '
  has index.html 'href=#builds>'
  lacks zh-cn/index.html "zz-fixture"
  # The coverless card goes straight from the link to its text body, with no <img> at all.
  has index.html 'href=/projects/personal/zz-fixture/><div class=project-card-body>'
  remove_fixture
  trap - EXIT INT TERM
  build_site
}
check_fixtures

# --- end checks ---

if [ "$failures" -gt 0 ]; then
  echo "$failures check(s) failed"
  exit 1
fi
echo "ALL CHECKS PASSED"
