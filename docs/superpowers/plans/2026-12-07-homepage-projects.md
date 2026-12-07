# 主页改版（双入口首页 + Projects 栏目）Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 rasin.cyou 升级到 Blowfish v3.12.0，并加入双排精选项目的首页和一个含七个项目的 Projects 栏目，中英双语。

**Architecture:** 主题升级是独立的第一步。项目以页面包形式放在 `content/projects/{research,personal}/`，元数据在 front matter；首页由 `layouts/index.html` 调用一个新局部模板，从两个子栏目取 `featured` 项目渲染卡片。所有改动都在站点自己的 `layouts/`、`assets/`、`i18n/`、`content/`、`config/` 里，不改主题子模块内的文件。

**Tech Stack:** Hugo extended 0.171.0，Blowfish v3.12.0（git 子模块），GitHub Pages（`.github/workflows/hugo.yml`），bash 检查脚本。

**Spec:** `docs/superpowers/specs/2026-12-07-homepage-projects-design.md`（执行者必须同时阅读）

## Global Constraints

- 全部工作在分支 `feat/projects-homepage` 上。**不 push，不合并到 `main`**：推到 `main` 即上线，由 Yuyang 执行或明确授权。
- Hugo 固定 **0.171.0** extended（主题 v3.12.0 允许 0.168.0–0.171.0；winget 的最新版 0.171.1 超出上限，不能用）。本机与 CI 必须一致。
- 不修改 `themes/blowfish/` 内任何文件，只移动子模块指针。
- 不动：已有博客文章、`content/Publications/`、`content/music/`、`content/movies/`、`content/gamedev/`、评论系统、域名。
- 不出现任何未发布游戏（中医模拟器、荆棘兽盟、黑域航线、Open Kitchen、百川埠、SilkRoad-Astra、red-app 小工具）和教学类内容（BARTender、Vibe-APOSD、how-to-agentops）。
- 文案事实只来自各仓库 README、App Store 页面和 spec 的表格。不写星标数、下载量、用户量等数字。
- 署名规则：七个项目都写作 Yuyang 的项目，不列合作者。只有 Purrfect Tap 标注 "Guesswhat Studio"；Calabash、Linnet、Skills-Charter 不提工作室。EducAgent 注明是他博士后的主要工作。三个研究项目不放论文链接。
- 状态如实：Skills-Charter "0.1.0 preview"，Calabash "v0.5.7 pre-release"，kubmonitor_cli "v0.4.0"，Purrfect Tap "v1.1 on the App Store"，EducAgent "research prototype"，VioScope-agent "in development"，Linnet "running"。
- Purrfect Tap 链接用 `https://apps.apple.com/app/id6801478096`（不带地区）和 `https://guesswhat-studio.github.io/purrfect-tap-site/`，不链私有仓库。
- 每个新页面都有 `index.md` 与 `index.zh-cn.md`。
- 现状描述：爱丁堡大学 VIOS 组博士后（Postdoctoral Researcher, VIOS, University of Edinburgh），隶属 CHAI。

## Review Focus

1. **主题大版本升级破坏现有自定义**：`layouts/_default/simple.html`、`layouts/partials/comments.html`、`layouts/shortcodes/news.html`、`assets/css/custom.css`、About 的 `typeit`/`timeline`/`gallery` 短代码在 v3 下应照常渲染。→ Task 1 的检查。
2. **项目没有封面图**：卡片应显示无图版式，不出现破图或构建报错。→ Task 3 的检查。
3. **某项目缺中文翻译**：中文首页应跳过该项目，不报错、不混入英文卡片。→ Task 3 的检查。
4. **本机与 CI 的 Hugo 版本不一致**：检查脚本应在版本不是 0.171.0 时直接失败。→ Task 1。
5. **手机宽度与暗色模式**：375px 下卡片单列、无横向滚动，跳转链接可点；暗色下状态标记可读。→ Task 6 的浏览器检查。

## File Structure

| 文件 | 职责 |
|---|---|
| `scripts/check-site.sh`（新建） | 构建站点并对 `public/` 做断言；每个任务往里加自己的断言 |
| `.github/workflows/hugo.yml`（改） | `HUGO_VERSION` |
| `themes/blowfish`（子模块指针） | v3.12.0 |
| `content/projects/_index{,.zh-cn}.md`、`research/_index*`、`personal/_index*`（新建） | 栏目与两个子栏目的列表页 |
| `content/projects/<track>/<slug>/index{,.zh-cn}.md` + `featured.*`（新建 ×7） | 项目页 |
| `layouts/shortcodes/project-meta.html`（新建） | 在项目页顶部渲染状态、角色、链接按钮 |
| `layouts/partials/home-projects.html`（新建） | 首页的跳转链接和两排卡片 |
| `layouts/index.html`（改） | 在 hero 与 News 之间调用上面的局部模板 |
| `i18n/en.yaml`、`i18n/zh-cn.yaml`（新建） | 首页与项目元数据的界面文字 |
| `assets/css/custom.css`（改） | 卡片栅格、状态标记 |
| `config/_default/menus.{en,zh-cn}.toml`、`languages.{en,zh-cn}.toml`（改） | 菜单项、作者副标题 |
| `content/about/_index{,.zh-cn}.md`、`content/news{,.zh-cn}.md`（改） | 简介与 2026 动态 |

**项目 slug 与分排（后续任务都用这些名字）：**
`research/vioscope-agent`、`research/educagent`、`research/kubmonitor-cli`、`personal/purrfect-tap`、`personal/calabash`、`personal/linnet`、`personal/skills-charter`。`weight` 按此顺序在各排内取 10、20、30、40。

**项目 front matter 约定：**

```yaml
title: "VioScope-agent"
summary: "一句话定位"
status: "in development"
role: "Author and maintainer"
featured: true
weight: 10
showDate: false
links:
  - name: "GitHub"
    url: "https://github.com/vios-s/VioScope-agent"
```

---

### Task 1: 分支、检查脚本、主题与 Hugo 升级

**Files:**
- Create: `scripts/check-site.sh`
- Modify: `.github/workflows/hugo.yml`（`HUGO_VERSION: 0.141.0` → `0.171.0`）、`themes/blowfish`（子模块指针）
- 可能 Modify: `layouts/index.html`、`layouts/_default/simple.html`、`layouts/partials/comments.html`、`assets/css/custom.css`、`config/_default/*.toml`（仅在 v3 下出问题时）

**Interfaces:**
- Produces: `bash scripts/check-site.sh`，退出码 0 表示全部通过，末行打印 `ALL CHECKS PASSED`；内部提供函数 `has <file-under-public> <fixed-string>` 和 `lacks <file-under-public> <fixed-string>`，失败时打印 `FAIL: ...` 并最终以非零退出。后续任务在脚本的 `# --- checks ---` 区追加断言。

- [ ] **Step 1: 建分支，并把设计文档与本计划纳入版本控制**

```bash
git switch -c feat/projects-homepage
git restore --staged themes/blowfish
git add docs/superpowers && git commit -m "docs: homepage redesign spec and plan"
```

- [ ] **Step 2: 写 `scripts/check-site.sh` 和基线断言**

脚本先断言 `hugo version` 含 `v0.171.0` 且含 `extended`，否则打印 `FAIL: hugo must be v0.171.0 extended` 并退出；再运行 `hugo --gc --minify --destination public`，构建失败即退出。基线断言都针对升级前就存在的页面，用来证明升级没破坏它们：

```bash
has index.html "News &amp; Updates"
has index.html "Passed my PhD Viva"
has zh-cn/index.html "新闻与动态"
has about/index.html "Professional Services"
has about/index.html "typeit"
has publications/index.html "CRCE"
has blogs/index.html "ViosClaw"
has gamedev/why-silkroad/index.html "Slipways"
has zh-cn/gamedev/why-silkroad/index.html "Slipways"
```

`publications` 的实际输出路径大小写以构建结果为准，写断言前先 `ls public` 确认。

- [ ] **Step 3: 运行，确认因版本不符而失败**

Run: `bash scripts/check-site.sh`
Expected: `FAIL: hugo must be v0.171.0 extended`（本机现为 0.141.0）

- [ ] **Step 4: 升级本机 Hugo 与 CI**

```bash
winget install Hugo.Hugo.Extended --version 0.171.0 --force
```

并把 `.github/workflows/hugo.yml` 的 `HUGO_VERSION` 改为 `0.171.0`。若 winget 无该精确版本，从 Hugo 的 GitHub release 取 0.171.0 extended 的 Windows 包；若都不可得，改用 0.168.x 至 0.170.x 中可得的最高版本，并把脚本、CI、本计划里的版本号一并改成它。

- [ ] **Step 5: 把主题指到 v3.12.0**

```bash
git -C themes/blowfish fetch --tags origin
git -C themes/blowfish checkout v3.12.0
```

- [ ] **Step 6: 运行检查并修复，直到通过**

Run: `bash scripts/check-site.sh`
逐个处理构建报错和失败的断言。先读主题 v3 的 release notes 与 `themes/blowfish/config/_default/params.toml`，对照本站 `config/_default/params.toml` 处理改名或移除的参数。本站 `layouts/index.html` 是从旧版主题复制后加了 News 段的；以 v3 的 `themes/blowfish/layouts/index.html` 为底重新套上 News 段，保持 "hero 之后是 News" 的行为，不启用 recent-articles。`simple.html` 和 `comments.html` 同样对照 v3 的对应文件核对。
Expected: 末行 `ALL CHECKS PASSED`

- [ ] **Step 7: 浏览器看一眼现有页面**

用 `hugo server` 预览，查看 `/`、`/about/`、`/Publications/`、一篇博客、`/zh-cn/`，明暗各一次。确认背景图、打字效果、时间线、图库、代码高亮、评论区位置与升级前一致。发现问题回到 Step 6。

- [ ] **Step 8: 提交（主题升级独立成一个提交）**

```bash
git add themes/blowfish .github/workflows/hugo.yml scripts/check-site.sh layouts assets config
git commit -m "chore: upgrade Blowfish to v3.12.0 and Hugo to 0.171.0"
```

- [ ] **Step 9: 停下来向 Yuyang 汇报**

说明升级结果、为适配 v3 改了哪些文件、有无未解决的差异。Yuyang 想先单独上线主题升级来观察的话，由他把这个提交推到 `main`；否则继续 Task 2。**若破坏面大到无法在本任务内修好**，按 spec 退回：`git -C themes/blowfish checkout v2.100.0`，Hugo 用 0.157.0 以内版本，改版在 v2.100.0 上继续，并告知 Yuyang。

---

### Task 2: Projects 栏目、项目元数据短代码、菜单

**Files:**
- Create: `content/projects/_index.md`、`_index.zh-cn.md`、`research/_index.md`、`research/_index.zh-cn.md`、`personal/_index.md`、`personal/_index.zh-cn.md`
- Create: `content/projects/research/kubmonitor-cli/index.md`、`index.zh-cn.md`、`featured.svg`（首个项目，用来打通渲染）
- Create: `layouts/shortcodes/project-meta.html`、`i18n/en.yaml`、`i18n/zh-cn.yaml`
- Modify: `config/_default/menus.en.toml`、`menus.zh-cn.toml`、`assets/css/custom.css`、`scripts/check-site.sh`

**Interfaces:**
- Produces: 短代码 `{{< project-meta >}}`（无参数），读取当前页的 `status`、`role`、`links` 并渲染；i18n 键 `projects.status`、`projects.role`、`projects.view_all`、`projects.jump_research`、`projects.jump_builds`；CSS 类 `.project-status`（状态标记）、`.project-links`（链接按钮行）。
- 栏目标题：`/projects/` "Projects" / "项目"；`/projects/research/` "Research & Lab Tools" / "研究与实验室工具"；`/projects/personal/` "Things I Build" / "个人作品"。三个 `_index` 都设 `cardView: true`。

- [ ] **Step 1: 往检查脚本加断言**

```bash
has projects/index.html "Research &amp; Lab Tools"
has projects/research/index.html "kubmonitor_cli"
has projects/research/kubmonitor-cli/index.html "v0.4.0"
has projects/research/kubmonitor-cli/index.html "https://pypi.org/project/kubmonitor-cli/"
has projects/research/kubmonitor-cli/index.html "project-status"
has zh-cn/projects/research/kubmonitor-cli/index.html "v0.4.0"
has zh-cn/projects/index.html "研究与实验室工具"
has index.html "/projects/"
has zh-cn/index.html "/zh-cn/projects/"
```

- [ ] **Step 2: 运行，确认新断言失败**

Run: `bash scripts/check-site.sh` — Expected: 上述各条 `FAIL`

- [ ] **Step 3: 实现**

写三组 `_index`、i18n 文件、短代码、kubmonitor-cli 的中英项目页（正文第一行调用 `{{< project-meta >}}`，其后按 spec 写：定位、解决什么问题、当前状态、角色）。事实来源 `gh api repos/vios-s/kubmonitor_cli/readme`，封面取该仓库 `assets/logo.svg`。链接：GitHub `https://github.com/vios-s/kubmonitor_cli`、PyPI `https://pypi.org/project/kubmonitor-cli/`。菜单在 en 用 `pageRef = "projects"`、zh-cn 用 `url = "/projects/"`（沿用该文件现有写法），`weight = 3`。短代码里 `links` 为空或缺失时不输出链接行。

- [ ] **Step 4: 运行检查** — Expected: `ALL CHECKS PASSED`

- [ ] **Step 5: 提交**

```bash
git add content/projects layouts/shortcodes/project-meta.html i18n config assets scripts
git commit -m "feat: add Projects section with project-meta shortcode"
```

---

### Task 3: 首页双排卡片与跳转链接

**Files:**
- Create: `layouts/partials/home-projects.html`
- Modify: `layouts/index.html`、`assets/css/custom.css`、`scripts/check-site.sh`

**Interfaces:**
- Consumes: Task 2 的 i18n 键、`.project-status`、子栏目路径 `/projects/research`、`/projects/personal`、front matter 的 `featured`、`weight`、`summary`、`status`。
- Produces: 首页上两个带锚点的区块，`id="research"` 与 `id="builds"`；hero 下方的跳转链接指向 `#research`、`#builds`；卡片 CSS 类 `.home-projects`、`.project-card`。

- [ ] **Step 1: 往检查脚本加断言**

```bash
has index.html 'id="research"'
has index.html 'id="builds"'
has index.html 'href="#research"'
has index.html 'href="#builds"'
has index.html "/projects/research/kubmonitor-cli/"
has zh-cn/index.html "/zh-cn/projects/research/kubmonitor-cli/"
has zh-cn/index.html "个人作品"
```

minify 可能去掉属性引号，断言字符串以实际输出为准调整，但必须仍能区分"有"与"无"。

再加针对 Review Focus 2 和 3 的夹具检查，写成脚本里的函数 `check_fixtures`：在 `content/projects/personal/zz-fixture/` 生成一个只有 `index.md`、无封面图、无中文版、`featured: true` 的项目，构建后断言 `has index.html "zz-fixture"`、`lacks zh-cn/index.html "zz-fixture"`、`lacks index.html 'src=""'`，然后删除夹具目录并重新构建。夹具无论断言成败都必须被删除（用 `trap`）。

- [ ] **Step 2: 运行，确认失败**

- [ ] **Step 3: 实现 `home-projects.html` 并在 `layouts/index.html` 的 hero 与 News 之间调用**

每排：`site.GetPage "/projects/<track>"` → `.RegularPages` 中 `featured` 为真者按 `weight` 升序；排标题用子栏目的 `.Title`，右侧 "查看全部 →" 链到子栏目。当前语言下某排为空时整排不渲染，对应的跳转链接也不渲染。卡片：封面（页面资源 `featured*`，位图用 Hugo 图像处理生成缩略图，SVG/GIF 直接引用；无封面则不输出 `<img>`）、标题、`summary`、`.project-status`。栅格：≥1024px 每行最多 4 张，≥640px 2 张，更窄 1 张。颜色只用 Blowfish 的中性色与 primary 色类或其 CSS 变量，保证明暗两套配色。

- [ ] **Step 4: 运行检查** — Expected: `ALL CHECKS PASSED`，且 `git status` 中没有 `zz-fixture`

- [ ] **Step 5: 提交**

```bash
git add layouts assets scripts && git commit -m "feat: featured project rows and jump links on the homepage"
```

---

### Task 4: 其余六个项目页

**Files:**
- Create: `content/projects/research/{vioscope-agent,educagent}/` 与 `content/projects/personal/{purrfect-tap,calabash,linnet,skills-charter}/`，各含 `index.md`、`index.zh-cn.md`、`featured.*`
- Modify: `scripts/check-site.sh`

**Interfaces:**
- Consumes: Task 2 的 front matter 约定与 `{{< project-meta >}}`。

事实来源与链接：

| slug | 事实来源 | links |
|---|---|---|
| vioscope-agent | `gh api repos/vios-s/VioScope-agent/readme` 及其 `docs/VioScope-roadmap.md` | GitHub |
| educagent | `gh api repos/CHAI-UK/EducAgent/readme`（2026-11 新仓库；不要引用 EducAgentOld / EducAgent-Passive 的内容） | GitHub |
| purrfect-tap | App Store 页面；本地 `D:\Workspace\GuesswhatStudio\Purrfect Tap` | App Store、Support & Privacy |
| calabash | 本地 `D:\Workspace\GuesswhatStudio\Calabash\README.md`、`README.zh-CN.md`；logo 在其 `docs/assets/` | GitHub、Live demo `https://guesswhat-studio.github.io/Calabash/` |
| linnet | `gh api repos/Guesswhat-Studio/Linnet/readme`、`README_zh.md`；`assets/teaser.gif` | GitHub、Live site `https://guesswhat-studio.github.io/Linnet/` |
| skills-charter | 本地 `D:\Workspace\GuesswhatStudio\Skills-as-Docs\README.md` | GitHub `https://github.com/Guesswhat-Studio/Skills-Charter` |

- [ ] **Step 1: 往检查脚本加断言**

```bash
for p in research/vioscope-agent research/educagent personal/purrfect-tap personal/calabash personal/linnet personal/skills-charter; do
  has "projects/$p/index.html" "project-status"
  has "zh-cn/projects/$p/index.html" "project-status"
  has index.html "/projects/$p/"
done
has projects/personal/purrfect-tap/index.html "https://apps.apple.com/app/id6801478096"
has projects/personal/purrfect-tap/index.html "Guesswhat Studio"
lacks projects/personal/purrfect-tap/index.html "github.com/Guesswhat-Studio/purrfect-tap/"
has projects/personal/skills-charter/index.html "0.1.0"
has projects/personal/calabash/index.html "v0.5.7"
for p in calabash linnet skills-charter; do lacks "projects/personal/$p/index.html" "Guesswhat Studio"; done
has projects/research/educagent/index.html "postdoc"
```

再加一个函数 `lacks_anywhere <fixed-string>`，断言 `public/` 下任何 HTML 都不含该字符串，并用于：`中医模拟器`、`CMSimulator`、`荆棘兽盟`、`Thorn Pact`、`BlackSector`、`黑域航线`、`OpenKitchen`、`百川埠`、`SilkRoad-Astra`、`BARTender`。`SilkRoad` 本身出现在已有的 devlog 里，不在禁用之列。Calabash 等页面的 GitHub 链接含带连字符的 `Guesswhat-Studio`，上面的 `lacks` 用的是带空格的 "Guesswhat Studio"，两者不冲突；页脚或站点公共部分若含带空格的写法，把断言范围收窄到正文区域。

- [ ] **Step 2: 运行，确认失败**

- [ ] **Step 3: 写六个项目的中英页面并放入封面**

每页结构同 kubmonitor-cli。封面优先用仓库里已有的 logo、截图或 teaser；VioScope-agent、EducAgent、Skills-Charter 若仓库中没有可用图，做一张统一风格的占位 SVG（纯色底加项目名），并记入交付清单，由 Yuyang 日后补图。Purrfect Tap 用本地项目里的图标或截图素材；不从 App Store 下载图片。

- [ ] **Step 4: 运行检查** — Expected: `ALL CHECKS PASSED`

- [ ] **Step 5: 提交**

```bash
git add content/projects scripts && git commit -m "feat: add six project pages"
```

---

### Task 5: About、作者副标题、2026 动态

**Files:**
- Modify: `content/about/_index.md`、`content/about/_index.zh-cn.md`、`config/_default/languages.en.toml`、`languages.zh-cn.toml`、`content/news.md`、`content/news.zh-cn.md`、`scripts/check-site.sh`

- [ ] **Step 1: 往检查脚本加断言**

```bash
has about/index.html "Postdoctoral"
has about/index.html "VIOS"
has about/index.html "CHAI"
has about/index.html "/projects/research/"
has about/index.html "Professional Services"
has about/index.html "Yuyang_CV.pdf"
has zh-cn/about/index.html "博士后"
has index.html "Purrfect Tap"
has index.html "Enhanced ELM"
has zh-cn/index.html "Enhanced ELM"
```

- [ ] **Step 2: 运行，确认失败**

- [ ] **Step 3: 改写**

About 的 Biography 段改成两到三小段的第一人称简介：现为爱丁堡大学 VIOS 组博士后、隶属 CHAI；研究与实验室工具这条线（指向 `/projects/research/`）；个人作品这条线（指向 `/projects/personal/`）；学历与原有研究方向压缩成一句。原简介里关于论文数量、专利、会员资格、合作机构的事实可保留但不新增。`typeit` 问候语、照片、Talks、Professional Services、CV 链接原样保留。

两个 `languages.*.toml` 的 `headline` 与 `bio` 改为 "Postdoctoral Researcher, VIOS, University of Edinburgh" / "爱丁堡大学 VIOS 组博士后"；删除 `ko-fi = "https://ko-fi.com/username"` 这条占位链接。

News 在最前面加三条，中英各自格式沿用现有条目：

- Sep, 2026：kubmonitor_cli v0.4.0 发布，链到 `/projects/research/kubmonitor-cli/`
- Sep, 2026：Enhanced ELM 上架 Chrome Web Store，链到 `https://chromewebstore.google.com/detail/enhanced-elm/edofogjhmphlpkmldacibdbibfamnnbp`
- Aug, 2026：Purrfect Tap 上架 App Store，链到 `/projects/personal/purrfect-tap/`

不写博士后入职日期（未知），不写 PhenoAssistant（作者身份未确认）。

- [ ] **Step 4: 运行检查** — Expected: `ALL CHECKS PASSED`

- [ ] **Step 5: 提交**

```bash
git add content/about content/news.md content/news.zh-cn.md config scripts
git commit -m "feat: update About, author headline and 2026 news"
```

---

### Task 6: 整体验收与交付

**Files:** 无新增；发现问题时修改对应任务的文件。

- [ ] **Step 1: 全量检查**

Run: `bash scripts/check-site.sh`
Expected: `ALL CHECKS PASSED`，构建输出无 `ERROR`，无提到本站自己模板的 `WARN`。

- [ ] **Step 2: 浏览器验收**

`hugo server` 预览，逐页查看 en 与 zh-cn 的：首页、`/projects/`、两个子栏目列表、七个项目页、About。每页在明、暗配色和 375px、768px、桌面三种宽度下检查：卡片栅格为 1、2、最多 4 列；无横向滚动；跳转链接滚到对应排；状态标记可读；封面无变形；所有外链地址与 Global Constraints 一致；语言切换能在同一页的两种语言间来回。

- [ ] **Step 3: 修复发现的问题并提交**（无问题则跳过）

- [ ] **Step 4: 向 Yuyang 交付**

汇报内容：分支名与提交列表；检查脚本结果；用了占位封面的项目清单；需要他确认的文案（About 简介、作者副标题、三条 News）；主题升级中做的适配。提醒：上线需要他把分支合并并推到 `main`，CI 会用 Hugo 0.171.0 构建；上线后看一眼 rasin.cyou 的首页和 `/zh-cn/`。
