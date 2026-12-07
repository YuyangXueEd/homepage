# 主页改版设计：双入口首页 + Projects 栏目

日期：2026-12-07　状态：待 Yuyang 批准（已含审阅后的回答）

## 意图

rasin.cyou 自 2026-03-19 起没有更新，站内没有任何展示项目的位置。Yuyang 希望主页同时服务两类访客：

1. **学术访客**：因为 VioScope-agent、EducAgent 这类研究与实验室工作而关注他，并能顺着找到论文。
2. **作品集访客**：看到他自己开发并已发布的小产品，作为作品集和成果展示。

两类访客都应在首页第一屏找到自己要的东西，不需要翻过对方的内容。

## 目标

- 首页在个人介绍之下出现两排精选项目卡片：研究与实验室工具、独立作品。
- 新增 Projects 栏目，每个项目一个独立页面。
- 首批上线七个项目（见下表）。
- About 改写为反映"已毕业 + 两条线"的现状。
- News 补上 2026 年的里程碑。
- 首页、项目页、About、News 均有英文和简体中文两个版本。

## 不做

- 不换主题，不改主题子模块内的文件（升级主题版本见"主题升级"）。
- 不改域名、部署流程、评论系统。
- 不动已有博客文章、Publications、Music、Movies。
- 不放任何未发布的游戏（中医模拟器、荆棘兽盟 v2、黑域航线、Open Kitchen、百川埠、SilkRoad-Astra、red-app 小工具）。上架后另行添加。GameDev 栏保持现状。
- 不放教学类内容（BARTender、Vibe-APOSD、how-to-agentops），这次不讨论。

## 反目标

- 学术访客第一眼看到的是一款游戏，或作品集被压在论文列表之后。
- 把预览版写成成熟产品，或把多人协作项目写成个人独立完成。
- 改动在未经 Yuyang 确认的情况下出现在线上。

## 约束

- Hugo extended 0.141.0（本机与 CI 一致），部署由 `.github/workflows/hugo.yml` 在 push 到 `main` 时自动发布。**因此全部工作在分支上进行，合并与推送由 Yuyang 决定。**
- 站点已有自定义首页 `layouts/index.html`：先渲染 `params.homepage.layout`（当前为 hero），再渲染来自 `content/news.md` 的 News 列表。改版在此文件上扩展。
- 已提交的主题版本是 v2.98.0（线上在用），工作区暂存了升到 v2.100.0 的指针。Yuyang 决定把主题升到最新，见"主题升级"。
- 默认语言 en，中文为 `*.zh-cn.md` 同名文件；中文菜单用 `url` 而非 `pageRef`。

## 方案比较

| 方案 | 内容 | 取舍 |
|---|---|---|
| 一、首页双入口 + 统一 Projects 栏目 | 首页两排精选卡片，项目各自成页 | 两类访客第一屏分流；需要自定义首页并为每个项目准备图文 |
| 二、只加 Projects 页 | 菜单加一项，混排加标签筛选 | 工作量最小；首页仍看不出今年的产出，两类内容混在一起 |
| 三、两个站分工 | 个人站只讲学术，独立作品交给 Guesswhat Studio 官网 | 身份最干净；个人站不再是作品集，且官网维护权不完全在 Yuyang 手上 |

**Yuyang 选择方案一**，因为只有它同时满足两个目的。

## 设计

### 首页（Yuyang 已同意的版式）

```text
[ 头像 + 一句话介绍 + 社交链接 ]      ← 现有 hero，保留
Research & Lab Tools      查看全部 →
[VioScope-agent] [EducAgent] [kubmonitor_cli]
Things I Build            查看全部 →
[Purrfect Tap] [Calabash] [Linnet] [Skills-Charter]
[ News & Updates ]                    ← 现有，保留
```

卡片显示封面图、名称、一句话定位、状态标记。窄屏下每排折成单列。

### 首批项目

| 项目 | 排 | 对外链接 | 如实标注 |
|---|---|---|---|
| VioScope-agent | 研究 | github.com/vios-s/VioScope-agent | VIOS 组内 SOP agent 系统，进行中；作者与维护者 |
| EducAgent | 研究 | github.com/CHAI-UK/EducAgent | CHAI 项目，研究原型；Yuyang 博士后期间的主要工作，写作他的项目 |
| kubmonitor_cli | 研究 | 仓库 + PyPI `kubmonitor-cli` | v0.4.0；写作他的项目 |
| Purrfect Tap | 独立 | https://apps.apple.com/app/id6801478096 + 隐私页站点 | 已上架 App Store（英、美区可见；中国区搜不到），v1.1；源码私有，不链仓库 |
| Calabash | 独立 | 仓库 + guesswhat-studio.github.io/Calabash | v0.5.7 预发布；作者 |
| Linnet | 独立 | 仓库 + guesswhat-studio.github.io/Linnet | 运行中；写作他的项目 |
| Skills-Charter | 独立 | github.com/Guesswhat-Studio/Skills-Charter | 0.1.0 预览版；作者 |

分排是我的提议（Yuyang 未反对）：kubmonitor_cli 归研究排，Skills-Charter 归独立排。

### 以下是我的决定，可改

- **内容结构**：`content/projects/research/<slug>/` 与 `content/projects/personal/<slug>/`，每个项目一个页面包（`index.md`、`index.zh-cn.md`、`featured.*`）。两个子栏目的列表页就是"查看全部"的落点，不需要新分类法。
- **项目元数据**放 front matter：`summary`、`status`、`role`、`links`（名称 + 地址）、`featured`、`weight`。首页取各子栏目中 `featured: true` 的项目按 `weight` 排序。
- **项目页正文**：一句话定位、它解决什么问题、当前状态、Yuyang 的角色、链接；有相关论文的链到 Publications。篇幅短，不写教程。
- **首页实现**：扩展 `layouts/index.html`，两排卡片抽成一个局部模板；卡片样式沿用 Blowfish 现有卡片的观感，必要的补充写进 `assets/css/custom.css`。
- **菜单**：en 与 zh-cn 各加一项 Projects / 项目，权重排在 About 之后、Publications 之前。
- **About**：改为较短的简介，说明已获博士学位及当前两条线；保留 CV 链接、照片、Talks、Professional Services。
- **News**：新增 2026 年条目。候选：Purrfect Tap 上架（2026-08）、kubmonitor_cli v0.4.0（2026-09）、Enhanced-ELM 上架 Chrome 商店（2026-09）、PhenoAssistant 发表于 Nature Communications（需 Yuyang 确认是否为作者）。最终清单写好后交 Yuyang 确认。
- **作者副标题**：`languages.*.toml` 里的 headline 目前是 "PhD, University of Edinburgh"，文字是否调整随 About 一起交 Yuyang 确认。

## 留给实现者

- 封面图来源：优先用各仓库已有的 logo、截图、teaser；Purrfect Tap 用 App Store 截图或本地素材。某个项目确实没有可用图时，先用统一风格的占位封面并在交付时列出，由 Yuyang 补图。
- 卡片的具体栅格、间距、状态标记的样式。
- 每个项目中英文案的措辞。事实以仓库 README 和本文表格为准，不得编造用户量、星标数等数字。
- 验证：`hugo` 构建无报错；本地预览检查 en 与 zh-cn 的首页、两个列表页、七个项目页，以及明暗两种配色和手机宽度。

## 审阅后补充（我的决定）

- **第一屏分流**：在个人介绍下方加两条跳转链接（Research & Lab Tools / Things I Build），分别跳到两排卡片。手机上两排仍按研究在前、独立在后排列，靠跳转链接避免作品集访客必须翻过研究卡片。
- **Purrfect Tap 的事实来源**：App Store 页面与本地 `D:\Workspace\GuesswhatStudio\Purrfect Tap`；隐私页站点地址取自 `Guesswhat-Studio/purrfect-tap-site` 的 GitHub Pages。

## Yuyang 的回答（2026-12-07）

- **现状**：爱丁堡大学 VIOS 组博士后，同时隶属 CHAI，仍在爱丁堡。About、首页一句话介绍、作者副标题据此改写。
- **角色**：上表"如实标注"一栏已按他的回答更新。Calabash、kubmonitor_cli、EducAgent 都写作他的项目；EducAgent 是他博士后的主要工作。
- **论文**：VioScope-agent、EducAgent、kubmonitor_cli 都没有对应论文，它们是项目。项目页不放论文链接，Publications 不动。原先"有相关论文的链到 Publications"一条对首批项目不适用，保留给以后。
- **Guesswhat Studio 的用法**：只有游戏以 Guesswhat Studio 名义发布。首批项目里只有 Purrfect Tap 标注"Guesswhat Studio 出品"；Calabash、Linnet、Skills-Charter 写作他的个人项目，不提工作室（仓库链接仍指向它们实际所在的 Guesswhat-Studio 组织）。
- **Linnet**：直接写作他的项目，不提其他贡献者。
- 因此独立排的子栏目目录用 `personal` 而不是 `studio`（我的决定）。

## 主题升级

Yuyang 决定把 Blowfish 升到最新版，并通过部署检查是否有问题。顺序：

1. 先单独升级主题：把子模块指到最新发布版；若最新版要求的 Hugo 高于 0.141.0，同步升级本机与 `.github/workflows/hugo.yml` 中的 Hugo 版本。
2. 本地构建并预览现有页面（首页、About、Publications、一篇博客、GameDev、中英文），确认现有自定义布局（`layouts/index.html`、`simple.html`、评论局部模板、`custom.css`）没有被新版破坏。
3. 主题升级作为独立提交，先于改版内容，方便出问题时单独回退。
4. 推送到 main 即上线，由 Yuyang 执行或明确授权后执行；上线后检查 rasin.cyou。
5. 改版内容在升级后的主题上开发和验证。

**查到的版本情况（2026-12-07）**：Blowfish 最新发布版是 v3.12.0（2026-12-04），是从 v2 到 v3 的大版本跨越，要求 Hugo 0.168.0 至 0.171.0。站点目前是 v2.98.0 配 Hugo 0.141.0，暂存的 v2.100.0 支持 Hugo 0.141.0 至 0.157.0。因此"升到最新"意味着同时升级 Hugo（本机与 CI），并且自定义布局需要按 v3 重新核对。

**Yuyang 已确认**：目标定为 v3.12.0。如果本地核对发现自定义布局破坏面很大，退回 v2.100.0 完成这次改版，v3 升级另开一次。
