# 部署与上线指南

把项目变成两个可以点开的链接，放进作品集、发给甲方。

---

## 一、GitHub Pages：让研究报告变成网页链接

### 1. 在 GitHub 建仓库

打开 https://github.com/new ，填写：

- **Repository name**：`quant-factor-lab`
- **Visibility**：Public（Pages 免费版必须公开）
- 不要勾选 "Add a README file"（本地已有）

### 2. 本地推送

在本项目目录打开终端（PowerShell），执行：

```powershell
git remote add origin https://github.com/<你的用户名>/quant-factor-lab.git
git branch -M main
git push -u origin main
```

推送时会要求登录。推荐用 **Personal Access Token** 而不是密码：

1. 打开 https://github.com/settings/tokens → Generate new token (classic)
2. 勾选 `repo` 权限，生成后**立刻复制**（页面关掉就看不到了）
3. 推送时用户名填 GitHub 用户名，密码处粘贴 token

### 3. 开启 Pages

仓库页面 → **Settings** → 左侧 **Pages** →

- **Source**：Deploy from a branch
- **Branch**：`main`，目录选 **`/docs`**
- 点 Save

大约 1 分钟后，访问：

```
https://<你的用户名>.github.io/quant-factor-lab/
```

落地页就是这里。完整报告在 `/report.html`。

> `docs/` 目录里已经放好 `index.html`（落地页）、`report.html`（完整报告）、`figures/`（配图）。
> 报告里的图片是 base64 内嵌的，单文件即可打开，不依赖网络。

### 4. 以后更新报告

改了代码重跑流水线后，执行：

```powershell
python scripts/run_pipeline.py
python scripts/export_html.py
Copy-Item reports\研究报告.html docs\report.html -Force
Copy-Item output\figures\*.png docs\figures\ -Force
git add -A; git commit -m "更新报告"; git push
```

---

## 二、Streamlit Cloud：做一个能点的在线 Demo

甲方不会读你的代码，但会点一个能跑的页面。

### 1. 确认仓库里有数据

`data/cache/` 下的核心文件（`hs300_daily.csv.gz` 10.6 MB 等）**必须提交**，
否则云端启动时要去抓 300 只股票，要几分钟而且可能被限流。

本项目 `.gitignore` 已经处理好了这一点。

### 2. 部署

1. 打开 https://share.streamlit.io ，用 GitHub 账号登录
2. **New app** →
   - Repository：`<你的用户名>/quant-factor-lab`
   - Branch：`main`
   - Main file path：`app.py`
3. 点 **Deploy**

首次构建约 3–5 分钟。完成后你会得到一个 `https://xxx.streamlit.app` 的链接。

### 3. 本地先跑一遍

```powershell
python -m pip install streamlit
streamlit run app.py
```

浏览器会打开 `http://localhost:8501`，三个页面：

- **研究结论**：绩效表 + 关键图表
- **个股透视**：任选一只成分股，看 8 个因子在 300 只中的位置
- **策略实验室**：实时切换中性化 / 缓冲带 / 调仓周期，重跑回测

---

## 三、放到接单平台上的建议

### 作品描述模板

> **A 股多因子量化研究系统（Python）**
>
> 完整数据流水线：爬取 300 只沪深300 成分股 6 年日线（48.5 万行）→ 清洗复权异常 →
> 构建 8 个价量因子 → 行业+市值双重中性化 → IC 检验 → 分层回测 → 样本外验证 →
> 交易成本核算 → 自动生成 12 图 + 12 章研究报告。
>
> 一条命令跑完全流程，13 个单元测试全部通过，所有数值可复现。
> 附带 Streamlit 交互式 Demo，可实时调整参数查看回测结果。
>
> 技术栈：Python / pandas / numpy / scipy / matplotlib / Streamlit / pytest

### 技能标签怎么选

选：**Python、数据采集、数据处理、数据分析、自动化报表、pandas**

不要选"量化交易""金融工程"——平台上几乎没有这类需求，搜不到也接不到。

### 报价参考

- 类似规模的数据采集 + 清洗 + 报表自动化：**800–3000 元**
- 只做爬虫采集（不含分析）：**300–800 元**
- 带交互式看板的完整交付：**2000–5000 元**

前 3 单最重要，宁可低价也要拿到好评和成交记录。

---

## 四、常见问题

**Q：Pages 打开是 404？**
A：Settings → Pages 里确认目录选的是 `/docs`，且分支是 `main`。首次部署需要 1–2 分钟。

**Q：Streamlit 部署失败，报内存超限？**
A：免费版 1 GB 内存。本项目峰值约 400 MB，正常够用。若报错，把 `hs300_daily.csv.gz`
换成只保留回测区间的数据再提交。

**Q：推代码时提示 `remote origin already exists`？**
A：先执行 `git remote remove origin`，再重新 `git remote add`。

**Q：不想公开数据文件？**
A：那就去掉 Streamlit 部署，只保留 Pages。但 Demo 的转化效果通常比报告好得多。
