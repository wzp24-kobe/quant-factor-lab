"""把 Markdown 研究报告导出为单文件 HTML（图片以 base64 内嵌，可直接发送/上传）。

用法：
    python scripts/export_html.py
"""
from __future__ import annotations

import base64
import re
import sys
from pathlib import Path

import markdown

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import REPORT_DIR, ROOT

MD_FILE = REPORT_DIR / "研究报告.md"
HTML_FILE = REPORT_DIR / "研究报告.html"

CSS = """
:root {
  --ink: #1a1a1a; --sub: #5a5a5a; --line: #e3e6ea;
  --brand: #1f3864; --accent: #c00000; --bg-soft: #f7f8fa;
}
* { box-sizing: border-box; }
body {
  margin: 0 auto; padding: 56px 32px 96px; max-width: 900px;
  font-family: "Microsoft YaHei", "PingFang SC", "Hiragino Sans GB", system-ui, sans-serif;
  color: var(--ink); line-height: 1.85; font-size: 15.5px;
  background: #fff; -webkit-font-smoothing: antialiased;
}
h1 {
  font-size: 30px; line-height: 1.35; margin: 0 0 8px; padding-bottom: 20px;
  border-bottom: 3px solid var(--brand); font-weight: 700; letter-spacing: -.3px;
}
h2 {
  font-size: 20px; margin: 52px 0 18px; padding-left: 14px;
  border-left: 4px solid var(--brand); font-weight: 700;
}
h3 { font-size: 16.5px; margin: 30px 0 12px; color: var(--brand); }
blockquote {
  margin: 0 0 30px; padding: 14px 18px; background: var(--bg-soft);
  border-left: 3px solid #ccd3dd; color: var(--sub); font-size: 13.5px; line-height: 1.7;
}
blockquote p { margin: 4px 0; }
img {
  display: block; width: 100%; height: auto; margin: 22px 0 8px;
  border: 1px solid var(--line); border-radius: 6px;
}
table {
  width: 100%; border-collapse: collapse; margin: 18px 0 26px;
  font-size: 13.5px; font-variant-numeric: tabular-nums;
}
th {
  background: var(--brand); color: #fff; font-weight: 600;
  padding: 10px 12px; text-align: left; white-space: nowrap;
}
td { padding: 9px 12px; border-bottom: 1px solid var(--line); }
tbody tr:nth-child(even) { background: #fafbfc; }
tbody tr:hover { background: #f0f4f9; }
strong { color: var(--accent); font-weight: 700; }
code {
  background: var(--bg-soft); padding: 2px 6px; border-radius: 4px;
  font-size: .88em; font-family: ui-monospace, Consolas, monospace;
}
hr { border: none; border-top: 1px solid var(--line); margin: 44px 0 22px; }
ol, ul { padding-left: 24px; }
li { margin: 8px 0; }
em { color: var(--sub); font-style: normal; }
@media print {
  body { padding: 20px; max-width: 100%; font-size: 12.5px; }
  h2 { page-break-after: avoid; }
  img, table { page-break-inside: avoid; }
}
"""


def embed_images(html: str, base_dir: Path) -> str:
    """把 <img src="figures/xxx.png"> 换成内联 base64。"""
    def _repl(match: re.Match) -> str:
        src = match.group(1)
        if src.startswith(("http://", "https://", "data:")):
            return match.group(0)
        path = (base_dir / src).resolve()
        if not path.exists():
            # 兼容旧版报告里的 figures/ 写法（图片实际在 output/figures/）
            path = (ROOT / "output" / src).resolve()
        if not path.exists():
            return match.group(0)
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        return f'src="data:image/png;base64,{b64}"'

    return re.sub(r'src="([^"]+)"', _repl, html)


def main() -> None:
    if not MD_FILE.exists():
        raise SystemExit(f"未找到报告：{MD_FILE}，请先运行 run_pipeline.py")

    text = MD_FILE.read_text(encoding="utf-8")
    body = markdown.markdown(
        text,
        extensions=["tables", "fenced_code", "toc", "sane_lists"],
        output_format="html5",
    )
    body = embed_images(body, MD_FILE.parent)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>沪深300 多因子选股模型研究报告</title>
<style>{CSS}</style>
</head>
<body>
{body}
</body>
</html>
"""
    HTML_FILE.write_text(html, encoding="utf-8")
    size = HTML_FILE.stat().st_size / 1024
    print(f"已生成 {HTML_FILE}（{size:.0f} KB，图片已内嵌）")


if __name__ == "__main__":
    main()
