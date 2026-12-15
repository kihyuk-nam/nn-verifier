"""md → html 변환기(리포트 md·html 쌍 유지용, 2026-09-30).

보장하는 것: 기존 html의 <head>(CSS)를 그대로 쓰고 본문만 python-markdown(tables·fenced_code)으로 다시 만든다. 표는 <div class="tw">로 감싼다.
보장하지 않는 것: md 안의 raw HTML(<figure><svg>)은 그대로 통과시킬 뿐 검사하지 않는다.
사용: python scripts/md2html.py docs/verifier-프로토타입-리포트.md   (같은 이름 .html을 덮어씀; 기존 .html의 head를 재사용)
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import markdown

DEFAULT_HEAD = """<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
*{{box-sizing:border-box}}
body{{margin:0;background:#fff;color:#222;font-family:-apple-system,"Noto Sans KR","Malgun Gothic",sans-serif;font-size:17px;line-height:1.7}}
main{{max-width:1100px;margin:0 auto;padding:24px 16px 64px}}
h1{{font-size:26px}} h2{{font-size:22px;border-bottom:1px solid #ddd}} h3{{font-size:19px}} h4{{font-size:17px}}
blockquote{{margin:1.2em 0;padding:12px 18px;background:#f3f6fa;border-left:4px solid #2a5d8f;border-radius:4px}}
.tw{{width:100%;overflow-x:auto;margin:0.8em 0 1.2em}}
table{{width:100%;border-collapse:collapse;font-size:15px}} th,td{{border:1px solid #bbb;padding:7px 8px;vertical-align:top;text-align:left}} thead th{{background:#e9edf2}}
code{{font-family:Consolas,Menlo,monospace;font-size:0.88em;background:#f2f2f2;padding:1px 4px;border-radius:3px}}
pre{{background:#f6f8fa;padding:14px;overflow-x:auto;font-size:15px;line-height:1.5}} pre code{{background:none;padding:0}}
figure{{margin:1.2em 0}} figure svg{{width:100%;height:auto}} figcaption{{font-size:15px;color:#555;margin-top:6px}}
</style>
</head>
<body>
<main>
"""


def convert(md_path: Path) -> Path:
    html_path = md_path.with_suffix(".html")
    text = md_path.read_text(encoding="utf-8")
    title_m = re.search(r"^# (.+)$", text, re.M)
    title = title_m.group(1).strip() if title_m else md_path.stem
    if html_path.exists():
        old = html_path.read_text(encoding="utf-8")
        head = old[: old.index("<main>") + len("<main>")] + "\n"
    else:
        head = DEFAULT_HEAD.format(title=title)
    body = markdown.markdown(text, extensions=["tables", "fenced_code"], output_format="html5")
    body = body.replace("<table>", '<div class="tw"><table>').replace("</table>", "</table></div>")
    html_path.write_text(head + body + "\n</main>\n</body>\n</html>\n", encoding="utf-8")
    return html_path


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        out = convert(Path(arg))
        print(out, out.stat().st_size)
