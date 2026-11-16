"""
Compile IEEE Research Paper to PDF using HTML styling and Microsoft Edge headless renderer.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = PROJECT_ROOT / "paper"
SUBMISSION_DIR = PAPER_DIR / "final_submission"

EDGE_PATH = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"


def compile_pdf():
    print("[PDF Compiler] Rendering paper manuscript to styled HTML & PDF...")

    md_path = PAPER_DIR / "AEGIS_QUANTUM_AI_IEEE_PAPER.md"
    html_path = PAPER_DIR / "AEGIS_QUANTUM_AI_IEEE_PAPER.html"
    pdf_dest = SUBMISSION_DIR / "AEGIS_QUANTUM_AI_IEEE_PAPER.pdf"
    pdf_root_dest = PAPER_DIR / "AEGIS_QUANTUM_AI_IEEE_PAPER.pdf"

    md_content = md_path.read_text(encoding="utf-8")

    # Basic markdown parsing to HTML
    lines = md_content.split("\n")
    body_html = []
    in_list = False
    in_table = False

    for line in lines:
        line_s = line.strip()
        if line_s.startswith("# "):
            body_html.append(f"<h1>{line_s[2:]}</h1>")
        elif line_s.startswith("## "):
            body_html.append(f"<h2>{line_s[3:]}</h2>")
        elif line_s.startswith("### "):
            body_html.append(f"<h3>{line_s[4:]}</h3>")
        elif line_s.startswith("- "):
            if not in_list:
                body_html.append("<ul>")
                in_list = True
            body_html.append(f"<li>{line_s[2:]}</li>")
        elif line_s.startswith("|"):
            if "---" in line_s:
                continue
            cols = [c.strip() for c in line_s.split("|")[1:-1]]
            if not in_table:
                body_html.append("<table border='1' cellspacing='0' cellpadding='6'>")
                body_html.append("<tr>" + "".join(f"<th>{c}</th>" for c in cols) + "</tr>")
                in_table = True
            else:
                body_html.append("<tr>" + "".join(f"<td>{c}</td>" for c in cols) + "</tr>")
        elif line_s == "---":
            if in_list:
                body_html.append("</ul>")
                in_list = False
            if in_table:
                body_html.append("</table>")
                in_table = False
            body_html.append("<hr/>")
        elif line_s.startswith("> "):
            body_html.append(f"<blockquote>{line_s[2:]}</blockquote>")
        elif line_s == "":
            if in_list:
                body_html.append("</ul>")
                in_list = False
            if in_table:
                body_html.append("</table>")
                in_table = False
        else:
            # bold replacement
            l_html = line_s
            while "**" in l_html:
                l_html = l_html.replace("**", "<b>", 1).replace("**", "</b>", 1)
            body_html.append(f"<p>{l_html}</p>")

    if in_list:
        body_html.append("</ul>")
    if in_table:
        body_html.append("</table>")

    full_html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Aegis Quantum AI IEEE Paper</title>
<style>
    @page {{
        size: letter;
        margin: 0.75in;
    }}
    body {{
        font-family: 'Times New Roman', Times, serif;
        font-size: 10pt;
        line-height: 1.35;
        color: #000;
    }}
    h1 {{
        text-align: center;
        font-size: 18pt;
        font-weight: bold;
        margin-bottom: 5px;
    }}
    h2 {{
        font-size: 12pt;
        font-weight: bold;
        text-transform: uppercase;
        border-bottom: 1px solid #000;
        padding-bottom: 2px;
        margin-top: 15px;
    }}
    h3 {{
        font-size: 10pt;
        font-weight: bold;
        font-style: italic;
    }}
    p, li {{
        text-align: justify;
    }}
    blockquote {{
        background: #f4f4f4;
        border-left: 4px solid #333;
        margin: 10px 0;
        padding: 8px 12px;
        font-style: italic;
    }}
    table {{
        width: 100%;
        border-collapse: collapse;
        margin: 15px 0;
        font-size: 9pt;
    }}
    th, td {{
        border: 1px solid #444;
        padding: 6px;
        text-align: center;
    }}
    th {{
        background-color: #eee;
    }}
    hr {{
        border: 0;
        border-top: 1px solid #ccc;
        margin: 15px 0;
    }}
</style>
</head>
<body>
{"".join(body_html)}
</body>
</html>
"""

    html_path.write_text(full_html, encoding="utf-8")
    print(f"  - HTML intermediate created: {html_path}")

    # Use Edge to print to PDF
    cmd = [
        EDGE_PATH,
        "--headless",
        "--disable-gpu",
        f"--print-to-pdf={pdf_dest}",
        str(html_path),
    ]
    subprocess.run(cmd, check=True)
    print(f"  - PDF generated at: {pdf_dest}")

    shutil.copy(pdf_dest, pdf_root_dest)
    print(f"  - PDF copied to root paper path: {pdf_root_dest}")

    print(f"PDF Size: {pdf_dest.stat().st_size} bytes")


if __name__ == "__main__":
    compile_pdf()
