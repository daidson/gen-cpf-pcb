"""Build a single offline HTML file from explicitly synthetic candidate scores."""

import base64
import io
from pathlib import Path

from PIL import Image, ImageDraw

from gen_cpf_pcb.cpf_rule import CpfConfig, REFERENCE_EQUIVALENT, SklearnGmm, decide_group, fixed_accepts

ROOT = Path(__file__).resolve().parent
SCORES = (
    (0.12, 0.25, 0.32, 0.45, 0.51, 0.66, 0.72, 0.76, 0.79, 0.82, 0.89, 0.96),
    (0.015, 0.02, 0.29),
)
POSITIONS = ((12, 16), (43, 15), (74, 16), (22, 34), (54, 34), (78, 37),
             (12, 54), (42, 54), (69, 54), (23, 75), (52, 74), (79, 76))


def board_png():
    """Draw an original schematic board with known component positions."""
    board = Image.new("RGB", (840, 525), "#173e34")
    draw = ImageDraw.Draw(board)
    for x, y in POSITIONS:
        px, py = x * 8.4, y * 5.25
        for offset in range(9, 53, 8):
            u = px + offset
            draw.line((u, py - 18, u + 4, py + 11), fill="#bda67a", width=3)
            draw.line((u, py + 43, u - 5, py + 59), fill="#bda67a", width=3)
        draw.rounded_rectangle((px, py, px + 66, py + 45), radius=5, fill="#1d292a", outline="#778885", width=2)
        draw.ellipse((px + 8, py + 8, px + 14, py + 14), fill="#c1cbc8")
    for x, y in ((31, 31), (807, 31), (31, 494), (807, 494)):
        draw.ellipse((x - 12, y - 12, x + 12, y + 12), fill="#bda67a")
        draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill="#162b25")
    frame = io.BytesIO()
    board.save(frame, format="PNG")
    return frame.getvalue()


def number(value):
    return f"{value:.3f}".rstrip("0").replace(".", ",")


def policy_panel(label, threshold, active, scores, board_uri, color, reason=""):
    overlays = []
    items = []
    for i, (score, accept) in enumerate(zip(scores, active), 1):
        x, y = POSITIONS[i - 1]
        items.append(f'<li class="{"yes" if accept else ""}"><b>{i:02d}</b> {number(score)}'
                     f'<span aria-label="{"aceito" if accept else "rejeitado"}">{"✓" if accept else "×"}</span></li>')
        if accept:
            overlays.append(f'<span class="box" style="left:{x - 1}%;top:{y - 2}%"><b>{i:02d}</b></span>')
    return f'''<article class="{color}">
      <header><h2>{label}</h2><strong>{sum(bool(x) for x in active)}/{len(scores)} caixas</strong></header>
      <p>{threshold}{reason}</p>
      <div class="board"><img src="{board_uri}" alt="Esquema de placa com componentes">
      {''.join(overlays)}</div>
      <ul aria-label="Candidatos e decisões">{''.join(items)}</ul>
    </article>'''


def build():
    cfg = CpfConfig.from_dict(dict(REFERENCE_EQUIVALENT, grouping="recording"))
    backend = SklearnGmm(cfg.gmm)
    board_uri = "data:image/png;base64," + base64.b64encode(board_png()).decode("ascii")
    sections = []
    for i, scores in enumerate(SCORES, 1):
        decision = decide_group(str(i), scores, cfg, backend)
        fixed = policy_panel("Fixo", "Escore ≥ 0,25", [fixed_accepts(s) for s in scores], scores, board_uri, "fixed")
        reason = " · fallback por menos de 4 candidatos" if decision.status == "fallback" else " · mistura gaussiana por gravação"
        cpf = policy_panel("CPF", f"Escore > {number(decision.threshold)}", decision.accepted,
                           scores, board_uri, "cpf", reason)
        heading = "Gravação com 12 candidatos" if i == 1 else "Gravação com 3 candidatos"
        sections.append(f'<section id="case{i}"><h2 class="case-title">{heading}</h2><div class="pair">{fixed}{cpf}</div></section>')
    return TEMPLATE.replace("<!-- PANELS -->", "".join(sections))


TEMPLATE = """<!doctype html>
<html lang="pt-BR"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>GEN + CPF | Demonstração</title>
<style>
:root{--paper:#f4f5f0;--ink:#192529;--line:#cad2ce;--fixed:#235986;--cpf:#9f432f}
*{box-sizing:border-box}
body{background:var(--paper);color:var(--ink);font:16px/1.5 system-ui,sans-serif;margin:0}
main{width:min(1080px,94%);margin:36px auto 52px}
h1{font-family:Georgia,serif;font-size:clamp(30px,5vw,53px);line-height:1.08;margin:10px 0}
h2,p{margin:0} .intro{max-width:670px;margin:14px 0 20px}
fieldset{margin:0;padding:0;border:0} legend{font-weight:700;margin-bottom:8px}
fieldset>label{display:inline-block;padding:5px 16px 5px 3px;cursor:pointer}
fieldset>input{accent-color:#314e46}
section{display:none} #regular:checked~#case1,#sparse:checked~#case2{display:block}
.case-title{font-size:16px;margin:16px 0 7px}
.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}
article{background:#fff;padding:17px;border:1px solid var(--line);border-top:4px solid var(--tone)}
.fixed{--tone:var(--fixed)}.cpf{--tone:var(--cpf)}
article header{display:flex;align-items:center;justify-content:space-between;gap:8px}
article h2,article strong{color:var(--tone)}article p{margin:2px 0 13px;font-size:14px}
.board{position:relative}.board img{width:100%;height:auto;display:block}
.box{position:absolute;width:10%;height:12.6%;border:2px solid #fff;box-shadow:0 0 0 2px var(--tone)}
.box b{background:var(--tone);color:white;font-size:11px;padding:0 3px;position:absolute;bottom:100%;left:-2px}
ul{display:grid;grid-template-columns:repeat(3,1fr);list-style:none;gap:5px;padding:0;margin:14px 0 0}
li{padding:2px 6px;background:#f0f2ef;font-variant-numeric:tabular-nums;font-size:14px}
li b{padding-right:3px} li span{float:right} li.yes{color:var(--tone);font-weight:700}
footer{margin-top:16px;font-size:14px;max-width:720px} :focus-visible{outline:3px solid #1d5949;outline-offset:3px}
@media(max-width:650px){.pair{grid-template-columns:1fr} main{margin-top:20px}}
</style></head>
<body><main>
<h1>O mesmo pool, dois filtros</h1>
<p class="intro">Demonstração GEN + CPF com placa esquemática e escores sintéticos. Os dois braços recebem os mesmos candidatos, já na etapa pós-NMS.</p>
<fieldset><legend>Tamanho do grupo por gravação</legend>
<input type="radio" name="scenario" value="regular" id="regular" checked><label for="regular">12 candidatos</label>
<input type="radio" name="scenario" value="sparse" id="sparse"><label for="sparse">3 candidatos</label>
<!-- PANELS -->
</fieldset>
<footer>✓ caixa aceita · × caixa rejeitada. Os estados foram calculados pela implementação do projeto. A contagem de caixas descreve retenção. A qualidade das detecções é medida no TEST.</footer>
</main></body></html>
"""

if __name__ == "__main__":
    (ROOT / "demo.html").write_text(build(), encoding="utf-8")
