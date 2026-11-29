"""Render the editable presentation in 16:9 using python-pptx."""

from io import BytesIO
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt

from build_demo import board_png

OUT = Path(__file__).resolve().parent / "gen_cpf_pcb.pptx"
INK = "213238"
MUTED = "4B6063"
PAPER = "F6F7F3"
LINE = "CCD6D2"
BLUE = "235986"
BRICK = "9F432F"
GREEN = "255E4D"
WHITE = "FFFFFF"


def rgb(code):
    return RGBColor.from_string(code)


def text(slide, body, x, y, w, h, size=19, color=INK, bold=False, serif=False):
    frame = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    for i, line in enumerate(body.split("\n")):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.space_after = Pt(7)
        run = p.add_run()
        run.text = line
        run.font.name = "Georgia" if serif else "Aptos"
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = rgb(color)


def panel(slide, x, y, w, h, title, content, accent=GREEN, size=19):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(WHITE)
    shape.line.color.rgb = rgb(LINE)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(.055), Inches(h))
    bar.fill.solid()
    bar.fill.fore_color.rgb = rgb(accent)
    bar.line.fill.background()
    text(slide, title, x + .24, y + .23, w - .48, .48, 20, accent, True)
    text(slide, content, x + .24, y + .86, w - .48, h - .92, size)


def slide(prs, title, subtitle, notes):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(PAPER)
    text(s, title, .75, .51, 11.9, .71, 32, INK, True, True)
    text(s, subtitle, .77, 1.33, 11.8, .53, 16, MUTED)
    text(s, f"GEN + CPF  /  VISÃO COMPUTACIONAL                                        {len(prs.slides):02d}",
         .78, 7.1, 10, .22, 9, MUTED)
    s.notes_slide.notes_text_frame.text = notes
    return s


def build():
    p = Presentation()
    p.slide_width = Inches(13.333)
    p.slide_height = Inches(7.5)
    p.core_properties.author = "Daidson Fonseca Alves"
    p.core_properties.title = "Filtragem de pseudorrótulos em placas de circuito impresso"

    s = slide(p, "Pseudorrótulos na adaptação de domínio", "Daidson Fonseca Alves  ·  Visão Computacional",
              "Apresente a pergunta. O professor aprende na FICS e aplica inferência em imagens do alvo.")
    text(s, "Um filtro inspirado no CPF melhora a detecção de IC na PCB DSLR?", .8, 2.24, 6.3, 1.8, 34, INK, True, True)
    text(s, "FICS-PCB → PCB DSLR\nYOLOv8m · GEN self-labeling", .82, 4.6, 6.6, 1.1, 22, GREEN)
    s.shapes.add_picture(BytesIO(board_png()), Inches(7.28), Inches(2.21), width=Inches(5.12))
    text(s, "Placa esquemática para ilustração", 7.29, 5.55, 5, .3, 13, MUTED)

    s = slide(p, "Separação por placa física", "A partição da DSLR é definida antes do recorte em tiles de 512 px.",
              "Explique que a máscara indica a área da placa. O treinamento no alvo não recebe caixas de IC.")
    panel(s, .78, 2.12, 3.68, 3.5, "Origem · FICS", "TRAIN com 0% ou 24,93% de remoção\nDEV limpo para seleção de checkpoints")
    panel(s, 4.79, 2.12, 3.68, 3.5, "Alvo · TRAIN", "99 placas sorteadas\n97 placas com tiles\n4.927 tiles sem GT de IC")
    panel(s, 8.80, 2.12, 3.68, 3.5, "Alvo · TEST", "66 placas sorteadas\n64 placas com tiles\n3.224 tiles antes da triagem do GT")
    text(s, "A máscara exige pelo menos 50% de área de placa em cada tile.", .8, 6.02, 11.8, .45, 17, MUTED)

    s = slide(p, "O contraste ocorre dentro de cada professor", "Duas condições de supervisão na FICS, dois filtros por condição.",
              "Leia cada linha da esquerda para a direita. Os professores são referências descritivas na avaliação.")
    for i, (rho, teacher, a, b) in enumerate((("0% de remoção", "T0", "S0-Fixo", "S0-CPF"),
                                                ("24,93% de remoção", "T25", "S25-Fixo", "S25-CPF"))):
        y = 2.13 + i * 1.55
        text(s, rho, .80, y + .48, 2.51, .46, 19, INK, True)
        panel(s, 3.12, y, 2.46, 1.31, teacher, "Professor", size=14)
        text(s, "→", 5.75, y + .37, .4, .4, 24, MUTED)
        panel(s, 6.25, y, 2.86, 1.31, a, "Limiar fixo", BLUE, 14)
        panel(s, 9.42, y, 3.03, 1.31, b, "CPF por gravação", BRICK, 14)
    text(s, "Dentro de cada par, o pool, os tiles, os pesos COCO e a receita dos estudantes são iguais.\nOs estudantes treinam com oito classes e somente com pseudorrótulos do alvo.",
         .8, 5.48, 11.6, 1.04, 17, MUTED)

    s = slide(p, "O mesmo pool, dois filtros", "Os filtros recebem os escores após a supressão de caixas sobrepostas.",
              "Abra demo.html depois deste slide. Mostre o escore igual ao limiar e alterne para o cenário com três candidatos.")
    panel(s, .8, 2.12, 5.65, 2.73, "Fixo", "Aceita escore ≥ 0,25 em todos os grupos.\nNo exemplo com 12 candidatos, aceita 11.", BLUE)
    panel(s, 6.79, 2.12, 5.65, 2.73, "CPF por gravação", "Estima o limiar com uma mistura de duas gaussianas.\nNo mesmo exemplo, aceita 6 com escore > 0,66.", BRICK)
    text(s, "Com menos de quatro candidatos, o CPF usa fallback 0,02 com comparação estrita.\nContagens deste slide vêm da demonstração sintética.", .82, 5.2, 11.7, 1, 18, MUTED)

    s = slide(p, "Avaliação de IC na DSLR", "AP50–95 é o desfecho principal. AP50 acompanha a tabela.",
              "Explique que o avaliador trata truncamento antes de aplicar COCOeval. Troque o status somente após a avaliação real e sua verificação.")
    panel(s, .8, 2.07, 5.64, 3.58, "Comparação pareada", "Δ₀ = AP do S0-CPF − AP do S0-Fixo\nΔ₂₅ = AP do S25-CPF − AP do S25-Fixo\nUma semente de treino. Leitura descritiva.")
    panel(s, 6.77, 2.07, 5.64, 3.58, "Estado da avaliação", "Seis checkpoints verificados.\nAvaliador validado com dados sintéticos.\nAP no domínio-alvo pendente.")
    text(s, "A avaliação depende da cobertura dos tiles e da qualidade das anotações de IC.", .82, 6.0, 11.7, .5, 17, MUTED)

    s = slide(p, "Referências do método", "A filtragem deste estudo atua após o NMS, sobre os candidatos do professor.",
              "Encerre retomando a pergunta do primeiro slide. Os números da demonstração descrevem somente retenção em dados sintéticos.")
    panel(s, .8, 2.12, 5.65, 2.86, "GEN", "Silva et al.\nGEN Self-Labeling Object Detector for PCB Recycling Evaluation. IEEE OJCS, 2025.", GREEN)
    panel(s, 6.79, 2.12, 5.65, 2.86, "PWOOD", "Liu et al.\nPartial Weakly-Supervised Oriented Object Detection. CVPR, 2026.", GREEN)
    p.save(OUT)


if __name__ == "__main__":
    build()
