"""Render verified manuscript material. Run the PDF artifact marker before this tool."""
import argparse
import hashlib
import json
from html import escape
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--material', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    source = Path(args.material).resolve()
    material = json.loads(source.read_text())
    evidence = source.parent.parent
    audit_path = evidence / 'audit.json'
    audit = json.loads(audit_path.read_text())
    if not audit.get('all_complete') or audit['completed'] != 1800 or audit['unique_questions'] != 600:
        raise ValueError('A completed strict audit is required to create the PDF')
    for path, expected in [(audit_path, material['audit_sha256']),
                           (evidence / 'final_records.jsonl', material['records_sha256'])]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Evidence changed after the material was generated')
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT, TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether
    pdfmetrics.registerFont(UnicodeCIDFont('STSong-Light'))
    font = 'STSong-Light'
    teal = colors.HexColor('#155E63')
    ink = colors.HexColor('#1F2937')
    muted = colors.HexColor('#526171')
    styles = {
        'title': ParagraphStyle('title', fontName=font, fontSize=23, leading=30, textColor=teal, spaceAfter=10),
        'subtitle': ParagraphStyle('subtitle', fontName=font, fontSize=10.5, leading=16, textColor=muted, spaceAfter=14),
        'heading': ParagraphStyle('heading', fontName=font, fontSize=14, leading=19, textColor=teal, spaceBefore=13, spaceAfter=9, keepWithNext=True),
        'body': ParagraphStyle('body', fontName=font, fontSize=10.5, leading=16, textColor=ink, spaceAfter=9),
        'small': ParagraphStyle('small', fontName=font, fontSize=8.5, leading=13, textColor=muted, spaceAfter=7),
        'cell': ParagraphStyle('cell', fontName='Helvetica', fontSize=8, leading=11, alignment=TA_CENTER),
        'headcell': ParagraphStyle('headcell', fontName='Helvetica-Bold', fontSize=7.7, leading=10, textColor=colors.white, alignment=TA_CENTER),
    }
    destination = Path(args.output).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(str(destination), pagesize=A4, leftMargin=38, rightMargin=38,
                                 topMargin=42, bottomMargin=40, title='DARI 三个新增 baseline 填稿材料',
                                 author='DARI experiment evidence')
    story = [Paragraph('三个新增 baseline：最终填稿材料', styles['title']),
             Paragraph('PHP / LLM-Debate / MasRouter  |  同一组 600 道题，1,800 条方法-题目记录', styles['subtitle'])]

    def paragraph(text, style='body'):
        return Paragraph(escape(text), styles[style])

    def table(title, header, data, second=False):
        story.append(Paragraph(title, styles['heading']))
        if second:
            names = ['Method', 'Avg.<br/>Score', 'InTok', 'OutTok', 'TotalTok', 'Calls',
                     'Avg. E2E<br/>(s)', 'p50 Call<br/>Lat. (s)', 'p95 Call<br/>Lat. (s)']
            widths = [78] + [(A4[0] - 76 - 78) / 8] * 8
        else:
            names = ['Method', 'MMLU', 'MMLU-Pro', 'GSM8K', 'MATH-500', 'HotpotQA', 'HumanEval+', 'Avg.']
            widths = [78] + [(A4[0] - 76 - 78) / 7] * 7
        values = [[Paragraph(name, styles['headcell']) for name in names]]
        values.extend([[Paragraph(escape(str(cell)), styles['cell']) for cell in row] for row in data])
        output = Table(values, colWidths=widths, repeatRows=1, hAlign='LEFT')
        output.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), teal), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('TOPPADDING', (0, 0), (-1, -1), 8), ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('LEFTPADDING', (0, 0), (-1, -1), 3), ('RIGHTPADDING', (0, 0), (-1, -1), 3),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor('#EFF6F6'), colors.white]),
            ('LINEBELOW', (0, 0), (-1, 0), 0.5, teal),
            ('LINEBELOW', (0, -1), (-1, -1), 0.5, colors.HexColor('#B8CED0')),
        ]))
        story.append(output)
        story.append(Spacer(1, 4))

    table('Table 1：六个 benchmark 分数（%）', material['table1_header'], material['table1_rows'])
    table('Table 2：推理效率（token / calls / seconds）', material['table2_header'], material['table2_rows'], second=True)
    for index, section in enumerate(material['sections']):
        if index == 1:
            story.append(PageBreak())
        story.append(paragraph(section['title'], 'heading'))
        story.extend(paragraph(text) for text in section['paragraphs'])
    story.append(paragraph('官方来源与审计证据', 'heading'))
    for label, url in material['official_sources']:
        story.append(Paragraph(f'<link href="{escape(url)}" color="#155E63">{escape(label)} 官方实现</link>', styles['body']))
    story.append(paragraph('生成时间（UTC）：' + material['generated_at_utc'], 'small'))
    story.append(paragraph('完整 audit.json 与 final_records.jsonl 的 SHA-256 校验值已随材料保存；逐条原始记录、调用 trace、训练与恢复记录另附。', 'small'))

    def decorate(canvas, doc):
        canvas.saveState()
        canvas.setFont(font, 8)
        canvas.setFillColor(muted)
        canvas.drawString(38, 21, 'DARI | 三个新增 baseline | 已审计实验材料')
        canvas.drawRightString(A4[0] - 38, 21, f'第 {doc.page} 页')
        canvas.restoreState()
    document.build(story, onFirstPage=decorate, onLaterPages=decorate)
    print(str(destination))


if __name__ == '__main__':
    main()
