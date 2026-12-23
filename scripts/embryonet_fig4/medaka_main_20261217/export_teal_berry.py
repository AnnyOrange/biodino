"""Export the selected Medaka panel with native PowerPoint and SVG text."""
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

folder = (Path(__file__).resolve().parents[3] /
          'outputs/00_reports/fig4/embryonet/medaka_main_20261217/08_dual_axis_sd')
tag = '02_teal_berry'
base = folder / (tag + '_editable')
deck = Presentation(folder / 'Medaka_boxplots_editable.pptx')
source, = [s for s in deck.slides if s.name == tag]
single = Presentation()
single.slide_width, single.slide_height = deck.slide_width, deck.slide_height
single.core_properties.title = 'Medaka | BioPano-7B and EmbryoNet | Teal and berry'
slide = single.slides.add_slide(single.slide_layouts[6])
slide.name = tag
svg_ns = 'http://www.w3.org/2000/svg'
ET.register_namespace('', svg_ns)
root = ET.parse(folder / (tag + '.svg')).getroot()
assert len(root) == len(source.shapes) == 194
factor = single.slide_width / float(root.attrib['width'])
texts = []
for idx, shape in enumerate(source.shapes):
    slide.shapes._spTree.insert_element_before(deepcopy(shape._element), 'p:extLst')
    if shape.shape_type != MSO_SHAPE_TYPE.TEXT_BOX:
        continue
    assert root[idx].tag == f'{{{svg_ns}}}path'
    texts.append(shape.text)
    para = shape.text_frame.paragraphs[0]
    x, y = [(origin + span/2)/factor for origin, span in
            [(shape.left, shape.width), (shape.top, shape.height)]]
    size = round(para.font.size/factor, 1)
    angle = (shape.rotation + 180) % 360 - 180
    attrs = {'x': '0', 'y': f'{size*0.358:.4f}', 'text-anchor': 'middle',
             'transform': f'translate({x:.4f} {y:.4f}) rotate({angle:g})',
             'font-family': 'Arial, sans-serif', 'font-size': str(size),
             'font-weight': 'bold' if para.font.bold else 'normal',
             'fill': '#' + str(para.font.color.rgb)}
    node = ET.Element(f'{{{svg_ns}}}text', attrs)
    node.text, node.tail = shape.text, '\n'
    root[idx] = node

data = BytesIO()
single.save(data)
with ZipFile(data) as z:
    assert z.testzip() is None and not any(k.startswith('ppt/media/') for k in z.namelist())
    xml = ET.fromstring(z.read('ppt/slides/slide1.xml'))
    assert not xml.findall('.//{*}pic')
    assert len(xml.findall('.//{*}cNvSpPr[@txBox="1"]')) == 34
    assert [t.text for t in xml.findall('.//{*}t')] == texts
check = Presentation(data)
assert len(check.slides) == 1
boxes = [s for s in check.slides[0].shapes if s.shape_type == MSO_SHAPE_TYPE.TEXT_BOX]
assert len(boxes) == len(texts) == 34
assert [s.text for s in boxes] == [t.text for t in root.findall('{*}text')]
for s in boxes:
    s.text_frame.paragraphs[0].runs[0].text += ' test'
trial = BytesIO()
check.save(trial)
assert [s.text for s in Presentation(trial).slides[0].shapes if s.shape_type == MSO_SHAPE_TYPE.TEXT_BOX] == [s + ' test' for s in texts]
base.with_suffix('.pptx').write_bytes(data.getvalue())
ET.ElementTree(root).write(base.with_suffix('.svg'), encoding='utf-8', xml_declaration=True)
print('Validated 34 native text boxes, including edit/save/reopen, and 160 other elements.')
