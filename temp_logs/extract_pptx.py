"""Extract all text (shapes, tables, notes, charts) from a .pptx file."""
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

NS = {
    'a': 'http://schemas.openxmlformats.org/drawingml/2006/main',
    'p': 'http://schemas.openxmlformats.org/presentationml/2006/main',
}

def collect_text(element):
    """Recursively collect a:t text, with paragraph breaks."""
    out = []
    for para in element.iter('{http://schemas.openxmlformats.org/drawingml/2006/main}p'):
        pieces = []
        for node in para.iter():
            if node.tag == '{http://schemas.openxmlformats.org/drawingml/2006/main}t':
                pieces.append(node.text or '')
            elif node.tag == '{http://schemas.openxmlformats.org/drawingml/2006/main}br':
                pieces.append('\n')
        line = ''.join(pieces).strip()
        if line:
            out.append(line)
    return '\n'.join(out)

def slide_index(name):
    import re
    m = re.search(r'slide(\d+)\.xml$', name)
    return int(m.group(1)) if m else 0

def main(path):
    z = zipfile.ZipFile(path)
    names = z.namelist()
    slides = sorted([n for n in names if n.startswith('ppt/slides/slide') and n.endswith('.xml')], key=slide_index)
    notes = {n: f for n, f in []}
    note_files = {slide_index(n): n for n in names if n.startswith('ppt/notesSlides/notesSlide') and n.endswith('.xml')}
    print(f'FILE: {path}')
    print(f'TOTAL SLIDES: {len(slides)}')
    print('=' * 80)
    for sn in slides:
        idx = slide_index(sn)
        root = ET.fromstring(z.read(sn))
        print(f'\n########## SLIDE {idx} ##########')
        # Walk shapes in document order
        sp_tree = root.find('.//p:cSld/p:spTree', NS)
        if sp_tree is None:
            continue
        for shape in sp_tree:
            tag = shape.tag.split('}')[-1]
            if tag == 'sp':
                txt = collect_text(shape)
                if txt:
                    # skip placeholder-only noise? keep all
                    print(f'--- [sp] ---')
                    print(txt)
            elif tag == 'graphicFrame':
                # tables or charts
                tbl = shape.find('.//a:tbl', NS)
                if tbl is not None:
                    print('--- [TABLE] ---')
                    for tr in tbl.findall('a:tr', NS):
                        cells = []
                        for tc in tr.findall('a:tc', NS):
                            cells.append(collect_text(tc).replace('\n', ' / '))
                        print(' | '.join(cells))
                else:
                    # chart reference
                    ch = shape.find('.//c:chart', NS) if False else None
                    txt = collect_text(shape)
                    if txt:
                        print('--- [graphicFrame] ---')
                        print(txt)
            elif tag == 'pic':
                pass
        # notes
        nf = note_files.get(idx)
        if nf:
            nroot = ET.fromstring(z.read(nf))
            # only the body placeholder text, skip slide number
            ntext = []
            for sp in nroot.iter('{http://schemas.openxmlformats.org/presentationml/2006/main}sp'):
                ph = sp.find('.//p:ph', NS)
                is_body = False
                if ph is not None and ph.get('type') in ('body', None):
                    is_body = True
                if is_body:
                    t = collect_text(sp)
                    if t.strip():
                        ntext.append(t)
            if ntext:
                print('--- [NOTES] ---')
                print('\n'.join(ntext))

if __name__ == '__main__':
    main(sys.argv[1])
