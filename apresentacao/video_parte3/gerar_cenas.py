"""Gera as cenas (PNG 1920x1080) da Parte 3 do video de codigo, no mesmo
estilo da edicao da Parte 2: painel grande a esquerda (codigo, figura ou
terminal), webcam no canto superior direito e um cartao com titulo abaixo.

Uso (da raiz do repositorio):
    python apresentacao/video_parte3/gerar_cenas.py

Precisa de Pillow e Pygments. As cenas saem em apresentacao/video_parte3/cenas/.
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pygments import lex
from pygments.lexers import PythonLexer, MarkdownLexer
from pygments.styles import get_style_by_name

from cenas import CENAS, PARTE, NOME

RAIZ = Path(__file__).resolve().parents[2]
SAIDA = Path(__file__).resolve().parent / 'cenas'

W, H = 1920, 1080
FUNDO = (22, 26, 33)
PAINEL = (39, 40, 34)            # fundo do tema monokai
DESTAQUE = (73, 72, 40)          # faixa amarelada das linhas em foco
CARTAO = (33, 38, 48)
AZUL = (90, 169, 230)
CINZA = (150, 156, 166)
BRANCO = (240, 240, 240)
NUM_LINHA = (117, 113, 94)

# Caixas (x0, y0, x1, y1)
BOX_PAINEL = (24, 24, 1404, 1056)
BOX_WEBCAM = (1428, 24, 1896, 287)      # 468x263, proporcao 16:9
BOX_CARTAO = (1428, 311, 1896, 1056)


def _fonte_ttf(nome):
    import matplotlib
    return str(Path(matplotlib.get_data_path()) / 'fonts' / 'ttf' / nome)


def fonte(tamanho, negrito=False, mono=False):
    if mono:
        return ImageFont.truetype(_fonte_ttf('DejaVuSansMono-Bold.ttf' if negrito
                                             else 'DejaVuSansMono.ttf'), tamanho)
    noto = Path('/usr/share/fonts/google-noto-vf/NotoSans[wght].ttf')
    if noto.exists():
        f = ImageFont.truetype(str(noto), tamanho)
        try:
            f.set_variation_by_name('Bold' if negrito else 'Regular')
        except Exception:
            pass
        return f
    return ImageFont.truetype(_fonte_ttf('DejaVuSans-Bold.ttf' if negrito
                                         else 'DejaVuSans.ttf'), tamanho)


def quebrar(draw, texto, f, largura):
    linhas, atual = [], ''
    for palavra in texto.split():
        teste = (atual + ' ' + palavra).strip()
        if draw.textlength(teste, font=f) <= largura:
            atual = teste
        else:
            linhas.append(atual)
            atual = palavra
    if atual:
        linhas.append(atual)
    return linhas


def base(titulo, subtitulo):
    img = Image.new('RGB', (W, H), FUNDO)
    d = ImageDraw.Draw(img)
    # webcam (o video da camera e sobreposto aqui na montagem)
    d.rounded_rectangle(BOX_WEBCAM, radius=10, fill=(12, 14, 18), outline=AZUL, width=4)
    # cartao
    d.rounded_rectangle(BOX_CARTAO, radius=12, fill=CARTAO)
    x, y = BOX_CARTAO[0] + 26, BOX_CARTAO[1] + 28
    larg = BOX_CARTAO[2] - BOX_CARTAO[0] - 52
    d.text((x, y), f'PARTE {PARTE} · {NOME.upper()}', font=fonte(19, True), fill=AZUL)
    y += 44
    ft = fonte(36, True)
    for ln in quebrar(d, titulo, ft, larg):
        d.text((x, y), ln, font=ft, fill=BRANCO)
        y += 48
    y += 14
    fs = fonte(24)
    for ln in quebrar(d, subtitulo, fs, larg):
        d.text((x, y), ln, font=fs, fill=CINZA)
        y += 34
    return img, d


def cor_token(estilo, ttype):
    while ttype not in estilo.styles or not estilo.style_for_token(ttype)['color']:
        if ttype.parent is None:
            return BRANCO
        ttype = ttype.parent
    c = estilo.style_for_token(ttype)['color']
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def painel_codigo(img, d, arquivo, ini, fim, destaque):
    d.rounded_rectangle(BOX_PAINEL, radius=12, fill=PAINEL)
    x0, y0, x1, _ = BOX_PAINEL
    d.text((x0 + 26, y0 + 20), arquivo, font=fonte(24, True), fill=AZUL)
    linhas = (RAIZ / arquivo).read_text(encoding='utf-8').splitlines()
    fm, fmb = fonte(25, mono=True), fonte(25, True, mono=True)
    alt = 34
    cw = d.textlength('M', font=fm)
    xnum, xcod = x0 + 26, x0 + 26 + cw * 5
    max_chars = int((x1 - 24 - xcod) / cw)
    estilo = get_style_by_name('monokai')
    lexer = MarkdownLexer() if arquivo.endswith('.md') else PythonLexer()
    y = y0 + 78
    for n in range(ini, fim + 1):
        txt = linhas[n - 1].replace('\t', '    ') if n <= len(linhas) else ''
        if any(a <= n <= b for a, b in destaque):
            d.rectangle((x0 + 8, y - 3, x1 - 8, y + alt - 3), fill=DESTAQUE)
        d.text((xnum, y), f'{n:>4}', font=fm, fill=NUM_LINHA)
        cortado = len(txt) > max_chars
        if cortado:
            txt = txt[:max_chars - 3]
        x = xcod
        for ttype, valor in lex(txt, lexer):
            valor = valor.rstrip('\n')
            if not valor:
                continue
            st = estilo.style_for_token(ttype)
            d.text((x, y), valor, font=fmb if st['bold'] else fm,
                   fill=cor_token(estilo, ttype))
            x += d.textlength(valor, font=fm)
        if cortado:
            d.text((x, y), '...', font=fm, fill=NUM_LINHA)
        y += alt


def colar_figura(img, caminho, caixa, fundo=(255, 255, 255)):
    d = ImageDraw.Draw(img)
    d.rounded_rectangle(caixa, radius=12, fill=fundo)
    fig = Image.open(RAIZ / caminho).convert('RGB')
    x0, y0, x1, y1 = caixa
    m = 24
    esc = min((x1 - x0 - 2 * m) / fig.width, (y1 - y0 - 2 * m) / fig.height)
    fig = fig.resize((int(fig.width * esc), int(fig.height * esc)), Image.LANCZOS)
    img.paste(fig, (x0 + (x1 - x0 - fig.width) // 2, y0 + (y1 - y0 - fig.height) // 2))


def painel_figura(img, d, arquivo, legenda=None):
    x0, y0, x1, y1 = BOX_PAINEL
    if legenda:
        d.text((x0 + 4, y0 + 6), legenda, font=fonte(24, True), fill=AZUL)
        y0 += 50
    colar_figura(img, arquivo, (x0, y0, x1, y1))


def painel_duas_figuras(img, d, esq, dir_, rot_esq, rot_dir):
    x0, y0, x1, y1 = BOX_PAINEL
    meio = (x0 + x1) // 2
    f = fonte(30, True)
    d.text((x0 + 10, y0 + 6), rot_esq, font=f, fill=(255, 120, 100))
    d.text((meio + 18, y0 + 6), rot_dir, font=f, fill=(110, 210, 140))
    colar_figura(img, esq, (x0, y0 + 56, meio - 8, y1))
    colar_figura(img, dir_, (meio + 8, y0 + 56, x1, y1))


def painel_terminal(img, d, linhas):
    d.rounded_rectangle(BOX_PAINEL, radius=12, fill=(14, 16, 20))
    x0, y0, _, _ = BOX_PAINEL
    d.text((x0 + 26, y0 + 20), 'Terminal', font=fonte(24, True), fill=AZUL)
    fm = fonte(27, mono=True)
    y = y0 + 90
    for txt, cor in linhas:
        d.text((x0 + 30, y), txt, font=fm, fill=cor)
        y += 40


def painel_titulo(img, d, titulo, sub):
    x, y = 90, 380
    d.text((x, y), f'Parte {PARTE}', font=fonte(54, True), fill=AZUL)
    y += 84
    for ln in titulo:
        d.text((x, y), ln, font=fonte(76, True), fill=BRANCO)
        y += 96
    d.text((x, y + 16), sub, font=fonte(38), fill=(200, 204, 210))


def gerar():
    SAIDA.mkdir(parents=True, exist_ok=True)
    for c in CENAS:
        img, d = base(c['titulo'], c['subtitulo'])
        t = c['tipo']
        if t == 'titulo':
            painel_titulo(img, d, c['linhas'], NOME)
        elif t == 'codigo':
            painel_codigo(img, d, c['arquivo'], c['ini'], c['fim'], c['destaque'])
        elif t == 'figura':
            painel_figura(img, d, c['arquivo'], c.get('legenda'))
        elif t == 'duas':
            painel_duas_figuras(img, d, *c['arquivos'], *c['rotulos'])
        elif t == 'terminal':
            painel_terminal(img, d, c['linhas'])
        destino = SAIDA / f"{c['id']}.png"
        img.save(destino)
        print('ok', destino.relative_to(RAIZ))


if __name__ == '__main__':
    gerar()
