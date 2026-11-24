"""Monta o video da Parte 3: as cenas (PNG) trocam nos tempos de `cenas.py`
e a gravacao da camera entra no quadro azul do canto superior direito.

Uso:
    python apresentacao/video_parte3/montar_video.py GRAVACAO.mp4 SAIDA.mp4 \
        [--tempos tempos.json] [--ffmpeg caminho/ffmpeg]

`tempos.json` (opcional) sobrescreve o inicio de cada cena, por exemplo
{"01_atributos_antigos": 4.6, "02_template_catmat": 13.2}. O video termina
junto com a gravacao (o audio e o da gravacao).
"""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from cenas import CENAS

AQUI = Path(__file__).resolve().parent
# area interna do quadro da webcam (dentro da borda azul de 4 px)
CAM_X, CAM_Y, CAM_W, CAM_H = 1432, 28, 460, 256


def duracao(ffmpeg, arquivo):
    ffprobe = str(Path(ffmpeg).with_name('ffprobe')) if '/' in ffmpeg else 'ffprobe'
    out = subprocess.run([ffprobe, '-v', 'error', '-show_entries', 'format=duration',
                          '-of', 'csv=p=0', arquivo], capture_output=True, text=True,
                         check=True)
    return float(out.stdout.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('gravacao')
    ap.add_argument('saida')
    ap.add_argument('--tempos')
    ap.add_argument('--ffmpeg', default='ffmpeg')
    a = ap.parse_args()

    tempos = json.loads(Path(a.tempos).read_text()) if a.tempos else {}
    inicios = [(tempos.get(c['id'], c['inicio']), c['id']) for c in CENAS]
    inicios.sort()
    total = duracao(a.ffmpeg, a.gravacao)

    with tempfile.TemporaryDirectory() as tmp:
        lista = Path(tmp) / 'cenas.txt'
        linhas = []
        for i, (ini, cid) in enumerate(inicios):
            fim = inicios[i + 1][0] if i + 1 < len(inicios) else total
            if fim <= ini:
                continue
            linhas.append(f"file '{AQUI / 'cenas' / (cid + '.png')}'")
            linhas.append(f'duration {fim - ini:.3f}')
        linhas.append(linhas[-2])   # o demuxer concat exige repetir o ultimo
        lista.write_text('\n'.join(linhas) + '\n')

        filtro = (
            '[0:v]fps=30,format=yuv420p[fundo];'
            f'[1:v]scale={CAM_W}:{CAM_H}:force_original_aspect_ratio=increase,'
            f'crop={CAM_W}:{CAM_H},setsar=1[cam];'
            f'[fundo][cam]overlay={CAM_X}:{CAM_Y}:shortest=1[v]'
        )
        cmd = [a.ffmpeg, '-y', '-loglevel', 'error',
               '-f', 'concat', '-safe', '0', '-i', str(lista),
               '-i', a.gravacao,
               '-filter_complex', filtro, '-map', '[v]', '-map', '1:a?',
               '-c:v', 'libx264', '-preset', 'medium', '-crf', '23',
               '-c:a', 'aac', '-b:a', '128k', '-movflags', '+faststart',
               '-t', f'{total:.3f}', a.saida]
        subprocess.run(cmd, check=True)
    print('ok', a.saida, f'{total:.1f} s')


if __name__ == '__main__':
    main()
