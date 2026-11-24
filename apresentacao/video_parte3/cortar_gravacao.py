"""Corta a gravacao bruta da Parte 3 para caber em 2 minutos.

1. Remove trechos de fala que so repetem o que a tela ja mostra
   ("como voce pode ver", etc.; lista CORTES, em segundos da gravacao bruta).
2. Encurta as pausas entre frases para PAUSA segundos.
3. Acelera levemente (VELOCIDADE), mantendo o tom da voz (atempo).

Gera o video cortado e um tempos.json com o inicio de cada cena no tempo
final, pronto para o montar_video.py.

Uso:
    python cortar_gravacao.py BRUTO.mp4 TRANSCRICAO.json CORTADO.mp4 tempos.json \
        [--ffmpeg caminho/ffmpeg]

TRANSCRICAO.json: lista de segmentos do faster-whisper com
`words = [[inicio, fim, palavra], ...]`.
"""
import argparse
import json
import subprocess
from pathlib import Path

# Trechos removidos (inicio, fim) na gravacao bruta
CORTES = [
    (32.82, 33.70),    # "como voce pode ver,"
    (62.20, 65.25),    # "E passando aqui para o Run Experiment,"
    (73.85, 75.70),    # "Passando para os atributos,"
    (87.10, 89.70),    # "Agora, na funcao de Generate Alerts,"
    (92.50, 93.70),    # "como voce pode ver aqui,"
    (123.10, 127.70),  # "Depois disso, nesse grafico SHAP aqui, pode ver que"
    (141.15, 143.00),  # "aqui eu vou mostrar os testes,"
    (151.55, 999.0),   # fim da gravacao depois de "Agradeco aqui pelo tempo"
]

# Primeira palavra de cada cena (segundos na gravacao bruta)
ANCORAS = {
    '00_titulo': 0.0,
    '01_atributos_antigos': 4.70,
    '02_template_catmat': 14.60,
    '03_atributos_novos': 30.60,
    '04_sem_vazamento': 47.00,
    '05_objetivo_l1': 65.30,
    '06_resultado': 75.78,
    '07_razao': 89.76,
    '08_severidade': 101.70,
    '09_shap_codigo': 109.90,
    '10_shap_antes_depois': 127.76,
    '11_testes': 140.52,
}

PAUSA = 0.30        # pausa maxima mantida entre palavras (s)
FOLGA = 0.08        # margem antes/depois de cada palavra (s)
VELOCIDADE = 1.10
ANTECIPAR = 0.25    # a cena troca um pouco antes da fala (s, tempo final)


def intervalos(palavras, total):
    """Trechos mantidos: palavras fora dos CORTES, com pausas encurtadas."""
    def cortada(a, b):
        meio = (a + b) / 2
        return any(c0 <= meio <= c1 for c0, c1 in CORTES)

    manter = [(max(0.0, a - FOLGA), min(total, b + FOLGA))
              for a, b, _ in palavras if not cortada(a, b)]
    juntos = []
    for a, b in manter:
        if juntos and a - juntos[-1][1] <= PAUSA:
            juntos[-1][1] = max(juntos[-1][1], b)
        elif juntos and a - juntos[-1][1] > PAUSA and not any(
                juntos[-1][1] <= c0 and c1 <= a for c0, c1 in CORTES):
            # pausa natural longa: mantem PAUSA segundos dela
            juntos[-1][1] += PAUSA / 2
            juntos.append([a - PAUSA / 2, b])
        else:
            juntos.append([a, b])
    return [(round(a, 3), round(b, 3)) for a, b in juntos]


def tempo_final(t, trechos):
    acc = 0.0
    for a, b in trechos:
        if t < a:
            return acc / VELOCIDADE
        if t <= b:
            return (acc + t - a) / VELOCIDADE
        acc += b - a
    return acc / VELOCIDADE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bruto')
    ap.add_argument('transcricao')
    ap.add_argument('saida')
    ap.add_argument('tempos')
    ap.add_argument('--ffmpeg', default='ffmpeg')
    a = ap.parse_args()

    segs = json.loads(Path(a.transcricao).read_text())
    palavras = [w for s in segs for w in s['words']]
    total = segs[-1]['end'] + 1.0
    trechos = intervalos(palavras, total)
    # o primeiro trecho comeca no zero (sem cortar o inicio da fala)
    trechos[0] = (0.0, trechos[0][1])

    partes, rotulos = [], []
    for i, (t0, t1) in enumerate(trechos):
        d = t1 - t0
        partes.append(f'[0:v]trim={t0}:{t1},setpts=PTS-STARTPTS[v{i}];'
                      f'[0:a]atrim={t0}:{t1},asetpts=PTS-STARTPTS,'
                      f'afade=t=in:d=0.02,afade=t=out:st={max(0, d - 0.02):.3f}:d=0.02[a{i}];')
        rotulos.append(f'[v{i}][a{i}]')
    filtro = (''.join(partes) + ''.join(rotulos)
              + f'concat=n={len(trechos)}:v=1:a=1[vc][ac];'
              + f'[vc]setpts=PTS/{VELOCIDADE},fps=30[v];[ac]atempo={VELOCIDADE}[a]')
    subprocess.run([a.ffmpeg, '-y', '-loglevel', 'error', '-i', a.bruto,
                    '-filter_complex', filtro, '-map', '[v]', '-map', '[a]',
                    '-c:v', 'libx264', '-preset', 'medium', '-crf', '17',
                    '-c:a', 'aac', '-b:a', '192k', a.saida], check=True)

    tempos = {k: round(max(0.0, tempo_final(t, trechos) - (ANTECIPAR if t else 0)), 2)
              for k, t in ANCORAS.items()}
    Path(a.tempos).write_text(json.dumps(tempos, indent=2))
    dur = sum(b - a_ for a_, b in trechos) / VELOCIDADE
    print(f'{len(trechos)} trechos, duracao final ~{dur:.1f} s')
    print(json.dumps(tempos, indent=2))


if __name__ == '__main__':
    main()
