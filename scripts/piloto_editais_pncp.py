"""
Uso: python -m scripts.piloto_editais_pncp [--n 30] [--seed 42]  (a partir da raiz do projeto)

Piloto de viabilidade da validacao automatica de alertas com os editais do PNCP.

Pergunta: para os itens de preco implausivel da triagem
(reports/triagem_anomalias.csv), da para (1) listar e baixar os documentos da
contratacao no PNCP, (2) extrair o texto deles e (3) localizar o proprio item e
o preco registrado no texto? Cada "nao" mede onde o caminho automatico trava.

O que o script faz, para uma amostra de contratacoes:
  1. lista os documentos (GET /v1/orgaos/{cnpj}/compras/{ano}/{seq}/arquivos);
  2. baixa os mais relevantes (edital, termo de referencia...) para
     data/raw/pncp_documentos/ (ignorado pelo git; rodar de novo reaproveita);
  3. extrai o texto (PDF, DOCX, ZIP com PDFs; PDF escaneado fica sem texto);
  4. para cada item da triagem, procura no texto o trecho que mais se parece
     com a descricao do item e confere se o valor ESTIMADO registrado (unitario
     ou total) aparece perto. O edital e anterior a disputa, entao nao traz o
     preco pago; o valor pago so e anotado como informacao.

Saidas (em reports/):
  piloto_editais_contratacoes.csv   uma linha por contratacao
  piloto_editais_itens.csv          uma linha por item, com o trecho achado
  piloto_editais_resumo.md          contagens e itens para conferir a mao

As regras de localizacao sao heuristicas de piloto: servem para medir a
viabilidade, nao para decidir se um item e sobrepreco. Por isso o CSV de itens
traz o trecho achado e o link do PNCP, para conferencia humana.

Sao poucas chamadas (cerca de 5 por contratacao) com pausa entre elas; nao ha
paralelismo de proposito.
"""
from __future__ import annotations

import argparse
import csv
import html
import io
import json
import logging
import random
import re
import sys
import time
import unicodedata
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote_plus, urlparse

# Permite executar tanto como `python -m scripts.piloto_editais_pncp` quanto
# `python scripts/piloto_editais_pncp.py`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests

from config import (
    DEFAULT_TIMEOUT_SECONDS,
    MAX_RETRIES,
    PNCP_DOCS_API_BASE_URL,
    RAW_PNCP_DOCS_DIR,
    RETRY_BACKOFF_SECONDS,
    ROOT_DIR,
)
from src.sources._http import RETRYABLE_STATUS

logging.getLogger("pypdf").setLevel(logging.ERROR)

TRIAGEM = ROOT_DIR / "reports" / "triagem_anomalias.csv"
SAIDA_DIR = ROOT_DIR / "reports"
USER_AGENT = "pesquisa-academica-USP (piloto de leitura de editais do PNCP)"
HOST_PERMITIDO = "pncp.gov.br"

# Ordem de interesse dos tipos de documento (o primeiro que casar define o rank).
PRIORIDADE_TIPOS = ["edital", "termo de referencia", "projeto basico",
                    "aviso de contratacao", "anexo", "estudo tecnico"]

# Palavras que aparecem em quase toda descricao CATMAT e nao ajudam a achar o item.
STOP = {
    "material", "tipo", "para", "com", "sem", "uso", "aplicacao", "largura", "altura",
    "comprimento", "tamanho", "capacidade", "formato", "caracteristicas", "adicionais",
    "unidade", "medida", "quantidade", "modelo", "acabamento", "finalidade", "outros",
    "outras", "conforme", "atributos", "descricao", "item", "cada", "como", "mais",
}

LIMIAR_DESC = 0.6        # fracao das palavras da descricao dentro de uma janela
JANELA_CHARS = 500       # tamanho da janela onde as palavras precisam aparecer juntas
MARGEM_PRECO = 900       # distancia maxima entre o trecho achado e o preco
MIN_CHARS_POR_PAGINA = 100

# Termos que indicam como o edital agrupa ou embala o item (pistas de lote/unidade).
TERMOS_EMBALAGEM = ("lote", "grupo", "kit", "conjunto", "caixa", "pacote", "milheiro",
                    "cento", "resma", "fardo", "duzia")

ROTULOS_SITUACAO = {
    "sem_documento": "Compra sem documento listado no PNCP",
    "sem_texto_extraivel": "Documentos baixados, sem texto extraível (escaneado ou formato sem leitor)",
    "item_nao_localizado": "Item não localizado (todos os documentos da compra foram lidos)",
    "item_nao_localizado_docs_ilegiveis": "Item não localizado, mas há documentos ilegíveis "
                                          "(escaneado, formato antigo ou fora do limite)",
    "item_localizado_sem_valor_estimado_proximo": "Item localizado, valor estimado não aparece perto",
    "item_e_valor_estimado_localizados": "Item e valor estimado localizados",
}


class ErroPncp(Exception):
    """Falha esperada ao falar com o PNCP (HTTP 4xx, arquivo grande, conexao)."""


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

def _get(sessao: requests.Session, url: str, *, stream: bool = False, pausa: float = 1.0):
    """GET com retry/backoff so para erro transitorio (429/5xx, conexao, timeout).

    Diferente de src/sources/_http.py, um 4xx (ex.: 404) volta na hora, sem
    esperar as 5 tentativas: para o piloto, "esta compra nao tem documentos" e
    uma resposta, nao uma falha a insistir.
    """
    ultimo: Exception | None = None
    for tentativa in range(MAX_RETRIES):
        try:
            resp = sessao.get(url, timeout=(15, DEFAULT_TIMEOUT_SECONDS * 2), stream=stream)
            if resp.status_code in RETRYABLE_STATUS:
                resp.close()
                raise requests.HTTPError(f"HTTP {resp.status_code}")
            if resp.status_code >= 400:
                resp.close()
                raise ErroPncp(f"HTTP {resp.status_code}")
            time.sleep(pausa)
            return resp
        except ErroPncp:
            raise
        except (requests.HTTPError, requests.ConnectionError, requests.Timeout) as exc:
            ultimo = exc
            if tentativa < MAX_RETRIES - 1:
                time.sleep(RETRY_BACKOFF_SECONDS * (2 ** tentativa))
    raise ErroPncp(f"falhou apos {MAX_RETRIES} tentativas ({type(ultimo).__name__})")


def listar_documentos(sessao, cnpj: str, ano: int, seq: int, pausa: float) -> list[dict]:
    url = f"{PNCP_DOCS_API_BASE_URL}/v1/orgaos/{cnpj}/compras/{ano}/{seq}/arquivos"
    dados = _get(sessao, url, pausa=pausa).json()
    return dados if isinstance(dados, list) else []


def nome_seguro(cabecalho: str | None, doc: dict) -> str:
    """Nome de arquivo local: sem caminho, sem caracteres estranhos, ate 80 chars."""
    nome = ""
    if cabecalho:
        m = re.search(r"""filename\*?=(?:UTF-8'')?"?([^";]+)"?""", cabecalho, flags=re.I)
        if m:
            nome = unquote_plus(m.group(1))
    nome = nome or doc.get("titulo") or "documento"
    nome = Path(nome.replace("\\", "/")).name
    nome = re.sub(r"[^A-Za-z0-9._ -]", "_", nome).strip(" .")
    return (nome or "documento")[:80]


def baixar(sessao, doc: dict, pasta: Path, max_bytes: int, pausa: float, forcar: bool) -> Path:
    """Baixa um documento para `pasta` (reaproveita se ja existe). Retorna o caminho."""
    url = doc.get("url") or doc.get("uri") or ""
    p = urlparse(url)
    # A url vem da resposta da API: so seguimos links https do proprio PNCP.
    if p.scheme != "https" or not (p.hostname or "").endswith(HOST_PERMITIDO):
        raise ErroPncp("link de documento fora do PNCP")
    seqdoc = doc.get("sequencialDocumento")
    if not forcar:
        for existente in pasta.glob(f"{seqdoc}_*"):
            if not existente.name.endswith(".part"):
                return existente

    resp = _get(sessao, url, stream=True, pausa=pausa)
    tmp: Path | None = None
    try:
        tam = int(resp.headers.get("Content-Length") or 0)
        if tam > max_bytes:
            raise ErroPncp(f"arquivo grande ({tam / 1e6:.0f} MB)")
        destino = pasta / f"{seqdoc}_{nome_seguro(resp.headers.get('Content-Disposition'), doc)}"
        tmp = destino.with_name(destino.name + ".part")
        escritos = 0
        with open(tmp, "wb") as f:
            for bloco in resp.iter_content(1 << 16):
                escritos += len(bloco)
                if escritos > max_bytes:
                    raise ErroPncp(f"arquivo grande (> {max_bytes / 1e6:.0f} MB)")
                f.write(bloco)
        tmp.replace(destino)
        tmp = None
        return destino
    except (requests.RequestException, OSError) as exc:
        raise ErroPncp(f"download interrompido ({type(exc).__name__})") from exc
    finally:
        resp.close()
        if tmp is not None and tmp.exists():
            tmp.unlink()


# ---------------------------------------------------------------------------
# Leitura dos documentos
# ---------------------------------------------------------------------------

def detectar_formato(dados: bytes) -> str:
    if dados[:5] == b"%PDF-":
        return "pdf"
    if dados[:4] == b"PK\x03\x04":
        try:
            with zipfile.ZipFile(io.BytesIO(dados)) as z:
                nomes = z.namelist()
        except zipfile.BadZipFile:
            return "zip_corrompido"
        if "word/document.xml" in nomes:
            return "docx"
        if any(n.startswith("xl/") for n in nomes):
            return "xlsx"
        if "content.xml" in nomes and "mimetype" in nomes:
            return "odt"
        return "zip"
    if dados[:4] == b"Rar!":
        return "rar"
    if dados[:6] == b"7z\xbc\xaf\x27\x1c":
        return "7z"
    if dados[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
        return "doc_xls_antigo"
    if dados[:200].lstrip().lower().startswith((b"<!doctype html", b"<html")):
        return "html"
    return "outro"


def _texto_pdf(dados: bytes, max_paginas: int) -> tuple[str, int, int]:
    from pypdf import PdfReader  # import tardio: so o piloto precisa de pypdf

    leitor = PdfReader(io.BytesIO(dados))
    if leitor.is_encrypted:
        leitor.decrypt("")
    total = len(leitor.pages)
    partes = []
    for i, pagina in enumerate(leitor.pages):
        if i >= max_paginas:
            break
        try:
            partes.append(pagina.extract_text() or "")
        except Exception:  # pagina com fonte/estrutura quebrada: segue para a proxima
            partes.append("")
    return "\n".join(partes), total, min(total, max_paginas)


def _texto_docx(dados: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(dados)) as z:
        xml = z.read("word/document.xml").decode("utf-8", "ignore")
    xml = xml.replace("</w:p>", "\n").replace("<w:tab/>", "\t")
    return html.unescape(re.sub(r"<[^>]+>", "", xml))


def extrair_texto(dados: bytes, formato: str, max_paginas: int) -> tuple[str, int, int]:
    """Retorna (texto, paginas, paginas_lidas). Levanta ValueError se nao ha leitor."""
    if formato == "pdf":
        return _texto_pdf(dados, max_paginas)
    if formato == "docx":
        return _texto_docx(dados), 0, 0
    if formato == "html":
        return html.unescape(re.sub(r"<[^>]+>", " ", dados.decode("utf-8", "ignore"))), 0, 0
    if formato == "zip":
        partes, pag, lidas, usados = [], 0, 0, 0
        with zipfile.ZipFile(io.BytesIO(dados)) as z:
            membros = [m for m in z.infolist()
                       if m.filename.lower().endswith((".pdf", ".docx")) and not m.is_dir()]
            if sum(m.file_size for m in membros) > 200 * 1024 * 1024:
                raise ValueError("zip grande demais")
            for m in membros[:6]:
                sub = z.read(m)
                fmt = detectar_formato(sub)
                if fmt in ("pdf", "docx"):
                    t, p, l = extrair_texto(sub, fmt, max_paginas)
                    partes.append(t)
                    pag, lidas, usados = pag + p, lidas + l, usados + 1
        if not usados:
            raise ValueError("zip sem pdf/docx")
        return "\n".join(partes), pag, lidas
    raise ValueError(f"formato sem leitor: {formato}")


@dataclass
class Documento:
    tipo: str
    titulo: str
    formato: str = ""
    tamanho: int = 0
    paginas: int = 0
    paginas_lidas: int = 0
    texto: str = ""
    dobrado: str = ""
    texto_ok: bool = False
    erro: str = ""


def ler_documento(caminho: Path, doc_api: dict, max_paginas: int) -> Documento:
    d = Documento(tipo=doc_api.get("tipoDocumentoNome") or "", titulo=doc_api.get("titulo") or caminho.name)
    dados = caminho.read_bytes()
    d.tamanho = len(dados)
    d.formato = detectar_formato(dados)
    try:
        d.texto, d.paginas, d.paginas_lidas = extrair_texto(dados, d.formato, max_paginas)
    except Exception as exc:  # arquivo corrompido, criptografado, formato sem leitor...
        d.erro = f"{type(exc).__name__}: {exc}"[:90]
        return d
    if d.formato == "pdf":
        d.texto_ok = len(d.texto) / max(d.paginas_lidas, 1) >= MIN_CHARS_POR_PAGINA
        if not d.texto_ok:
            d.erro = "pdf sem texto (provavel escaneado)"
    else:
        d.texto_ok = len(d.texto) >= 200
    if d.texto_ok:
        d.dobrado = dobrar(d.texto)
    return d


# ---------------------------------------------------------------------------
# Localizacao do item no texto
# ---------------------------------------------------------------------------

def dobrar(texto: str) -> str:
    """Minusculas e sem acento, com o MESMO tamanho: posicoes do original continuam valendo."""
    saida = []
    for c in texto:
        if ord(c) < 128:
            saida.append(c.lower())
        else:
            decomposto = unicodedata.normalize("NFKD", c)
            base = next((x for x in decomposto if not unicodedata.combining(x)), c)
            saida.append(base.lower()[:1] or c)
    return "".join(saida)


def tokens_descricao(descricao: str) -> list[str]:
    vistos: set[str] = set()
    saida = []
    for t in re.findall(r"[a-z]{4,}", dobrar(descricao)):
        if t not in STOP and t not in vistos:
            vistos.add(t)
            saida.append(t)
    return saida[:20]


def melhor_janela(texto: str, tokens: list[str]) -> tuple[float, int, int]:
    """Janela de JANELA_CHARS com mais palavras distintas da descricao.

    Retorna (fracao das palavras na janela, inicio, fim).
    """
    eventos = []
    for i, t in enumerate(tokens):
        for m in re.finditer(r"\b" + re.escape(t) + r"\b", texto):
            eventos.append((m.start(), i))
    if not eventos:
        return 0.0, 0, 0
    eventos.sort()
    cont: Counter = Counter()
    distintos, j = 0, 0
    melhor = (0, 0, 0)
    for pos, i in eventos:
        if cont[i] == 0:
            distintos += 1
        cont[i] += 1
        while pos - eventos[j][0] > JANELA_CHARS:
            antigo = eventos[j][1]
            cont[antigo] -= 1
            if cont[antigo] == 0:
                distintos -= 1
            j += 1
        if distintos > melhor[0]:
            melhor = (distintos, eventos[j][0], pos + len(tokens[i]))
    return melhor[0] / len(tokens), melhor[1], melhor[2]


def posicoes_preco(texto: str, valor: float) -> list[int]:
    """Onde o valor aparece escrito no formato brasileiro (1.234,56 ou 1234,56)."""
    if valor <= 0:
        return []
    com_milhar = f"{valor:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    sem_milhar = f"{valor:.2f}".replace(".", ",")
    pos: list[int] = []
    for s in {com_milhar, sem_milhar}:
        # sem digito/ponto/virgula antes; aceita zeros extras (2,5700) e nada de digito depois
        for m in re.finditer(r"(?<![\d.,])" + re.escape(s) + r"0{0,2}(?!\d)", texto):
            pos.append(m.start())
    return pos


def perto(posicoes: list[int], ini: int, fim: int) -> bool:
    return any(ini - MARGEM_PRECO <= p <= fim + MARGEM_PRECO for p in posicoes)


def num(texto: str) -> float:
    try:
        return float(texto)
    except (TypeError, ValueError):
        return 0.0


def avaliar_item(item: dict, docs: list[Documento], n_listados: int, n_ilegiveis: int = 0) -> dict:
    """Procura o item nos documentos com texto e devolve os campos do CSV de itens.

    `n_ilegiveis` e quantos documentos listados da compra nao puderam ser lidos
    (escaneado, formato sem leitor, falha de download ou fora de --max-docs):
    com eles, "nao achei o item" pode ser so "nao consegui ler onde ele esta".

    O edital e anterior a disputa: traz o valor ESTIMADO (unitario e/ou total),
    nao o preco pago. Por isso a evidencia de que o item foi achado e o valor
    estimado registrado aparecer perto da descricao. O valor pago so e anotado
    (pode estar em ata ou em documentos posteriores).
    """
    com_texto = [d for d in docs if d.texto_ok]
    saida = {"situacao": "", "doc_do_trecho": "", "desc_score": 0.0,
             "valor_estimado_perto": "", "total_estimado_perto": "", "valor_pago_perto": "",
             "valor_estimado_em_algum_documento": "", "distancia_valor_estimado": "",
             "termos_embalagem_perto": "", "trecho": ""}
    if n_listados == 0:
        saida["situacao"] = "sem_documento"
        return saida
    if not com_texto:
        saida["situacao"] = "sem_texto_extraivel"
        return saida

    tokens = tokens_descricao(item["descricao"])
    v_est, v_pago = num(item["valor_unitario_estimado"]), num(item["valor_unitario_resultado"])
    v_total = round(v_est * num(item["quantidade"]), 2)
    melhor = None
    for d in com_texto:
        score, ini, fim = melhor_janela(d.dobrado, tokens) if tokens else (0.0, 0, 0)
        p_est = posicoes_preco(d.dobrado, v_est)
        # com quantidade 1 o total e o proprio unitario: nao conta duas vezes
        p_total = posicoes_preco(d.dobrado, v_total) if abs(v_total - v_est) > 0.005 else []
        achou = score > 0 and (perto(p_est, ini, fim) or perto(p_total, ini, fim))
        chave = (score, achou)
        if melhor is None or chave > melhor[0]:
            melhor = (chave, d, ini, fim, p_est, p_total)
    (score, achou), d, ini, fim, p_est, p_total = melhor
    saida["doc_do_trecho"] = d.titulo
    saida["desc_score"] = round(score, 2)
    # separa "o valor esta longe do item" de "o valor nao esta em documento nenhum"
    saida["valor_estimado_em_algum_documento"] = (
        "sim" if any(posicoes_preco(x.dobrado, v_est) or
                     (abs(v_total - v_est) > 0.005 and posicoes_preco(x.dobrado, v_total))
                     for x in com_texto) else "nao")
    if score >= LIMIAR_DESC and (p_est or p_total):
        # distancia (em caracteres) do trecho do item ate a ocorrencia mais proxima do valor estimado:
        # mostra se a margem de busca e estreita ou se descricao e valores ficam em tabelas diferentes
        saida["distancia_valor_estimado"] = min(
            0 if ini <= p <= fim else min(abs(p - ini), abs(p - fim)) for p in p_est + p_total)
    if score > 0:
        saida["valor_estimado_perto"] = "sim" if perto(p_est, ini, fim) else "nao"
        saida["total_estimado_perto"] = "sim" if perto(p_total, ini, fim) else "nao"
        saida["valor_pago_perto"] = "sim" if perto(posicoes_preco(d.dobrado, v_pago), ini, fim) else "nao"
        lado = d.dobrado[max(0, ini - MARGEM_PRECO): fim + MARGEM_PRECO]
        saida["termos_embalagem_perto"] = ",".join(t for t in TERMOS_EMBALAGEM
                                                   if re.search(r"\b" + t + r"\b", lado))
        saida["trecho"] = re.sub(r"\s+", " ", d.texto[ini:fim]).strip()[:300]
    if score < LIMIAR_DESC:
        saida["situacao"] = "item_nao_localizado_docs_ilegiveis" if n_ilegiveis else "item_nao_localizado"
    elif not achou:
        saida["situacao"] = "item_localizado_sem_valor_estimado_proximo"
    else:
        saida["situacao"] = "item_e_valor_estimado_localizados"
    return saida


# ---------------------------------------------------------------------------
# Amostra, execucao e saidas
# ---------------------------------------------------------------------------

def ler_triagem() -> list[dict]:
    with open(TRIAGEM, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def separar_id(cid: str) -> tuple[str, int, int]:
    """'00038166000105-1-000259/2025' -> ('00038166000105', 2025, 259)."""
    m = re.fullmatch(r"(\d{14})-\d+-(\d+)/(\d{4})", cid)
    if not m:
        raise ValueError(f"id de contratacao fora do padrao: {cid!r}")
    return m.group(1), int(m.group(3)), int(m.group(2))


def amostrar(linhas: list[dict], n: int | None, seed: int, max_itens: int) -> dict[str, list[dict]]:
    """Amostra de contratacoes, metade com 'estimado==resultado' e metade sem."""
    por_contr: dict[str, list[dict]] = {}
    for l in linhas:
        por_contr.setdefault(l["id_contratacao_pncp"], []).append(l)
    ids = sorted(por_contr)
    if n is not None and n < len(ids):
        a = [c for c in ids if any(l["diagnostico_automatico"].startswith("estimado==resultado")
                                   for l in por_contr[c])]
        conj_a = set(a)
        b = [c for c in ids if c not in conj_a]
        rng = random.Random(seed)
        rng.shuffle(a)
        rng.shuffle(b)
        n_a = min(len(a), (n + 1) // 2)
        n_b = min(len(b), n - n_a)
        n_a = min(len(a), n - n_b)  # se faltou de um grupo, completa com o outro
        ids = sorted(a[:n_a] + b[:n_b])
    return {c: sorted(por_contr[c], key=lambda l: -num(l["valor_unitario_resultado"]))[:max_itens]
            for c in ids}


def prioridade(doc: dict) -> tuple[int, int]:
    nome = dobrar(doc.get("tipoDocumentoNome") or "")
    rank = next((i for i, k in enumerate(PRIORIDADE_TIPOS) if k in nome), len(PRIORIDADE_TIPOS))
    return rank, doc.get("sequencialDocumento") or 0


def processar(sessao, cid: str, itens: list[dict], args) -> tuple[dict, list[dict]]:
    cnpj, ano, seq = separar_id(cid)
    pasta = RAW_PNCP_DOCS_DIR / f"{cnpj}-{ano}-{seq}"
    pasta.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    rec = {"id_contratacao_pncp": cid, "link_pncp": itens[0]["link_pncp"], "itens_avaliados": len(itens),
           "docs_listados": 0, "tipos_listados": "", "docs_baixados": 0, "docs_nao_lidos": 0,
           "docs_com_texto": 0,
           "formatos": "", "mb_baixados": 0.0, "paginas": 0, "caracteres": 0,
           "menciona_lote_no_texto": "", "erros": "", "segundos": 0.0}
    erros: list[str] = []

    cache = pasta / "arquivos.json"
    docs_api: list[dict] = []
    try:
        if cache.exists() and not args.force:
            docs_api = json.loads(cache.read_text(encoding="utf-8"))
        else:
            docs_api = listar_documentos(sessao, cnpj, ano, seq, args.pausa)
            cache.write_text(json.dumps(docs_api, ensure_ascii=False), encoding="utf-8")
    except (ErroPncp, ValueError) as exc:
        erros.append(f"listagem: {exc}")

    ativos = [d for d in docs_api if d.get("statusAtivo", True)]
    rec["docs_listados"] = len(ativos)
    rec["tipos_listados"] = " | ".join(f"{k} x{v}" for k, v in
                                       Counter(d.get("tipoDocumentoNome") or "?" for d in ativos).most_common())
    docs: list[Documento] = []
    for doc_api in sorted(ativos, key=prioridade)[:args.max_docs]:
        try:
            caminho = baixar(sessao, doc_api, pasta, args.max_mb * 1024 * 1024, args.pausa, args.force)
        except ErroPncp as exc:
            erros.append(f"doc {doc_api.get('sequencialDocumento')}: {exc}")
            continue
        rec["docs_baixados"] += 1
        d = ler_documento(caminho, doc_api, args.max_paginas)
        if d.erro:
            erros.append(f"doc {doc_api.get('sequencialDocumento')}: {d.erro}")
        docs.append(d)

    # documentos que existem mas ficaram de fora por causa de --max-docs
    rec["docs_nao_lidos"] = max(0, len(ativos) - args.max_docs)
    rec["docs_com_texto"] = sum(d.texto_ok for d in docs)
    rec["formatos"] = " | ".join(f"{k} x{v}" for k, v in Counter(d.formato for d in docs).most_common())
    rec["mb_baixados"] = round(sum(d.tamanho for d in docs) / 1e6, 1)
    rec["paginas"] = sum(d.paginas for d in docs)
    rec["caracteres"] = sum(len(d.texto) for d in docs)
    rec["menciona_lote_no_texto"] = "sim" if any(re.search(r"\blote\b", d.dobrado) for d in docs) else "nao"

    linhas_itens = []
    for item in itens:
        linha = {"id_contratacao_pncp": cid, "link_pncp": item["link_pncp"], "pdm": item["pdm"],
                 "unidade_medida": item["unidade_medida"], "quantidade": item["quantidade"],
                 "valor_unitario_resultado": item["valor_unitario_resultado"],
                 "valor_unitario_estimado": item["valor_unitario_estimado"],
                 "diagnostico_automatico": item["diagnostico_automatico"][:70],
                 "descricao": item["descricao"][:160]}
        linha.update(avaliar_item(item, docs, len(ativos), len(ativos) - sum(d.texto_ok for d in docs)))
        linha["veredicto_manual"] = ""
        linha["observacao_manual"] = ""
        linhas_itens.append(linha)

    rec["erros"] = " ; ".join(erros)[:300]
    rec["segundos"] = round(time.perf_counter() - t0, 1)
    return rec, linhas_itens


def gravar_csv(caminho: Path, linhas: list[dict]) -> None:
    if not linhas:
        return
    with open(caminho, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0].keys()), delimiter=";")
        w.writeheader()
        w.writerows(linhas)


def pct(a: int, b: int) -> str:
    return f"{100 * a / b:.0f}%" if b else "-"


def resumo_md(recs: list[dict], itens: list[dict], args, n_total_triagem: int) -> str:
    n, m = len(recs), len(itens)
    com_lista = sum(r["docs_listados"] > 0 for r in recs)
    com_baixado = sum(r["docs_baixados"] > 0 for r in recs)
    com_texto = sum(r["docs_com_texto"] > 0 for r in recs)
    todos_lidos = sum(r["docs_listados"] > 0 and r["docs_com_texto"] == r["docs_listados"] for r in recs)
    tipos = Counter()
    formatos = Counter()
    for r in recs:
        for par in filter(None, r["tipos_listados"].split(" | ")):
            nome, _, k = par.rpartition(" x")
            tipos[nome] += int(k)
        for par in filter(None, r["formatos"].split(" | ")):
            nome, _, k = par.rpartition(" x")
            formatos[nome] += int(k)
    situ = Counter(i["situacao"] for i in itens)
    erros = Counter()
    for r in recs:
        for e in filter(None, (x.strip() for x in r["erros"].split(" ; "))):
            erros[re.sub(r"\d+", "N", e.split(": ", 1)[-1])[:70]] += 1
    seg = sum(r["segundos"] for r in recs)

    L = ["# Piloto: editais do PNCP para validar alertas", "",
         f"Amostra: **{n} contratações** (de {n_total_triagem} itens implausíveis da triagem), "
         f"com **{m} itens** avaliados, semente {args.seed}. Até {args.max_docs} documentos por compra, "
         f"mais relevantes primeiro (edital, termo de referência...). Tempo total: {seg / 60:.0f} min.", "",
         "O edital é anterior à disputa: traz o valor **estimado**, não o preço pago. Por isso um item "
         "só conta como localizado quando a descrição e o valor estimado (unitário ou total) aparecem "
         "juntos no texto.", "",
         "As regras de localização são heurísticas de piloto. Elas medem **onde o caminho automático "
         "trava**; não decidem se um item é sobrepreço. A confiabilidade da própria heurística deve ser "
         "conferida à mão (última seção).", "",
         "## Contratações", "", "| Etapa | Contratações | % |", "|---|---:|---:|",
         f"| Na amostra | {n} | 100% |",
         f"| Com documento listado no PNCP | {com_lista} | {pct(com_lista, n)} |",
         f"| Com ao menos um documento baixado | {com_baixado} | {pct(com_baixado, n)} |",
         f"| Com ao menos um documento com texto extraível | {com_texto} | {pct(com_texto, n)} |",
         f"| Com **todos** os documentos listados lidos | {todos_lidos} | {pct(todos_lidos, n)} |", ""]
    if tipos:
        L.append("Tipos de documento listados: " + "; ".join(f"{k} ({v})" for k, v in tipos.most_common(8)) + ".")
    if formatos:
        L.append("Formatos dos documentos baixados: " + "; ".join(f"{k} ({v})" for k, v in formatos.most_common()) + ".")
    nao_lidos = sum(r["docs_nao_lidos"] > 0 for r in recs)
    if nao_lidos:
        L.append(f"{nao_lidos} compras têm mais documentos do que o limite de {args.max_docs} por compra; "
                 "o item pode estar num documento que não foi lido (aumente `--max-docs`).")
    L += ["", "## Itens", "", "| Situação | Itens | % |", "|---|---:|---:|"]
    for chave, rotulo in ROTULOS_SITUACAO.items():
        L.append(f"| {rotulo} | {situ.get(chave, 0)} | {pct(situ.get(chave, 0), m)} |")
    com_leitura = [i for i in itens if i["valor_estimado_em_algum_documento"] in ("sim", "nao")]
    tracavel = sum(i["valor_estimado_em_algum_documento"] == "sim" for i in com_leitura)
    L += ["", f"O valor estimado registrado aparece escrito em algum documento lido para **{tracavel} de "
          f"{len(com_leitura)}** itens ({pct(tracavel, len(com_leitura))}), independentemente de a "
          "descrição ter sido localizada.", ""]
    achados_desc = [i for i in itens if i["situacao"] in (
        "item_localizado_sem_valor_estimado_proximo", "item_e_valor_estimado_localizados")]
    if achados_desc:
        dist = [i["distancia_valor_estimado"] for i in achados_desc]
        ate = sum(d != "" and d <= MARGEM_PRECO for d in dist)
        medio = sum(d != "" and MARGEM_PRECO < d <= 20000 for d in dist)
        longe = sum(d != "" and d > 20000 for d in dist)
        ausente = sum(d == "" for d in dist)
        L += [f"Entre os {len(achados_desc)} itens cuja descrição foi localizada, a distância até o valor "
              f"estimado é: até {MARGEM_PRECO} caracteres em {ate}; de {MARGEM_PRECO} a 20.000 em {medio}; "
              f"acima de 20.000 em {longe}; valor ausente do documento do item em {ausente}. Distância grande "
              "indica descrição e valores em tabelas separadas (o que pede leitura de tabelas, não só de texto "
              "corrido); valor ausente pode ser orçamento sigiloso ou arredondamento diferente.", ""]
    if erros:
        L += ["## Falhas mais comuns", ""] + [f"- {k} ({v}x)" for k, v in erros.most_common(8)] + [""]

    rng = random.Random(args.seed)
    achados = [i for i in itens if i["situacao"] == "item_e_valor_estimado_localizados"]
    perdidos = [i for i in itens if i["situacao"] == "item_nao_localizado"]
    L += ["## Para conferir à mão", "",
          "**Atenção:** a conferência feita ao desenvolver o piloto achou um falso positivo. O valor "
          "estimado encontrado perto da descrição era o *Total Global* de uma tabela com vários itens "
          "(compra `59952259000185-1-000091/2025`), não o valor do item da triagem. Item e valor "
          "localizados é, portanto, um **indício**, não uma confirmação.", "",
          "Abra o link e veja se o trecho é mesmo o item da triagem e se o valor estimado do edital bate com "
          "o registrado. Anote em `veredicto_manual` no CSV de itens. Com 10 a 15 conferências já dá para "
          "estimar quanto a heurística acerta.", ""]
    for titulo, grupo in (("Classificados como item e valor estimado localizados", achados),
                          ("Texto lido, mas item não localizado (possíveis falhas da heurística)", perdidos)):
        L += [f"### {titulo}", ""]
        if not grupo:
            L += ["Nenhum.", ""]
            continue
        for i in rng.sample(grupo, min(6, len(grupo))):
            L.append(f"- [{i['id_contratacao_pncp']}]({i['link_pncp']}) | {i['pdm']} | estimado registrado "
                     f"R$ {i['valor_unitario_estimado']} | pontuação {i['desc_score']}")
            if i["trecho"]:
                L.append(f"  - trecho: _{i['trecho'][:200]}_")
        L.append("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description="Piloto: ler editais do PNCP para os itens da triagem.")
    ap.add_argument("--n", type=int, default=30, help="contratacoes na amostra (padrao 30)")
    ap.add_argument("--todos", action="store_true", help="todas as contratacoes da triagem")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-docs", type=int, default=4, help="documentos baixados por contratacao")
    ap.add_argument("--max-itens", type=int, default=3, help="itens avaliados por contratacao")
    ap.add_argument("--max-mb", type=int, default=40, help="tamanho maximo de um documento")
    ap.add_argument("--max-paginas", type=int, default=500, help="paginas lidas por PDF")
    ap.add_argument("--pausa", type=float, default=1.0, help="segundos entre chamadas ao PNCP")
    ap.add_argument("--force", action="store_true", help="listar e baixar de novo")
    args = ap.parse_args()

    # Os trechos dos editais podem ter caracteres que o console do Windows (cp1252/cp850)
    # nao codifica; sem isto o print do resumo derrubaria o script no final.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    linhas = ler_triagem()
    amostra = amostrar(linhas, None if args.todos else args.n, args.seed, args.max_itens)
    print(f"Triagem: {len(linhas)} itens. Amostra: {len(amostra)} contratacoes, "
          f"{sum(len(v) for v in amostra.values())} itens.", flush=True)

    sessao = requests.Session()
    sessao.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json, */*"})
    recs: list[dict] = []
    itens_out: list[dict] = []
    try:
        for k, (cid, itens) in enumerate(amostra.items(), 1):
            rec, linhas_itens = processar(sessao, cid, itens, args)
            recs.append(rec)
            itens_out.extend(linhas_itens)
            print(f"[{k:>3}/{len(amostra)}] {cid}  docs={rec['docs_listados']} baixados={rec['docs_baixados']} "
                  f"com_texto={rec['docs_com_texto']}  {rec['segundos']}s"
                  + (f"  ERRO: {rec['erros'][:80]}" if rec["erros"] and not rec["docs_baixados"] else ""), flush=True)
    except KeyboardInterrupt:
        print("\nInterrompido: gravando o que ja foi processado.", flush=True)

    if not recs:
        print("Nada processado.")
        return
    gravar_csv(SAIDA_DIR / "piloto_editais_contratacoes.csv", recs)
    gravar_csv(SAIDA_DIR / "piloto_editais_itens.csv", itens_out)
    md = resumo_md(recs, itens_out, args, len(linhas))
    (SAIDA_DIR / "piloto_editais_resumo.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print("\nArquivos em reports/: piloto_editais_resumo.md, piloto_editais_itens.csv, "
          "piloto_editais_contratacoes.csv")


if __name__ == "__main__":
    main()
