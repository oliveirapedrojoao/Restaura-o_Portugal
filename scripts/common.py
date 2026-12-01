"""Shared helpers: normalisation, catalogue, lexicon of the Restoration (1640) theme."""
import json, re, unicodedata, os
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]          # repository root
DATA = str(BASE / "data")                            # versioned inputs and outputs
ANN = f"{DATA}/annotations"                          # manual decisions (overrides, cluster names)
ROOT = str(BASE / "work")                            # generated, not versioned (see .gitignore)
RAW = f"{ROOT}/raw"                                  # one .txt per Diário (unpack_corpus.sh or download.py)
MODELS = f"{ROOT}/models"                            # Hugging Face cache
SITE = str(BASE / "site")
for _d in (RAW, f"{ROOT}/meta", f"{ROOT}/w2v", MODELS):
    os.makedirs(_d, exist_ok=True)
CAT = json.load(open(f"{DATA}/catalog/catalog.json"))
LEG_ROMAN = {1: "I", 2: "II", 3: "III", 4: "IV", 5: "V", 6: "VI", 7: "VII", 8: "VIII", 9: "IX", 10: "X", 11: "XI"}
LEG_YEARS = {1: "1935–1938", 2: "1938–1942", 3: "1942–1945", 4: "1945–1949", 5: "1949–1953", 6: "1953–1957",
             7: "1957–1961", 8: "1961–1965", 9: "1965–1969", 10: "1969–1973", 11: "1973–1974"}


def key(x):
    return f"{x['leg']:02d}_{x['sess']}_{x['num']}_{x['date']}"


def strip_acc(s):
    s = unicodedata.normalize("NFD", s)
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def clean_text(t):
    """Light cleaning that keeps character offsets meaningful for display."""
    t = t.replace("\r", "")
    t = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", t)          # hyphenation across line breaks
    t = re.sub(r"(\w)- (?=[a-zà-ú])", r"\1", t)              # 'restau- ração'
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n\s*\n+", "\n\n", t)
    return t


def norm(t):
    """Normalised search text: same length as input (1:1 char mapping) so offsets align."""
    out = []
    for c in t:
        d = unicodedata.normalize("NFD", c)
        b = d[0] if d else c
        if c in "º°ª":
            b = "o" if c != "ª" else "a"
        lb = b.lower()
        out.append(lb if len(lb) == 1 else b)
    s = "".join(out)
    assert len(s) == len(t)
    return s


# ---------------------------------------------------------------------------
# Lexicon. Each entry: (id, label shown, category, regex on normalised text, ambiguous?)
# Normalised text = lowercase, no accents, º/° -> o.
# 'ambiguous' entries are passed to the ML disambiguator; the others are direct.
# ---------------------------------------------------------------------------
NUM1 = r"(?:1|l|i)\s?\.?\s?o?"  # '1.º', '1.o', 'l.º' (OCR), '1'
LEX = [
    # --- Núcleo: o acontecimento --------------------------------------------------
    ("restauradores", "Restauradores", "Os Restauradores", r"\brestauradore?s?\b", True),
    ("restauracao", "Restauração", "O acontecimento", r"\brestauraca[o0]\b", True),
    ("restaur_indep", "restaurar/restaurada a independência", "O acontecimento",
     r"\brestaur\w*\s+(?:a\s+|da\s+|de\s+)?(?:nossa\s+)?independencia|independencia\s+(?:\w+\s+){0,2}restaurad", False),
    ("rec_indep", "recuperar/reconquistar a independência", "O acontecimento",
     r"\b(?:recuper|reconquist|reav|readquir|reouv)\w*\s+(?:\w+\s+){0,2}independencia", True),
    ("y1640", "1640", "O acontecimento", r"(?<![\d.,$])1\s?640(?![\d$]|\s?\$|\s?contos|\s?hectares|\s?toneladas)", True),
    ("dez1", "1.º de Dezembro", "O acontecimento",
     rf"(?:\b{NUM1}|\bprimeiro)\s+de\s+dezembro\b", True),
    ("rev1640", "revolução / movimento de 1640", "O acontecimento",
     r"\b(?:revolucao|movimento|golpe|levantamento|insurreicao|jornada|gesto|feito|epopeia)\s+(?:\w+\s+){0,2}(?:de|do)\s+(?:1\s?640|dezembro)", True),
    ("aclamacao", "aclamação de D. João IV", "O acontecimento",
     r"\baclamaca[o0]\s+(?:\w+\s+){0,2}(?:d\.\s*joao|do\s+duque|de\s+el.rei|do\s+rei|do\s+novo\s+rei)", False),
    # --- Personagens ----------------------------------------------------------------
    ("joao4", "D. João IV", "Personagens", r"\b(?:d\.\s?|dom\s+|el.rei\s+(?:d\.\s?)?)?joao\s+(?:iv|lv|1v|4\.?\s?o|quarto)\b", False),
    ("duque_braganca", "Duque de Bragança", "Personagens", r"\bduques?\s+de\s+braganca\b", True),
    ("casa_braganca", "Casa / dinastia de Bragança", "Personagens", r"\b(?:casa|dinastia|sereníssima casa|serenissima casa)\s+de\s+braganca\b", True),
    ("conjurados", "conjurados / conjura", "Personagens", r"\bconjura(?:dos?|cao|ca[o0]|\b)", True),
    ("quarenta", "os Quarenta (fidalgos/conjurados)", "Personagens", r"\b(?:os\s+)?quarenta\s+(?:conjurados|fidalgos|conspiradores|herois|patriotas|nobres)\b", False),
    ("vasconcelos", "Miguel de Vasconcelos", "Personagens", r"\bmiguel\s+de\s+vasconcel+os\b", False),
    ("pinto_ribeiro", "João Pinto Ribeiro", "Personagens", r"\bjoao\s+pinto\s+ribeiro\b", False),
    ("antao_almada", "D. Antão de Almada", "Personagens", r"\bantao\s+(?:vaz\s+)?de\s+almada\b", False),
    ("miguel_almeida", "D. Miguel de Almeida", "Personagens", r"\bd\.\s?miguel\s+de\s+almeida\b", True),
    ("luisa_gusmao", "D. Luísa de Gusmão", "Personagens", r"\bluisa\s+de\s+gusmao\b", False),
    ("mantua", "Duquesa de Mântua / Vasconcelos", "Personagens", r"\bduquesa\s+de\s+mantua\b", False),
    # --- Guerra da Restauração --------------------------------------------------------
    ("guerra_rest", "Guerra(s) da Restauração", "Guerra da Restauração",
     r"\b(?:guerras?|campanhas?|lutas?|batalhas?|soldados|herois|capitaes|generais|epoca|periodo|seculo|tempos?)\s+da\s+restauraca[o0]\b", False),
    ("montes_claros", "Montes Claros", "Guerra da Restauração", r"\bmontes[\s-]+claros\b", True),
    ("ameixial", "Ameixial", "Guerra da Restauração", r"\bameixial\b", False),
    ("linhas_elvas", "Linhas de Elvas", "Guerra da Restauração", r"\blinhas\s+de\s+elvas\b", False),
    ("castelo_rodrigo", "batalha de Castelo Rodrigo", "Guerra da Restauração", r"\bbatalha\s+de\s+castelo\s+rodrigo\b", False),
    ("montijo_bat", "batalha do Montijo (1644)", "Guerra da Restauração", r"\bbatalha\s+do\s+montijo\b", False),
    ("y1668", "paz/tratado de 1668", "Guerra da Restauração", r"\b(?:paz|tratado)\s+(?:de\s+lisboa\s+)?de\s+1\s?668\b|\b1\s?668\b", True),
    ("schomberg", "Schomberg", "Guerra da Restauração", r"\bschomb[eu]rg\b", False),
    # --- Antecedentes: perda da independência e domínio filipino -------------------
    ("dominio_filipino", "domínio filipino/castelhano/espanhol", "Antecedentes (1580–1640)",
     r"\b(?:dominio|dominacao|jugo|usurpacao|ocupacao|cativeiro|tirania|opressao|sujeicao)\s+(?:dos\s+)?(?:filipin[oa]s?|castelhan[oa]s?|espanhol|espanhola|de\s+castela|dos\s+filipes|de\s+espanha)\b", False),
    ("filipes", "os Filipes", "Antecedentes (1580–1640)", r"\b(?:os|dos|aos|pelos)\s+(?:tres\s+)?filipes\b", False),
    ("sessenta_anos", "sessenta anos de cativeiro/domínio", "Antecedentes (1580–1640)",
     r"\b(?:sessenta|60)\s+anos\s+de\s+(?:cativeiro|dominio|dominacao|jugo|usurpacao|sujeicao|escravidao|servidao|opressao|uniao|eclipse)", False),
    ("uniao_iberica", "União Ibérica / monarquia dual", "Antecedentes (1580–1640)", r"\buniao\s+iberica\b|\bmonarquia\s+dual\b", True),
    ("perda_indep", "perda da independência", "Antecedentes (1580–1640)", r"\bperd\w*\s+(?:\w+\s+){0,2}independencia\b", True),
    ("y1580", "1580", "Antecedentes (1580–1640)", r"(?<![\d.,$])1\s?580(?![\d$]|\s?\$|\s?contos)", True),
    ("alcacer", "Alcácer Quibir", "Antecedentes (1580–1640)", r"\balcacer[\s-]*(?:quibir|kibir|quebir)\b", False),
    # --- Império e Restauração --------------------------------------------------------
    ("rest_angola", "Restauração de Angola (1648)", "Império na Restauração",
     r"\brestauraca[o0]\s+de\s+(?:angola|luanda|sao\s+tome|benguela)\b|\brestaurador\s+de\s+angola\b", False),
    ("correia_sa", "Salvador Correia de Sá", "Império na Restauração", r"\bsalvador\s+correia\s+de\s+sa\b", False),
    ("y1648", "1648", "Império na Restauração", r"(?<![\d.,$])1\s?648(?![\d$]|\s?\$|\s?contos)", True),
    ("pernambuco", "Restauração de Pernambuco / Guararapes", "Império na Restauração",
     r"\brestauraca[o0]\s+(?:de|do)\s+(?:pernambuco|brasil|baia|bahia)\b|\bguararapes\b|\binsurreicao\s+pernambucana\b|\bjoao\s+fernandes\s+vieira\b|\bvidal\s+de\s+negreiros\b", False),
    # --- Memória, comemoração e espaço público ----------------------------------------
    ("duplo_centenario", "Duplo Centenário / Centenários (1940)", "Memória e comemoração",
     r"\bduplos?\s+centenarios?\b|\bcentenarios\s+(?:\w+\s+){0,3}(?:da\s+)?fundacao\s+e\s+(?:da\s+)?restauracao|\bcentenarios\s+de\s+(?:1940|1140)\b", False),
    ("comem_centenarias", "Comemorações Centenárias (1940)", "Memória e comemoração",
     r"\bcomemoracoes\s+(?:nacionais\s+)?centenarias\b|\bcentenarios\s+nacionais\b", True),
    ("tricentenario", "tricentenário (1940/1948)", "Memória e comemoração", r"\btricentenario\b", True),
    ("monumento_rest", "Monumento aos Restauradores", "Memória e comemoração", r"\bmonumento\s+(?:aos|dos)\s+restauradores\b", False),
    ("praca_rest", "Praça/Estação dos Restauradores", "Memória e comemoração",
     r"\b(?:praca|largo|avenida|estacao|cinema|teatro|zona|sitio|placa)\s+dos\s+restauradores\b", False),
    ("ship", "Sociedade Histórica da Independência", "Memória e comemoração",
     r"\bsociedade\s+historica\s+da\s+independencia\b|\bpalacio\s+da\s+independencia\b|\bcomissao\s+(?:central\s+)?(?:do\s+)?1\s?\.?\s?o?\s+de\s+dezembro\b", False),
    ("dia_indep", "Dia da Restauração / da Independência", "Memória e comemoração",
     r"\b(?:dia|festa|data|aniversario|comemoracao|comemoracoes|feriado)\s+da\s+(?:restauracao|independencia)\b", True),
    ("indep_nacional_dez", "independência + Dezembro", "Memória e comemoração",
     r"\bindependencia\b(?=.{0,120}\bdezembro\b)|\bdezembro\b(?=.{0,120}\bindependencia\b)", True),
    ("vila_vicosa", "Vila Viçosa / Paço Ducal", "Memória e comemoração", r"\bvila\s+vicosa\b|\bpaco\s+ducal\b", True),
]

CATEGORIES = ["O acontecimento", "Os Restauradores", "Personagens", "Guerra da Restauração",
              "Antecedentes (1580–1640)", "Império na Restauração", "Memória e comemoração"]

LEX_RE = [(i, lab, cat, re.compile(rx), amb) for i, lab, cat, rx, amb in LEX]


def speaker_index(text):
    """Return list of (offset, speaker) for speaker turns."""
    out = []
    for m in re.finditer(r"(?:^|\s)(?:O|0)\s+Sr\.\s+((?:Deputado\s+|Presidente\s*(?:do\s+Conselho)?\s*)?[A-ZÁÉÍÓÚÂÊÔÃÕÇ][^:\n—]{1,70}?)\s*:\s*[—–-]", text):
        out.append((m.start(1), re.sub(r"\s+", " ", m.group(1)).strip()))
    for m in re.finditer(r"(?:^|\s)A\s+Sr\.\s*[ªa]\s+((?:D\.\s*)?[A-ZÁÉÍÓÚ][^:\n—]{1,70}?)\s*:\s*[—–-]", text):
        out.append((m.start(1), "D. " + re.sub(r"^D\.\s*", "", re.sub(r"\s+", " ", m.group(1)).strip())))
    out.sort()
    return out
