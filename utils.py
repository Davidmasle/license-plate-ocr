import re
from itertools import product

PLATE_PATTERN = re.compile(r'^[ABCEHKMOPTXY]\d{3}[ABCEHKMOPTXY]{2}\d{2,3}$')

CYR_TO_LAT = {
    'А':'A','В':'B','С':'C','Е':'E','Н':'H','К':'K','М':'M','О':'O','Р':'P','Т':'T','Х':'X','У':'Y','З':'3'
}
LAT_TO_CYR = {v:k for k,v in CYR_TO_LAT.items() if v != '3'}

def is_valid_region(s):
    if len(s) < 2:
        return False
    reg = ''
    if len(s) >= 3 and s[-3:].isdigit():
        reg = s[-3:]
    elif s[-2:].isdigit():
        reg = s[-2:]
    else:
        return False
    r = int(reg)
    return 1 <= r <= 799

def generate_candidates(raw, max_cand=256):
    raw = raw.upper()
    choices = []
    for ch in raw:
        opts = [ch]
        if ch in CYR_TO_LAT:
            opts.append(CYR_TO_LAT[ch])
        if ch in LAT_TO_CYR:
            opts.append(LAT_TO_CYR[ch])
        # common ambiguous pairs
        if ch == '0' and 'O' not in opts: opts.append('O')
        if ch == 'O' and '0' not in opts: opts.append('0')
        if ch == '1' and 'I' not in opts: opts.append('I')
        if ch == 'I' and '1' not in opts: opts.append('1')
        if ch == '8' and 'B' not in opts: opts.append('B')
        if ch == 'B' and '8' not in opts: opts.append('8')
        if ch == '3' and 'Z' not in opts: opts.append('Z')
        if ch == 'Z' and '3' not in opts: opts.append('3')

        seen = []
        for o in opts:
            o2 = o.upper()
            if o2 not in seen:
                seen.append(o2)
        choices.append(seen)

    total = 1
    for c in choices:
        total *= len(c)
        if total > max_cand:
            break
    if total > max_cand:
        choices = [c[:2] for c in choices]

    cand_list = []
    for comb in product(*choices):
        cand = ''.join(comb)
        has_cyr = any(c in CYR_TO_LAT for c in cand)
        has_lat = any('A' <= c <= 'Z' for c in cand)
        if has_cyr and has_lat:
            continue
        cand_list.append(cand)
        if len(cand_list) >= max_cand:
            break

    if raw not in cand_list:
        cand_list.insert(0, raw)
    return cand_list

def choose_best_plate(raw_text):
    raw = re.sub(r'[^A-ZА-Я0-9]', '', raw_text.upper())
    if not raw:
        return ''
    candidates = generate_candidates(raw, max_cand=512)

    for c in candidates:
        c_for_check = ''.join(CYR_TO_LAT.get(ch, ch) for ch in c)
        if PLATE_PATTERN.match(c_for_check) and is_valid_region(c_for_check):
            return c_for_check

    for c in candidates:
        c_for_check = ''.join(CYR_TO_LAT.get(ch, ch) for ch in c)
        if PLATE_PATTERN.match(c_for_check):
            return c_for_check

    groups = re.findall(r'[A-ZА-Я0-9]+', raw)
    if groups:
        g = max(groups, key=len)
        return ''.join(CYR_TO_LAT.get(ch, ch) for ch in g)
    return ''.join(CYR_TO_LAT.get(ch, ch) for ch in raw)
