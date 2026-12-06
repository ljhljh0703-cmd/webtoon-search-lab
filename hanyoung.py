# 한영 오입력 복원: 두벌식 자판에서 영문 상태로 친 글자를 한글로 되돌린다 (예: skghswkaks -> 나혼자만)
KEY = {'r':'ㄱ','R':'ㄲ','s':'ㄴ','e':'ㄷ','E':'ㄸ','f':'ㄹ','a':'ㅁ','q':'ㅂ','Q':'ㅃ','t':'ㅅ','T':'ㅆ','d':'ㅇ','w':'ㅈ','W':'ㅉ','c':'ㅊ','z':'ㅋ','x':'ㅌ','v':'ㅍ','g':'ㅎ',
       'k':'ㅏ','o':'ㅐ','i':'ㅑ','O':'ㅒ','j':'ㅓ','p':'ㅔ','u':'ㅕ','P':'ㅖ','h':'ㅗ','y':'ㅛ','n':'ㅜ','b':'ㅠ','m':'ㅡ','l':'ㅣ'}
CHO = 'ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ'
JUNG = ['ㅏ','ㅐ','ㅑ','ㅒ','ㅓ','ㅔ','ㅕ','ㅖ','ㅗ','ㅘ','ㅙ','ㅚ','ㅛ','ㅜ','ㅝ','ㅞ','ㅟ','ㅠ','ㅡ','ㅢ','ㅣ']
JONG = ['','ㄱ','ㄲ','ㄳ','ㄴ','ㄵ','ㄶ','ㄷ','ㄹ','ㄺ','ㄻ','ㄼ','ㄽ','ㄾ','ㄿ','ㅀ','ㅁ','ㅂ','ㅄ','ㅅ','ㅆ','ㅇ','ㅈ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ']
VV = {('ㅗ','ㅏ'):'ㅘ',('ㅗ','ㅐ'):'ㅙ',('ㅗ','ㅣ'):'ㅚ',('ㅜ','ㅓ'):'ㅝ',('ㅜ','ㅔ'):'ㅞ',('ㅜ','ㅣ'):'ㅟ',('ㅡ','ㅣ'):'ㅢ'}
CC = {('ㄱ','ㅅ'):'ㄳ',('ㄴ','ㅈ'):'ㄵ',('ㄴ','ㅎ'):'ㄶ',('ㄹ','ㄱ'):'ㄺ',('ㄹ','ㅁ'):'ㄻ',('ㄹ','ㅂ'):'ㄼ',('ㄹ','ㅅ'):'ㄽ',('ㄹ','ㅌ'):'ㄾ',('ㄹ','ㅍ'):'ㄿ',('ㄹ','ㅎ'):'ㅀ',('ㅂ','ㅅ'):'ㅄ'}
SPLIT = {v: k for k, v in CC.items()}

def _syl(c, v, j=''):
    return chr(0xAC00 + (CHO.index(c) * 21 + JUNG.index(v)) * 28 + JONG.index(j))

def to_hangul(s):
    jamo = [KEY.get(ch, KEY.get(ch.lower(), ch)) for ch in s]
    out = []; c = v = j = None
    def flush():
        nonlocal c, v, j
        if c and v: out.append(_syl(c, v, j or ''))
        else:
            for x in (c, v, j):
                if x: out.append(x)
        c = v = j = None
    for x in jamo:
        if x in CHO or x in JONG and x not in JUNG:
            if c is None and v is None: c = x
            elif c and v is None: flush(); c = x
            elif v and j is None and x in JONG: j = x
            elif v and j and (j, x) in CC: j = CC[(j, x)]
            else: flush(); c = x
        elif x in JUNG:
            if v is None and c: v = x
            elif v and j is None and (v, x) in VV: v = VV[(v, x)]
            elif j:
                if j in SPLIT: a, b = SPLIT[j]; j = a; nc = b
                else: nc = j; j = None
                flush(); c = nc; v = x
            else: flush(); out.append(x)
        else: flush(); out.append(x)
    flush()
    return ''.join(out)

def looks_latin_typed_korean(q):
    s = q.replace(' ', '')
    return s.isascii() and s.isalpha() and len(s) >= 4 and any(ord(ch) >= 0xAC00 for ch in to_hangul(s))

if __name__ == '__main__':
    for t in ['skghswkaksfpqpfdjq', 'wjswlwjrdlswkdtlwja', 'ghktksrnlghks', 'tlsdmlxkq']:
        print(t, to_hangul(t))
