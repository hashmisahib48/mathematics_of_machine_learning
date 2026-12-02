"""Sidebar boxes for the callout notes of every listing, read from build/chapter.js."""
import sys, os, re
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from callbox import render
G = {'α': r'\alpha', 'λ': r'\lambda', 'ρ': r'\rho', 'ϵ': r'\epsilon'}
def mathify(t):
    for k, v in G.items(): t = t.replace(k, v)
    t = t.replace('X̃', r'\tilde{X}').replace('ỹ', r'\tilde{y}').replace('_{max}', r'_{\max}')
    return t
def conv(t):
    t = t.replace('\u2011', '-').replace('\u00a0', ' ')
    t = re.sub(r'([_^])\{\*([^*{}]+)\*\}', r'\1{\2}', t)                       # _{*j*} -> _{j}
    t = re.sub(r'\*\*([^*]+)\*\*', lambda m: '$\\mathbf{' + mathify(m.group(1)) + '}$', t)
    t = re.sub(r'\*([^*]+)\*((?:[_^]\{[^{}]*\})*)', lambda m: '$' + mathify(m.group(1) + m.group(2)) + '$', t)
    t = t.replace('$$', '')
    return t
SPLIT = {'4.2': 3}
src = open(os.path.join(HERE, '..', 'build', 'chapter.js')).read()
for m in re.finditer(r"add\((?:listing|codeOnly)\('([\d.]+)', '([^']+)'.*?\[\n(.*?)\](?:, true)?\)\)", src, re.S):
    no, file, body = m.groups()
    notes = [(k + 1, '', conv(t)) for k, t in enumerate(re.findall(r"^\s*'(.*)',?$", body, re.M))]
    k = SPLIT.get(no)
    if k:   # a listing that runs over a page: notes 1..k beside its head, the rest beside its tail
        h = render('CD', notes[:k], 'Listing ' + no, file, os.path.join(HERE, 'png', f'call_{no}.png'))
        h2 = render('CD', notes[k:], 'Listing ' + no, file, os.path.join(HERE, 'png', f'call_{no}b.png'))
        print(no, len(notes), round(h, 2), round(h2, 2)); continue
    h = render('CD', notes, 'Listing ' + no, file, os.path.join(HERE, 'png', f'call_{no}.png'))
    print(no, len(notes), round(h, 2))
