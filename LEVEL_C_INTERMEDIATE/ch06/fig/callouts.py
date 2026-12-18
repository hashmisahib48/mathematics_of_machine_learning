"""Sidebar boxes for the callout notes of every listing, read from build/chapter.js."""
import sys, os, re
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from callbox import render
G = {'α': r'\alpha', 'β': r'\beta', 'γ': r'\gamma', 'λ': r'\lambda', 'η': r'\eta', 'δ': r'\delta', 'Δ': r'\Delta', '𝒩': r'\mathcal{N}', 'ε': r'\varepsilon', 'π': r'\pi', 'μ': r'\mu', 'Σ': r'\Sigma'}
def mathify(t):
    for k, v in G.items(): t = t.replace(k, v + ' ')
    t = t.replace('X̃', r'\tilde{X}').replace('ỹ', r'\tilde{y}').replace('_{max}', r'_{\max}')
    return t
def conv(t):
    t = re.sub(r'([_^])\{\*([^*{}]+)\*\}', r'\1{\2}', t)                       # _{*j*} -> _{j}
    t = re.sub(r'\*\*([^*]+)\*\*((?:[_^]\{[^{}]*\})*)', lambda m: '$\\mathbf{' + mathify(m.group(1)) + '}' + m.group(2) + '$', t)
    t = re.sub(r'\*([^*]+)\*((?:[_^]\{[^{}]*\})*)', lambda m: '$' + mathify(m.group(1) + m.group(2)) + '$', t)
    t = t.replace('$$', '')
    return t
src = open(os.path.join(HERE, '..', 'build', 'chapter.js')).read()
for m in re.finditer(r"add\((?:listing|splitListing|codeOnly)\('([\d.]+)', '([^']+)'.*?\[\n(.*?)\](?:, \{[^{}]*\})?\)\)", src, re.S):
    no, file, body = m.groups()
    notes = [(k + 1, '', conv(t)) for k, t in enumerate(re.findall(r"^\s*'(.*)',?$", body, re.M))]
    h = render('CD', notes, 'Listing ' + no, file, os.path.join(HERE, 'png', f'call_{no}.png'))
    print(no, len(notes), round(h, 2))
