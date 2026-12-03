#!/usr/bin/env python3
"""Strip an HTML snapshot to readable text (scripts/styles removed; Next.js flight chunks decoded separately)."""
import sys, re, html, json
from html.parser import HTMLParser
class P(HTMLParser):
    def __init__(s):
        super().__init__(); s.out=[]; s.skip=0
    def handle_starttag(s,t,a):
        if t in('script','style','noscript','svg'): s.skip+=1
        if t in('p','div','br','li','h1','h2','h3','h4','tr','section'): s.out.append('\n')
    def handle_endtag(s,t):
        if t in('script','style','noscript','svg'): s.skip=max(0,s.skip-1)
    def handle_data(s,d):
        if not s.skip: s.out.append(d)
raw=open(sys.argv[1],encoding='utf-8',errors='replace').read()
p=P(); p.feed(raw)
txt=html.unescape(''.join(p.out))
txt=re.sub(r'[ \t]+',' ',txt); txt=re.sub(r'\n\s*\n+','\n',txt)
print(txt.strip())
