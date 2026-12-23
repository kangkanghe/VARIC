"""Word count by part from the compiled PDF-independent sources: text (tex) + reference list (bbl)."""
import re,subprocess,os,sys
L='/home/hek/Documents/越野路径规划/latex/'
t=open(L+'manuscript.tex',encoding='utf-8').read(); t=re.sub(r'(?m)(?<!\\)%.*$','',t)
b=open(L+'refs.bib',encoding='utf-8').read()
def clean(t):
    t=re.sub(r'\\begin\{equation\}.*?\\end\{equation\}',' ',t,flags=re.S)
    t=re.sub(r'\\(includegraphics|label|begin|end|setlength|renewcommand|cmidrule|bibliography\w*)(\[[^]]*\])?(\([^)]*\))?(\{[^}]*\})*',' ',t)
    t=re.sub(r'\\citet\{([^}]*)\}',lambda m:' '.join(['Xx et al 2024']*len(m[1].split(','))),t); t=re.sub(r'\\cite\w*\{([^}]*)\}',lambda m:' '.join(['Xx et al 2024']*len(m[1].split(','))),t)
    t=re.sub(r'\\(eq)?ref\{[^}]*\}','1',t); t=re.sub(r'\$[^$]*\$','x',t); t=re.sub(r'\\[a-zA-Z]+\*?',' ',t); t=re.sub(r'[{}&\\~]',' ',t)
    return len([w for w in t.split() if re.search(r'\w',w)])
P={}
P['abstract']=clean(t[t.index('\\begin{abstract}'):t.index('\\end{abstract}')])
S=[(m.start(),m[1]) for m in re.finditer(r'\\section\*?\{([^}]*)\}',t)]+[(t.index('\\bibliography{'),'END')]
tab=0
for (i,n),(j,_) in zip(S,S[1:]):
    s=t[i:j]; T=''.join(re.findall(r'\\begin\{table\}.*?\\end\{table\}',s,flags=re.S)); tab+=clean(T); C=re.sub(r'\\begin\{table\}.*?\\end\{table\}','',s,flags=re.S); P[n[:40]]=clean(C)
P['tables']=tab
r=0
for e in re.split(r'(?m)^@',b)[1:]:
    f=dict(re.findall(r'(\w+)\s*=\s*\{(.*)\},?\s*$',e,flags=re.M)); a=f.get('author','').replace('{','').replace('}','').split(' and ')
    r+=2*len(a)+len(f.get('title','').split())+len(f.get('journal',f.get('booktitle','')).split())+3+1
P['references']=r; P['n refs']=len(re.findall(r'(?m)^@',b))
for k,v in P.items(): print(f'{v:6d}  {k}')
print('TOTAL',sum(v for k,v in P.items() if k!='n refs'))
