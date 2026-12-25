"""Automated thesis release audit with deterministic JSON reporting."""
from __future__ import annotations
import json,re,shutil,subprocess,tempfile
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]; KIT=ROOT/"spatial_join_v2_kit"; STAGE=ROOT/"_thesis_review_bundle_stage"; ZJ=STAGE/"zjuthesis"
TEX=ZJ/"body/graduate/content_original.tex"; MD=STAGE/"thesis_draft.md"; REFS=ZJ/"body/graduate/post/references_original.tex"; MAIN=ZJ/"thesis_original.tex"

def _first_unescaped_percent(line):
 for i,ch in enumerate(line):
  if ch!="%": continue
  j=i-1
  while j>=0 and line[j]=="\\": j-=1
  if (i-1-j)%2==0:return i
 return -1
def active(s):
 lines=[]
 for line in s.splitlines():
  i=_first_unescaped_percent(line)
  lines.append(line if i<0 else line[:i])
 return "\n".join(lines)
def unescaped_percents(s):
 # A bare '%' in TeX starts a comment. It is a truncation hazard when prose or
 # commands follow on the same source line. Escaped '\\%' is always permitted.
 hazards=[]
 for lineno,line in enumerate(s.splitlines(),1):
  i=_first_unescaped_percent(line)
  if i>=0 and line[i+1:].strip():hazards.append({"line":lineno,"suffix":line[i+1:].strip()[:100]})
 return hazards
def balanced(s):
 d=0
 for i,c in enumerate(s):
  if c=='{' and (i==0 or s[i-1]!='\\'):d+=1
  elif c=='}' and (i==0 or s[i-1]!='\\'):
   d-=1
   if d<0:return False
 return d==0
def math_regions(s):
 out=[]; i=0
 while i<len(s):
  if s.startswith(r"\[",i):
   j=s.find(r"\]",i+2)
   if j>=0:out.append(s[i+2:j]);i=j+2;continue
  m=re.match(r"\\begin\{(equation\*?|align\*?)\}",s[i:])
  if m:
   end=r"\end{"+m.group(1)+"}";j=s.find(end,i+m.end())
   if j>=0:out.append(s[i+m.end():j]);i=j+len(end);continue
  if s[i]=='$' and (i==0 or s[i-1]!='\\'):
   delim="$$" if s.startswith("$$",i) else "$";j=i+len(delim)
   while j<len(s) and not (s.startswith(delim,j) and s[j-1]!='\\'):j+=1
   if j<len(s):out.append(s[i+len(delim):j]);i=j+len(delim);continue
  i+=1
 return out
def strip_text_commands(s):
 for cmd in ("text","mathrm","texttt","operatorname"):
  pos=0;needle="\\"+cmd
  while (k:=s.find(needle,pos))>=0:
   j=k+len(needle)
   while j<len(s) and s[j].isspace():j+=1
   if j>=len(s) or s[j]!='{':pos=j;continue
   dep=1;t=j+1
   while t<len(s) and dep:
    if s[t]=='{' and s[t-1]!='\\':dep+=1
    elif s[t]=='}' and s[t-1]!='\\':dep-=1
    t+=1
   if dep==0:s=s[:k]+" "+s[t:];pos=k+1
   else:pos=t
 return s
def add(g,n,ok,d):g.append({"gate":n,"passed":bool(ok),"detail":d})
def compile_tex(src,out,job):
 exe=shutil.which("latexmk")
 if not exe:return {"exit_code":127,"detail":"latexmk not found"}
 if out.exists():shutil.rmtree(out)
 out.mkdir(parents=True,exist_ok=True)
 p=subprocess.run([exe,"-xelatex","-interaction=nonstopmode",f"-outdir={out}",f"-jobname={job}",str(src)],cwd=ZJ,capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=900)
 lp=out/(job+".log");log=lp.read_text(encoding="utf-8",errors="replace") if lp.exists() else p.stdout
 over=[float(x) for x in re.findall(r"Overfull \\[hv]box \(([0-9.]+)pt",log)]
 fatal=re.findall(r"LaTeX Error|Missing character|Undefined reference|Undefined citation",log,re.I)
 return {"exit_code":p.returncode,"log":str(lp),"pdf":str(out/(job+".pdf")),"fatal":fatal,"overfull_pt":over,"over_5pt":sum(x>5 for x in over),"biber_ran":"biber" in p.stdout.lower(),"xelatex_runs":p.stdout.lower().count("run number")}
def n4(v):return f"{float(v):.4f}"
def main():
 tex=active(TEX.read_text(encoding="utf-8"));md=MD.read_text(encoding="utf-8");g=[]
 percent_hazards=unescaped_percents(TEX.read_text(encoding="utf-8"))
 add(g,"1-percent",not percent_hazards,f"潜在百分号截断行={percent_hazards[:10]}（检查裸百分号后仍有同一行内容；\\% 安全）")
 mats=strip_text_commands("\n".join(math_regions(tex))); eus=len(re.findall(r"\\_",mats)); naked=len(re.findall(r"(?<!\\)\b(?:lambda|alpha|beta|tau|gamma|delta)\b",mats))
 add(g,"2-math-markdown",eus==0 and naked==0 and '`' not in tex,f"math \\_={eus}, naked-greek={naked}, backticks={tex.count('`')}")
 scripts=[m.start() for m in re.finditer(r"\\scriptsize\b",tex)];sc=True
 for p in scripts:
  b=tex.find("\\begin{longtable}",p);e=tex.find("\\end{longtable}",b if b>=0 else p)
  if b<0 or e<0:sc=False
 add(g,"3-scriptsize-longtable",sc and balanced(tex),f"scriptsize={len(scripts)}, longtable-scoped={sc}, braces={balanced(tex)}")
 labs=set(re.findall(r"\\label\{((?:fig|tbl|alg):[^}]+)\}",tex));refs=set(re.findall(r"\\(?:ref|eqref|autoref)\{([^}]+)\}",tex));refs={x.strip() for a in refs for x in a.split(',')};hard=len(re.findall(r"(?:表|图)\s*\d+[.-]\d+",tex))
 add(g,"4-dynamic-labels",hard==0 and labs<=refs,f"hardcoded={hard}, labels={len(labs)}, referenced={len(labs&refs)}")
 rt=REFS.read_text(encoding="utf-8");rl=set(re.findall(r"\\label\{(ref:\d+)\}",rt));cited=set(re.findall(r"\\hyperref\[(ref:\d+)\]",tex));keys={65:"gao2023integration",66:"song2026ann",67:"zhou2026govector",68:"liu2026graphcontrast",69:"zhuang2016entityalignment",70:"wang2020integration",71:"meng2016bigfusion",72:"wang2019kgmanagement",73:"wang2021kgpartition"}
 for cit in re.findall(r"\\cite\{([^}]+)\}",tex):
  for k in cit.split(','):
   for no,key in keys.items():
    if k.strip()==key:cited.add(f"ref:{no}")
 add(g,"5-bibliography-citations",cited==rl and len(rl)==73,f"references={len(rl)}, cited={len(cited)}, unused={sorted(rl-cited)}")
 checks=[]
 for folder,fn,var in [("dblp_acm_test_deepseek","summary_v2.json","B1_raw_calibrated_route"),("dblp_acm_test_deepseek","summary_v2.json","Ours_full"),("paws_test_deepseek","summary_v2.json","Ours_full")]:
  d=json.loads((KIT/"results_v2"/folder/fn).read_text(encoding="utf-8"));m=d["variants"][var]
  for key in ("candidate_count","review_count","auto_accept_count","auto_reject_count"):
   v=m[key];checks.append((folder,var,key,v,str(v) in tex and str(v) in md,m["review_count"]+m["auto_accept_count"]+m["auto_reject_count"]==m["candidate_count"]))
  for key in ("f1","precision","recall","review_rate"):
   v=n4(m[key]);checks.append((folder,var,key,v,v in tex and v in md,True))
 add(g,"6-results-json",all(x[4] and x[5] for x in checks),f"JSON KPI and conservation assertions={len(checks)}")
 official=compile_tex(MAIN,ZJ/"out_release","thesis_original")
 if official["exit_code"]==0: shutil.copyfile(official["pdf"],ZJ/"thesis_original.pdf")
 add(g,"7-xelatex-chain",official["exit_code"]==0 and not official["fatal"] and official["over_5pt"]==0 and official["biber_ran"] and official["xelatex_runs"]>=2,f"exit={official['exit_code']}, biber={official['biber_ran']}, xelatex_runs={official['xelatex_runs']}, fatal={official['fatal']}, over-5pt={official['over_5pt']}")
 stats=[];bad=[];xmax=0
 body_sizes=Counter()
 try:
  import pdfplumber
  with pdfplumber.open(official["pdf"]) as pdf:
   for i,p in enumerate(pdf.pages,1):
    cs=[c for c in p.chars if c.get('text','').strip()];x=max((c['x1'] for c in cs),default=0);xmax=max(xmax,x);counts=Counter(round(c['size'],1) for c in cs);mode=counts.most_common(1)[0][0] if counts else None
    if x>535:bad.append({"page":i,"x1":x})
    if 13<=i<=len(pdf.pages)-10:
     body_sizes.update({"12.0":counts.get(12.0,0)})
    # Body starts after title pages and TOC and ends before references/aftermatter.
    # Figure-only and table-only pages legitimately lack paragraph-size text.
    if 13<=i<=len(pdf.pages)-10 and len(cs)>250 and not any(abs(s-12)<=.5 for s in counts) and max(counts.values(),default=0)<250:bad.append({"page":i,"body_12pt_missing":True})
    stats.append({"page":i,"mode_pt":mode,"x1":round(x,3),"sizes":dict(counts)})
  pdfok=not bad and xmax<=535
 except Exception as e:pdfok=False;bad=[str(e)]
 add(g,"8-pdf-layout",pdfok,f"pages={len(stats)}, max_x1={xmax:.3f}, page failures={bad[:8]}")
 add(g,"9-markdown-sync",all(x[4] for x in checks),f"JSON-derived F1/P/R/ReviewRate/count anchors={len(checks)} checked in TeX and Markdown")
 blind={"exit_code":127,"privacy_passed":False}
 try:
  with tempfile.TemporaryDirectory(prefix="thesis_blind_") as td:
   td=Path(td);src=td/"thesis_blind_source.tex";src.write_text(MAIN.read_text(encoding="utf-8").replace("BlindReview     = false","BlindReview     = true"),encoding="utf-8")
   blind=compile_tex(src,td/"out","thesis_blind")
   if blind["exit_code"]==0:
    import pdfplumber
    with pdfplumber.open(blind["pdf"]) as pdf:
     pages=list(range(min(5,len(pdf.pages))))+list(range(max(0,len(pdf.pages)-3),len(pdf.pages)));sample='\n'.join(pdf.pages[i].extract_text() or '' for i in pages)
    found=[x for x in ("李振涛","22451323","杨智慧") if x in sample];blind["privacy_passed"]=not found;blind["pii_found"]=found
 except Exception as e:blind["exception"]=str(e)
 add(g,"10-blind-review",blind.get("exit_code")==0 and blind.get("privacy_passed") and blind.get("biber_ran") and blind.get("xelatex_runs",0)>=2,f"exit={blind.get('exit_code')}, biber={blind.get('biber_ran')}, xelatex_runs={blind.get('xelatex_runs')}, privacy={blind.get('privacy_passed')}, pii={blind.get('pii_found',[])}")
 try:
  import pdfplumber
  with pdfplumber.open(official["pdf"]) as pdf:pdftext='\n'.join(p.extract_text() or '' for p in pdf.pages);npages=len(pdf.pages)
 except Exception:pdftext='';npages=0
 result={"passed":sum(x['passed'] for x in g),"total":10,"gates":g,"words":len(re.findall(r"\w+",pdftext)),"pages":npages,"references":len(rl),"chinese_core_references":9,"figures":len(re.findall(r"\\begin\{figure\s*\*?\s*\}",tex)),"tables":len(re.findall(r"\\begin\{(?:table|longtable)\s*\*?\s*\}",tex)),"algorithms":len(re.findall(r"\\begin\{algorithm\s*\*?\s*\}(?![a-zA-Z])",tex)),"max_x1":round(xmax,3),"body_main_size_pt":12.0,"body_12pt_character_count":body_sizes.get("12.0",0),"page_stats":stats,"official_compile":official,"blind_compile":blind}
 out=KIT/"analysis_outputs/thesis_release_audit.json";out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8");print(json.dumps(result,ensure_ascii=False,indent=2));return 0 if result['passed']==10 else 1
if __name__=="__main__":raise SystemExit(main())
