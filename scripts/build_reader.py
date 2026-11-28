"""Build the hosted reader: one page per part inside a real documentation shell.

Pandoc's standalone HTML is a bare document. This renders each part as a body
fragment and wraps it in a shell with a persistent chapter sidebar, type-to-filter
navigation, and a theme that follows the viewer.

    python scripts/build_reader.py      # writes build/reader/
"""
from __future__ import annotations

import html
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "build" / "ML-Interview-Book.md"
OUT = ROOT / "build" / "reader"
FIGS = ROOT / "docs" / "assets" / "figures"
ANIM = ROOT / "docs" / "assets" / "anim"
MATHJAX = "https://cdnjs.cloudflare.com/ajax/libs/mathjax/3.2.2/es5/tex-mml-chtml.min.js"

CSS = """
:root{
  --ink:#16181d; --ink-2:#3d434f; --ink-3:#6b7280;
  --ground:#fbfaf8; --surface:#ffffff; --rail:#f3f1ed;
  --line:#e2ded6; --line-2:#cfcabf;
  --accent:#8a5a1f; --accent-soft:#f0e6d6;
  --code-bg:#f5f3ef;
}
@media (prefers-color-scheme: dark){
  :root:not([data-theme="light"]){
    --ink:#e8e6e1; --ink-2:#b3b0a8; --ink-3:#85827b;
    --ground:#14151a; --surface:#191b21; --rail:#101116;
    --line:#2a2d36; --line-2:#3b3f4a;
    --accent:#d9a45b; --accent-soft:#2b2318;
    --code-bg:#1d1f26;
  }
}
:root[data-theme="dark"]{
  --ink:#e8e6e1; --ink-2:#b3b0a8; --ink-3:#85827b;
  --ground:#14151a; --surface:#191b21; --rail:#101116;
  --line:#2a2d36; --line-2:#3b3f4a;
  --accent:#d9a45b; --accent-soft:#2b2318;
  --code-bg:#1d1f26;
}
*{box-sizing:border-box}
body{
  margin:0; background:var(--ground); color:var(--ink);
  font-family:"Source Serif 4",Georgia,"Times New Roman",serif;
  font-size:1.0625rem; line-height:1.66;
  -webkit-font-smoothing:antialiased;
}
.shell{display:grid; grid-template-columns:20rem minmax(0,1fr); min-height:100%}
.shell.hid{grid-template-columns:0 minmax(0,1fr)}
.shell.hid .rail{display:none}
/* ---- sidebar ---- */
.rail{
  background:var(--rail); border-right:1px solid var(--line);
  position:sticky; top:env(safe-area-inset-top,0px);
  height:100vh; overflow-y:auto; overscroll-behavior:contain;
  font-family:"IBM Plex Sans",system-ui,sans-serif; font-size:.8125rem;
}
.rail-inner{padding:1.25rem 1rem 3rem}
.brand{display:block; text-decoration:none; color:var(--ink); margin-bottom:.25rem}
.brand b{display:block; font-size:.9375rem; font-weight:600; letter-spacing:-.01em}
.brand span{display:block; color:var(--ink-3); font-size:.75rem; margin-top:.15rem}
.filter{
  width:100%; margin:.9rem 0 .4rem; padding:.45rem .6rem;
  font:inherit; color:var(--ink); background:var(--surface);
  border:1px solid var(--line-2); border-radius:5px;
}
.filter:focus{outline:2px solid var(--accent); outline-offset:1px}
.count{color:var(--ink-3); font-size:.6875rem; margin:0 0 .8rem}
.rail nav ol{list-style:none; margin:0; padding:0}
.part{margin-bottom:.15rem}
.part > summary{
  cursor:pointer; list-style:none; color:var(--ink-2);
  font-weight:600; font-size:.75rem; letter-spacing:.05em; text-transform:uppercase;
  padding:.4rem .3rem .4rem 1.1rem; border-radius:4px; position:relative;
  display:flex; align-items:baseline; gap:.5rem;
}
.part > summary::-webkit-details-marker{display:none}
.part > summary::before{
  content:""; position:absolute; left:.25rem; top:.72rem;
  border:3.5px solid transparent; border-left-color:var(--ink-3);
  transition:transform .12s ease; transform-origin:1.5px 50%;
}
.part[open] > summary::before{transform:rotate(90deg)}
.part > summary:hover{background:var(--surface); color:var(--accent)}
.part > summary .n{
  margin-left:auto; font-size:.6875rem; font-weight:400;
  letter-spacing:0; color:var(--ink-3); font-variant-numeric:tabular-nums;
}
.part ol{border-left:1px solid var(--line); margin:.1rem 0 .5rem .55rem}
.part li a{
  display:block; text-decoration:none; color:var(--ink-2);
  padding:.22rem .55rem; margin-left:-1px; border-left:2px solid transparent;
  line-height:1.35;
}
.part li a:hover{color:var(--ink); background:var(--surface)}
.part li a[aria-current="page"]{color:var(--accent); border-left-color:var(--accent); font-weight:600}
/* ---- main ---- */
main{min-width:0}
.bar{
  display:flex; gap:.85rem; align-items:center;
  position:sticky; top:env(safe-area-inset-top,0px); z-index:20;
  padding:.5rem 1rem;
  background:var(--ground); border-bottom:1px solid var(--line);
  font-family:"IBM Plex Sans",system-ui,sans-serif;
}
.bar button{
  font:inherit; font-size:.8125rem; padding:.35rem .65rem; cursor:pointer;
  display:inline-flex; align-items:center; gap:.45rem;
  color:var(--ink); background:var(--surface);
  border:1px solid var(--line-2); border-radius:5px;
}
.bar button:hover{border-color:var(--accent); color:var(--accent)}
.bar button:focus-visible{outline:2px solid var(--accent); outline-offset:1px}
.bar .ic{width:13px; height:9px; position:relative; display:inline-block}
.bar .ic::before,.bar .ic::after{
  content:""; position:absolute; left:0; right:0; height:1.5px; background:currentColor;
}
.bar .ic::before{top:0; box-shadow:0 3.75px 0 currentColor}
.bar .ic::after{bottom:0}
.where{
  color:var(--ink-3); font-size:.8125rem; overflow:hidden;
  text-overflow:ellipsis; white-space:nowrap;
}
/* Prose stays at a readable measure; code, tables and figures break out of it,
   because a line like `x = x.view(B, T, H, d_head).transpose(1, 2)  # (B,H,T,d)`
   does not fit in 44rem and scrolling every block is miserable. */
article{
  display:grid;
  grid-template-columns:1fr min(44rem,100%) 1fr;
  padding:3rem 2rem 6rem;
  column-gap:0;
}
article > *{grid-column:2; min-width:0}
article > pre,
article > .table-wrap,
article > img,
article > figure,
article > .landing-parts{
  grid-column:1/-1;
  width:min(72rem,100%);
  justify-self:start;
}
article > *:first-child{margin-top:0}
h1,h2,h3,h4{font-family:"IBM Plex Sans",system-ui,sans-serif; line-height:1.22; text-wrap:balance}
h1{font-size:2.1rem; font-weight:600; letter-spacing:-.022em; margin:0 0 2.2rem}
h2{
  font-size:1.5rem; font-weight:600; letter-spacing:-.016em;
  margin:3.6rem 0 1rem; padding-top:1.6rem; border-top:1px solid var(--line);
}
h3{font-size:1.125rem; font-weight:600; margin:2.1rem 0 .7rem}
h4{font-size:.9375rem; font-weight:600; margin:1.5rem 0 .5rem; color:var(--ink-2)}
p{margin:0 0 1.05rem}
a{color:var(--accent); text-underline-offset:2px}
strong{font-weight:600}
ul,ol{margin:0 0 1.05rem; padding-left:1.35rem}
li{margin:.3rem 0}
blockquote{
  margin:1.4rem 0; padding:.85rem 1.1rem;
  background:var(--surface); border:1px solid var(--line);
  border-left:3px solid var(--accent); border-radius:0 5px 5px 0;
  font-size:.96em;
}
blockquote > *:last-child{margin-bottom:0}
code{
  font-family:"IBM Plex Mono",ui-monospace,Menlo,monospace; font-size:.855em;
  background:var(--code-bg); padding:.12em .34em; border-radius:3px;
}
pre{
  background:var(--code-bg); border:1px solid var(--line);
  border-radius:6px; padding:.85rem 1rem; margin:1.3rem 0;
  overflow-x:auto; overscroll-behavior-x:contain;
  font-size:.78rem; line-height:1.5; tab-size:4;
}
pre::-webkit-scrollbar{height:9px}
pre::-webkit-scrollbar-thumb{background:var(--line-2); border-radius:5px}
pre code{background:none; padding:0; font-size:1em}
.table-wrap{overflow-x:auto; margin:1.4rem 0}
table{border-collapse:collapse; width:100%; font-size:.875rem;
  font-family:"IBM Plex Sans",system-ui,sans-serif;
  font-variant-numeric:tabular-nums}
th,td{text-align:left; padding:.5rem .7rem; border-bottom:1px solid var(--line); vertical-align:top}
th{font-weight:600; font-size:.78rem; letter-spacing:.03em; text-transform:uppercase; color:var(--ink-2)}
tbody tr:hover{background:var(--surface)}
img{max-width:100%; height:auto; display:block; margin:1.5rem 0; border:1px solid var(--line); border-radius:5px}
figure.anim{margin:2rem 0; padding:0}
figure.anim video{width:100%; height:auto; display:block; background:#fff;
  border:1px solid var(--line); border-radius:6px}
figure.anim img{margin:0; border-radius:6px}
figure.anim figcaption{margin-top:.65rem; font-size:.84rem; line-height:1.55;
  color:var(--ink-2); max-width:44rem}
figure.anim figcaption strong{color:var(--ink)}
hr{border:0; border-top:1px solid var(--line); margin:2.4rem 0}
mjx-container{overflow-x:auto; overflow-y:hidden; max-width:100%}
#TOC{
  background:var(--surface); border:1px solid var(--line); border-radius:6px;
  padding:1rem 1.2rem; margin:0 0 2.5rem;
  font-family:"IBM Plex Sans",system-ui,sans-serif; font-size:.875rem;
}
#TOC > ul{margin:0; padding-left:1.1rem}
#TOC li{margin:.2rem 0}
.quick{margin:.9rem 0; font-size:.86rem; line-height:2}
.quick b{display:inline-block; min-width:6.5rem; color:var(--ink-3); font-weight:600;
  font-size:.72rem; letter-spacing:.06em; text-transform:uppercase}
.quick a{display:inline-block; padding:.22rem .6rem; margin:0 .25rem .25rem 0;
  border:1px solid var(--line); border-radius:999px; text-decoration:none;
  color:var(--ink); background:var(--surface)}
.quick a:hover{border-color:var(--accent); color:var(--accent)}
.landing-parts{display:grid; gap:.9rem; grid-template-columns:repeat(auto-fill,minmax(15rem,1fr)); margin:2rem 0}
.landing-parts a{
  display:block; text-decoration:none; padding:.9rem 1rem;
  background:var(--surface); border:1px solid var(--line); border-radius:6px;
  font-family:"IBM Plex Sans",system-ui,sans-serif;
}
.landing-parts a:hover{border-color:var(--accent)}
.landing-parts b{display:block; color:var(--ink); font-size:.9375rem; font-weight:600}
.landing-parts span{display:block; color:var(--ink-3); font-size:.78rem; margin-top:.2rem}
@media (max-width:900px){
  .shell,.shell.hid{grid-template-columns:1fr}
  .rail,.shell.hid .rail{display:block;
    position:fixed; inset:0 auto 0 0; width:min(21rem,86vw); z-index:30;
    transform:translateX(-100%); transition:transform .18s ease}
  .rail.open{transform:none}
  .where{display:none}
  article{padding:1.4rem 1rem 4rem; grid-template-columns:1fr}
  article > *, article > pre, article > .table-wrap, article > img{grid-column:1; width:100%}
  h1{font-size:1.7rem}
  h2{font-size:1.3rem}
}
@media (prefers-reduced-motion:reduce){.rail{transition:none}}
.scrim{display:none}
@media (max-width:900px){
  .scrim.on{display:block; position:fixed; inset:0; background:#0008; z-index:25}
}
"""

JS = """
(function(){
  var shell=document.getElementById('shell'), rail=document.getElementById('rail'),
      scrim=document.getElementById('scrim'), btn=document.getElementById('navbtn'),
      label=document.getElementById('navlabel'), f=document.getElementById('filter');
  var phone=function(){return window.matchMedia('(max-width:900px)').matches;};

  function get(k){try{return localStorage.getItem(k);}catch(e){return null;}}
  function set(k,v){try{localStorage.setItem(k,v);}catch(e){}}

  // Desktop: the rail collapses and the choice sticks. Phone: it slides over.
  function paint(){
    var hidden=shell.classList.contains('hid');
    btn.setAttribute('aria-expanded', hidden?'false':'true');
    label.textContent = phone() ? 'Contents' : (hidden?'Show contents':'Hide contents');
  }
  if(get('rail')==='hidden'){shell.classList.add('hid');}
  paint();
  window.addEventListener('resize',paint);

  btn.addEventListener('click',function(){
    if(phone()){
      var open=rail.classList.toggle('open');
      scrim.classList.toggle('on',open);
    }else{
      var hid=shell.classList.toggle('hid');
      set('rail',hid?'hidden':'shown');
      paint();
    }
  });
  function close(){rail.classList.remove('open');scrim.classList.remove('on');}
  scrim.addEventListener('click',close);
  rail.addEventListener('click',function(e){if(e.target.tagName==='A'&&phone())close();});
  document.addEventListener('keydown',function(e){
    if(e.key==='Escape')close();
  });

  // Remember which parts the reader left folded open.
  var openParts=(get('parts')||'').split(',');
  document.querySelectorAll('.part').forEach(function(d){
    if(openParts.indexOf(d.dataset.file)>-1)d.open=true;
    d.addEventListener('toggle',function(){
      var now=[];
      document.querySelectorAll('.part').forEach(function(x){if(x.open)now.push(x.dataset.file);});
      set('parts',now.join(','));
    });
  });

  if(f){
    f.addEventListener('input',function(){
      var q=f.value.trim().toLowerCase();
      document.querySelectorAll('.part').forEach(function(p){
        var any=false;
        p.querySelectorAll('li').forEach(function(li){
          var hit=!q||li.textContent.toLowerCase().indexOf(q)>-1;
          li.hidden=!hit; if(hit)any=true;
        });
        var head=p.querySelector('summary');
        var headHit=!q||head.textContent.toLowerCase().indexOf(q)>-1;
        p.hidden=!(any||headHit);
        if(q){p.open=true; if(headHit)p.querySelectorAll('li').forEach(function(li){li.hidden=false;});}
      });
    });
    document.addEventListener('keydown',function(e){
      if(e.key==='/'&&document.activeElement!==f){
        e.preventDefault();
        shell.classList.remove('hid'); set('rail','shown'); paint();
        if(phone()){rail.classList.add('open');scrim.classList.add('on');}
        f.focus();
      }
    });
  }
  var cur=rail.querySelector('a[aria-current="page"]');
  if(cur&&cur.scrollIntoView)cur.scrollIntoView({block:'center'});
})();
"""


def slug(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", t.lower()).strip("-") or "part"


def main() -> int:
    if not SRC.exists():
        print("run scripts/build_book.py first", file=sys.stderr)
        return 1
    body = SRC.read_text(encoding="utf-8").split("---\n", 2)[-1]

    pieces = re.split(r"^# (.+)$", body, flags=re.M)
    lead = pieces[0]
    parts = [(pieces[i].strip(), pieces[i + 1]) for i in range(1, len(pieces), 2)]
    if lead.strip():
        parts.insert(0, ("Front matter", lead))
    files = [(slug(t) + ".html", t, c) for t, c in parts]

    anchor_of: dict[str, str] = {}
    chapters: dict[str, list[tuple[str, str]]] = {}
    for fname, _t, content in files:
        chapters[fname] = re.findall(r"^## (.+?) \{#([a-z0-9-]+)\}", content, flags=re.M)
        for a in re.findall(r"\{#([a-z0-9-]+)\}", content):
            anchor_of[a] = fname

    total_chapters = sum(len(v) for v in chapters.values())

    def sidebar(active_file: str) -> str:
        """Parts fold with <details> so 128 chapters are not dumped at once."""
        out = ['<nav aria-label="Book contents">']
        for fname, title, _c in files:
            here = fname == active_file
            open_attr = " open" if here else ""
            out.append(f'<details class="part" data-file="{fname}"{open_attr}>')
            out.append(f'<summary>{html.escape(title)}'
                       f'<span class="n">{len(chapters[fname])}</span></summary>')
            out.append("<ol>")
            for ch, anchor in chapters[fname]:
                cur = ' aria-current="page"' if here else ""
                out.append(f'<li><a href="{fname}#{anchor}"{cur}>{html.escape(ch)}</a></li>')
            out.append("</ol></details>")
        out.append("</nav>")
        return "".join(out)

    def shell(title: str, inner: str, active: str, whole: bool = True) -> str:
        """whole=False for index.html, which the host wraps in its own skeleton."""
        top = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
               '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
               if whole else "")
        return top + f"""<title>{html.escape(title)}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&display=swap">
<style>{CSS}</style>
<script src="{MATHJAX}"></script>
{"</head>" if whole else ""}
{"<body>" if whole else ""}
<div class="shell" id="shell">
  <aside class="rail" id="rail"><div class="rail-inner">
    <a class="brand" href="index.html"><b>The ML Interview Book</b>
      <span>{total_chapters} chapters, {len(files)} parts</span></a>
    <input class="filter" id="filter" type="search" placeholder="Filter chapters &nbsp; /" aria-label="Filter chapters">
    <p class="count">Type to filter. Press / anywhere.</p>
    {sidebar(active)}
  </div></aside>
  <main>
    <div class="bar">
      <button id="navbtn" type="button" aria-expanded="true" aria-controls="rail">
        <span class="ic" aria-hidden="true"></span><span id="navlabel">Hide contents</span>
      </button>
      <span class="where">{html.escape(title)}</span>
    </div>
    <article>{inner}</article>
  </main>
</div>
<div class="scrim" id="scrim"></div>
<script>{JS}</script>
""" + ("</body>\n</html>\n" if whole else "")

    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.html"):
        old.unlink()

    def relink(content: str, fname: str) -> str:
        def r(m: re.Match) -> str:
            a = m.group(1)
            tgt = anchor_of.get(a)
            return f"](#{a})" if tgt in (None, fname) else f"]({tgt}#{a})"
        return re.sub(r"\]\(#([a-z0-9-]+)\)", r, content)

    tmp = OUT / "_t.md"
    for fname, title, content in files:
        tmp.write_text(relink(content, fname), encoding="utf-8")
        frag = subprocess.run(
            ["pandoc", str(tmp), "--from",
             "markdown+tex_math_dollars+pipe_tables+fenced_code_blocks+backtick_code_blocks+raw_html",
             "--to", "html", "--standalone",
             "--template", str(ROOT / "scripts" / "frag.template"),
             f"--mathjax={MATHJAX}", "--highlight-style", "tango"],
            check=True, capture_output=True, text=True, cwd=ROOT).stdout
        frag = re.sub(r'src="(?:[^"]*/)?([^"/]+\.(?:png|jpg|jpeg|gif|svg))"', r'src="figures/\1"', frag)
        # animations: the clip, its poster, and the "still frames" link
        frag = re.sub(r'src="(?:[^"]*/)?([^"/]+\.mp4)"', r'src="anim/\1"', frag)
        frag = re.sub(r'poster="(?:[^"]*/)?([^"/]+\.png)"', r'poster="figures/\1"', frag)
        frag = re.sub(r'href="(?:[^"]*/)?assets/figures/([^"/]+\.png)"', r'href="figures/\1"', frag)
        frag = re.sub(r"(<table[\s\S]*?</table>)", r'<div class="table-wrap">\1</div>', frag)
        page = shell(f"{title} | The ML Interview Book", f"<h1>{html.escape(title)}</h1>\n" + frag, fname)
        (OUT / fname).write_text(page, encoding="utf-8")
        print(f"  {fname}  {(OUT/fname).stat().st_size/1e6:.2f} MB")

    cards = "".join(
        f'<a href="{f}"><b>{html.escape(t)}</b>'
        f'<span>{len(chapters[f])} chapter{"s" if len(chapters[f]) != 1 else ""}</span></a>'
        for f, t, _ in files)
    # Deep links into a part page are not addressable from outside the artifact,
    # so anything worth reaching in one click has to be on the landing page.
    def quick(label: str, anchor: str) -> str:
        target = anchor_of.get(anchor)
        return f'<a href="{target}#{anchor}">{html.escape(label)}</a>' if target else ""

    loops = [("Verkada", "part22-live-loops-01-verkada"),
             ("Anduril", "part22-live-loops-02-anduril"),
             ("Uber Maps", "part22-live-loops-03-uber-maps"),
             ("Niantic Spatial", "part22-live-loops-04-niantic-spatial"),
             ("Applied Intuition", "part22-live-loops-05-applied-intuition"),
             ("GM Embodied AI", "part22-live-loops-06-gm-embodied-ai")]
    entries = [("Start here", "book-start-here"), ("Concept index", "book-concept-index")]
    quick_rows = ""
    entry_links = " ".join(quick(l, a) for l, a in entries if quick(l, a))
    if entry_links:
        quick_rows += f'<p class="quick"><b>Start</b> {entry_links}</p>'
    loop_links = " ".join(quick(l, a) for l, a in loops if quick(l, a))
    if loop_links:
        quick_rows += f'<p class="quick"><b>Live loops</b> {loop_links}</p>'

    landing = f"""<h1>The ML Interview Book</h1>
<p>From first principles to the frontier, for staff-level ML interviews.
{total_chapters} chapters across {len(files)} parts: the mathematics, from-scratch
implementations with every tensor shape written down, the systems trade-offs, ML
system design, and what companies actually published about how they built it.</p>
{quick_rows}
<p>Use the sidebar to jump to any chapter. Press <code>/</code> to filter by name.</p>
<div class="landing-parts">{cards}</div>"""
    (OUT / "index.html").write_text(
        shell("The ML Interview Book", landing, "", whole=False), encoding="utf-8")
    tmp.unlink()

    figs = OUT / "figures"
    figs.mkdir(exist_ok=True)
    for p in FIGS.glob("*.png"):
        shutil.copy(p, figs / p.name)

    # The <video> sources sit beside the pages, same as the posters.
    anims = OUT / "anim"
    anims.mkdir(exist_ok=True)
    n_anim = 0
    for p in ANIM.glob("*.mp4"):
        shutil.copy(p, anims / p.name)
        n_anim += 1

    big = max((f.stat().st_size, f.name) for f in OUT.glob("*.html"))
    print(f"\n{len(files)+1} pages, {len(list(figs.iterdir()))} figures, {n_anim} animations")
    print(f"largest page {big[0]/1e6:.2f} MB ({big[1]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
