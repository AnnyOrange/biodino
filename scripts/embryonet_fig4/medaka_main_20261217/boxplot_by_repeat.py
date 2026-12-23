"""Rebuild Office-editable box plots with repeat-design background bands."""
import csv,math,statistics as st,zipfile,shutil
import numpy as np
from pathlib import Path
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape
from fontTools.ttLib import TTFont
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.misc.transform import Transform
from pptx import Presentation
from pptx.util import Pt
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN,MSO_ANCHOR
from pptx.enum.dml import MSO_LINE_DASH_STYLE
import cairosvg
O=Path(__file__).resolve().parents[3]/'outputs/00_reports/fig4/embryonet'
A=O/'medaka_main_20261217'
fonts=[TTFont(Path.home()/'.local/share/fonts/fig3-arial'/fn) for fn in ('Arial.TTF','Arialbd.TTF')]
raw=list(csv.DictReader((A/'per_run.csv').open()))
src=list(csv.DictReader((A/'summary.csv').open()))
assert len(raw)==34 and all(r['mask']=='released' for r in raw) and all(r['n']=='19414' for r in src)
stats=[];keys=['accuracy','macro_f1'];names=['Accuracy','Macro-F1']
for m in keys:
 for p,n,k in zip([25,50,75,100],[152,305,459,611],[10,10,10,3]):
  vs=[float(r[m])*100 for r in raw if r['pct']==str(p) and r['model']=='BioPano-7B']
  r=next(r for r in src if r['metric']==m and r['pct']==str(p))
  ref=next(float(r[m])*100 for r in raw if r['model']=='EmbryoNet')
  avg,sd=st.mean(vs),st.stdev(vs)
  assert len(vs)==k and all(abs(float(r[f])*100-v)<1e-10 for f,v in [('mean',avg),('sd',sd),('baseline',ref)])
  stats.append(dict(metric=m,pct=p,embryos=n,n=k,mean=avg,sd=sd,low=avg-sd,high=avg+sd,EmbryoNet=ref))
palettes=[('01_blue_orange','#006C91','#C2501D'),('02_teal_berry','#00786F','#AE3668'),
 ('03_indigo_gold','#4959A2','#AD6600'),('04_pine_violet','#217451','#83459F'),
 ('05_navy_coral','#203F66','#D34D47'),('06_sky_umber','#197CAB','#915431')]
W,H=800,564
L,R=85,718;top,bottom=76,464
ink='#223245';sub='#536679'
def y(v): return bottom-(v-56)*(bottom-top)/40.5
def shade(c,amt):
 return '#'+''.join(f'{round(int(c[i:i+2],16)*(1-amt)+255*amt):02x}' for i in [1,3,5])
def rgb(c):return RGBColor.from_string(c[1:])
def svgtext(s,x,y,sz,c,bold,angle):
 f=fonts[bold];gs=f.getGlyphSet();sc=sz/f['head'].unitsPerEm
 glyphs=[f.getBestCmap()[ord(ch)] for ch in s];width=sum(gs[g].width for g in glyphs)
 tr=Transform().translate(x,y).rotate(math.radians(angle)).scale(sc,-sc).translate(-width/2,-f['glyf']['H'].yMax/2)
 pen=SVGPathPen(gs,ntos=lambda v:str(round(v,3)))
 for g in glyphs:
  gs[g].draw(TransformPen(pen,tr));tr=tr.translate(gs[g].width,0)
 return f'<path fill="{c}" d="{pen.getCommands()}"/>',width*sc
prs=Presentation();scale=1.12
def unit(n):return Pt(n*scale)
prs.slide_width=unit(W);prs.slide_height=unit(H)
prs.core_properties.title='Medaka  |  BioPano-7B and EmbryoNet  |  Box plots'
class Graph:
 def __init__(self,tag,c1,c2):
  self.tag=tag;self.c=[c1,c2]
  self.slide=prs.slides.add_slide(prs.slide_layouts[6]);self.slide._element.cSld.set('name',tag)
  self.svg=[];self.note='Chart'
 def line(self,x1,y1,x2,y2,c,lw=1,dashed=False):
  q=self.slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,unit(x1),unit(y1),unit(x2),unit(y2))
  q.line.width=unit(lw);q.line.color.rgb=rgb(c);q.name=self.note
  if dashed:q.line.dash_style=MSO_LINE_DASH_STYLE.DASH
  # Render dashes as disjoint filled contours, avoiding Office dash-style conversions.
  dx,dy=x2-x1,y2-y1;length=math.hypot(dx,dy);nx=-dy/length*lw/2;ny=dx/length*lw/2
  stps=range(0,math.ceil(length),14) if dashed else [0];pts=[]
  for t in stps:
   a=t/length;b=min(length,t+8 if dashed else length)/length
   pts.append('M'+' L'.join(f'{x1+dx*u+nx*v:.3f} {y1+dy*u+ny*v:.3f}' for u,v in [(a,1),(b,1),(b,-1),(a,-1)])+' Z')
  self.svg.append('<path fill="'+c+'" d="'+' '.join(pts)+'"/>')
 def label(self,x,y,s,size=17,c=ink,bold=False,angle=0):
  path,w=svgtext(s,x,y,size,c,bold,angle);self.svg.append(path)
  width=w*1.06+4;height=1.24*size
  q=self.slide.shapes.add_textbox(unit(x-width/2),unit(y-height/2),unit(width),unit(height))
  q.name=s;q.rotation=angle
  tf=q.text_frame;tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0
  tf.word_wrap=False;tf.auto_size=None;tf.vertical_anchor=MSO_ANCHOR.MIDDLE
  p=tf.paragraphs[0];p.alignment=PP_ALIGN.CENTER;p.space_before=p.space_after=0
  p.text=s;p.font.name='Arial';p.font.size=unit(size);p.font.bold=bold;p.font.color.rgb=rgb(c)
 def marker(self,x,y,i,r=7):
  c=self.c[i]
  if i:r*=1.11
  q=self.slide.shapes.add_shape([MSO_SHAPE.OVAL,MSO_SHAPE.DIAMOND][i],unit(x-r),unit(y-r),unit(2*r),unit(2*r))
  q.name=self.note;q.fill.solid();q.fill.fore_color.rgb=rgb(c);q.line.color.rgb=rgb('#FFFFFF');q.line.width=unit(1.6);q.shadow.inherit=False
  b=f'fill="{c}" stroke="white" stroke-width="1.6"'
  self.svg.append(f'<polygon points="{x},{y-r} {x+r},{y} {x},{y+r} {x-r},{y}" {b}/>' if i else f'<circle cx="{x}" cy="{y}" r="{r}" {b}/>')
def svg(w,h,body):
 return f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n{body}\n</svg>'
def render(path,s,scale):
 path.with_suffix('.svg').write_text(s)
 cairosvg.svg2pdf(bytestring=s.encode(),write_to=str(path.with_suffix('.pdf')))
 cairosvg.svg2png(bytestring=s.encode(),write_to=str(path.with_suffix('.png')),scale=scale,background_color='white')

# Both parts use the same numerical scale. Preserve the reference figure's two backgrounds.
B=A/'08_dual_axis_sd'
P=B/'boxplot_export'
P.mkdir(exist_ok=True)
centres=[182,330,478,626]
cut=(centres[2]+centres[3])/2
for row in stats:
 m=row['metric'];p=row['pct']
 v=[100*float(a[m]) for a in raw if a['pct']==str(p)]
 a,b,d=np.percentile(v,[25,50,75],method='linear')
 inner=[x for x in v if a-1.5*(d-a)<=x<=d+1.5*(d-a)]
 row.update(q1=a,median=b,q3=d,low=min(inner),high=max(inner),values=v)
class Boxes(Graph):
 def rect(self,x0,y0,x1,y1,fill,c=None,width=0):
  q=self.slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,unit(x0),unit(y0),unit(x1-x0),unit(y1-y0))
  q.name=self.note;q.fill.solid();q.fill.fore_color.rgb=rgb(fill);q.shadow.inherit=False
  q.line.fill.background()
  if c:
   q.line.color.rgb=rgb(c); q.line.width=unit(width)
  self.svg.append(f'<rect x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}" fill="{fill}" stroke="{c or "none"}" stroke-width="{width}"/>')
 def scatter(self,x0,v,c):
  positions=[]
  # Keep each observation at its actual height, staggering only neighbours that collide.
  for k,val in enumerate(sorted(v)):
   h=y(val)
   for dx in (0,6.6,-6.6,13.2,-13.2,19.8,-19.8):
    x=x0+dx
    if all(math.hypot(x-u,h-w)>6.45 for u,w in positions): break
   else: raise ValueError('Insufficient scatter spacing')
   positions.append((x,h))
  for x,h in positions:
   radius=3.18
   q=self.slide.shapes.add_shape(MSO_SHAPE.OVAL,unit(x-radius),unit(h-radius),unit(2*radius),unit(2*radius))
   q.name=self.note;q.fill.solid();q.fill.fore_color.rgb=rgb(c);q.shadow.inherit=False
   q.line.color.rgb=rgb('#FFFFFF');q.line.width=unit(.45)
   self.svg.append(f'<circle cx="{x}" cy="{h}" r="{radius}" fill="{c}" stroke="white" stroke-width=".45"/>')
 def plot(self):
  self.note='Random subset draws';self.rect(L,top,cut,bottom,'#E7EDF9')
  self.note='Training seeds';self.rect(cut,top,R,bottom,'#E3F1D9')
  self.note='Legend'
  for i,x in enumerate([100,354]):
   self.marker(x,23,i,6.9)
   self.label(x+107,23,'BioPano '+names[i],18.6,ink)
  self.line(585,23,620,23,ink,2.3,True);self.label(685,23,'EmbryoNet',18.6)
  self.label((L+cut)/2,58,'10 random subsets per budget',15.4,'#405474',True)
  self.label((cut+R)/2,58,'3 training seeds',15.4,'#426044',True)
  for v in range(60,96,5):
   h=y(v);self.note='Grid';self.line(L,h,R,h,'#D7DFE5',.82)
   for i,(x,d) in enumerate(((L,-1),(R,1))):
    self.line(x,h,x+d*6,h,self.c[i],1.3);self.label(x+d*24,h,str(v),17.4,self.c[i])
  for i,x in enumerate([L,R]):
   self.note=names[i]+' axis';self.line(x,top,x,bottom,self.c[i],1.35)
   self.label(23 if not i else 778,(top+bottom)/2,names[i]+' (%)',19.8,self.c[i],True,-90 if not i else 90)
  self.note='Budget';self.line(L,bottom,R,bottom,ink,1.35)
  for x,r in zip(centres,stats[:4]):
   self.line(x,bottom,x,bottom+6,ink,1.4)
   self.label(x,486,str(r['pct'])+'%',18.5,ink)
   self.label(x,508,str(r['embryos']),17.8,ink)
  self.label(400,541,'Training budget (% and number of embryos)',19)
  for i,c in enumerate(self.c):
   ref=stats[4*i]['EmbryoNet'];self.note='EmbryoNet '+names[i]
   self.line(140,y(ref),R,y(ref),shade(c,.07),2.05,True)
   self.label(112,y(ref),f'{ref:.2f}',16.3,c,True)
  for i,c in enumerate(self.c):
   fill=('#C6E7F0','#FADBC7')[i] if self.tag.startswith('01') else shade(c,.78)
   for j,r in enumerate(stats[4*i:4*i+4]):
    x=centres[j]+(-28 if i==0 else 25)
    a,b=y(r['q3']),y(r['q1'])
    key=f"{names[i]} {r['pct']}%"
    self.note=key+' whiskers'
    for v,h in [(r['high'],a),(r['low'],b)]:
     self.line(x,y(v),x,h,c,1.65);self.line(x-8.5,y(v),x+8.5,y(v),c,1.65)
    self.note=key+' IQR'
    self.rect(x-14,a,x+14,b,fill,c,1.8)
    self.note=key+' median';self.line(x-14,y(r['median']),x+14,y(r['median']),c,2.15)
    self.note=key+' mean';self.marker(x,y(r['mean']),i,5.2)
    self.note=key+' observed';self.scatter(x+26,r['values'],shade(c,.07))
  return '\n'.join(self.svg)
cards=[]
for j,(tag,c1,c2) in enumerate(palettes):
 g=Boxes(tag,c1,c2);parts=g.plot()
 render(P/tag,svg(W,H,parts),3)
 xx=24+(W+34)*(j%2);yy=24+(H+73)*(j//2)
 header=svgtext(tag.replace('_',' ').title(),W/2,23,21,ink,True,0)[0]
 cards.append(f'<g transform="translate({xx} {yy})"><rect x="0" y="0" width="{W}" height="43" fill="#F0F4F7"/>{header}<g transform="translate(0 46)">{parts}</g></g>')
render(P/'palette_overview',svg(2*W+82,3*(H+73)+20,''.join(cards)),1)
prs.save(P/'Medaka_boxplots_editable.pptx')
check=Presentation(P/'Medaka_boxplots_editable.pptx')
assert len(check.slides)==6
for slide,(tag,_,_) in zip(check.slides,palettes):
 root=ET.parse(P/(tag+'.svg')).getroot()
 assert all(q.tag.split('}')[-1] in ('svg','path','circle','rect','polygon') for q in root.iter())
 assert len(root.findall('{*}rect'))==10 and len(root.findall('{*}circle'))==71
 for suffix,count in [(' IQR',8),(' median',8),(' mean',8),(' observed',66)]:
  assert sum(q.name.endswith(suffix) for q in slide.shapes)==count
with zipfile.ZipFile(P/'Medaka_boxplots_editable.pptx') as z:
 assert z.testzip() is None and not any(n.startswith('ppt/media/') for n in z.namelist())
with (P/'boxplot_percent.csv').open('w') as f:
 fields=['metric','pct','embryos','n','mean','sd','low','q1','median','q3','high','EmbryoNet']
 w=csv.DictWriter(f,fields,extrasaction='ignore');w.writeheader();w.writerows(stats)
shutil.copyfile(A/'per_run.csv',P/'per_run.csv')
print('Checked',len(check.slides),'slides;',len(check.slides[0].shapes),'elements per slide.')
(P/'README.md').write_text("""# Medaka · 以底色区分重复实验的双轴箱线图

六套配色共用同一份数据。01 是蓝橙版，palette_overview 用于比较配色。单图 SVG 只含矢量形状，文字已转轮廓。Medaka_boxplots_editable.pptx 内的文字和各个图形可以独立编辑。原有折线版保存在 previous_mean_sd 子目录。

沿用 19,414 个明确发布标签的测试目标。左轴为 Accuracy，右轴为 Macro-F1，两轴刻度一致。BioPano 指 BioPano-7B。每档左箱为 Accuracy，右箱为 Macro-F1。两条同色虚线分别标记统一协议下固定 EmbryoNet 模型的重评分数 86.27% 和 83.32%。

浅蓝区域中，25%、50%、75% 各为 10 次训练子集抽样。浅绿区域中，100% 为相同 611 枚训练胚胎上的 3 个训练种子（17、23、42）。箱体为线性插值的第 25 至 75 百分位数，横线为中位数，须延伸至 1.5 倍四分位距范围内的最远观测值。白边圆点和菱形表示均值，旁边小点是各次拟合，所有原始分数均保留。两区的变异来源不同，100% 只有三个观测值，箱体仅作描述。

## Suggested legend

Box plots show BioPano-7B accuracy (left axis) and macro-F1 (right axis) on 19,414 labelled embryo images. Light blue indicates ten random training subsets per budget. Light green indicates three training seeds using the full set of 611 embryos. Small points show individual fits. Boxes span the interquartile range, horizontal lines denote medians and whiskers extend to the most extreme values within 1.5 times the interquartile range. White-edged circles and diamonds indicate means. Dashed lines show the corresponding scores of the released EmbryoNet model re-evaluated under the same image-level protocol.
""")
# Archive the previous line-chart files only if byte-identical to the previous release.
old=B/'previous_mean_sd'
if not old.exists():
 with zipfile.ZipFile(O/'medaka_19414_dual_axis_sd.zip') as z:
  files=[B/k for k in z.namelist() if Path(k).name==k]
  assert len(files)==25 and all(f.read_bytes()==z.read(f.name) for f in files)
 old.mkdir()
 for f in files:f.rename(old/f.name)
deliver=list(P.iterdir())
for f in deliver:f.replace(B/f.name)
P.rmdir()
dest=O/'medaka_19414_boxplots.zip'
with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
 for f in sorted(deliver):z.write(B/f.name,f.name)
with zipfile.ZipFile(dest) as z:assert z.testzip() is None
