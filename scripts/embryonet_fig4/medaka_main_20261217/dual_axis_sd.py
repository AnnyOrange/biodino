"""Generate Medaka mean ± SD line charts as Office-safe SVG and native PPT shapes."""
import csv,math,statistics as st,zipfile,subprocess,shutil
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
B=A/'08_dual_axis_sd'
B.mkdir(exist_ok=True)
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
with (B/'mean_sd_percent.csv').open('w') as f:
 w=csv.DictWriter(f,list(stats[0]));w.writeheader();w.writerows(stats)
palettes=[('01_blue_orange','#006C91','#C2501D'),('02_teal_berry','#00786F','#AE3668'),
 ('03_indigo_gold','#4959A2','#AD6600'),('04_pine_violet','#217451','#83459F'),
 ('05_navy_coral','#203F66','#D34D47'),('06_sky_umber','#197CAB','#915431')]
W,H=800,554
L,R=93,707;top,bottom=65,429
ink='#223245';sub='#536679'
def y(v): return bottom-(v-60)*(bottom-top)/37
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
prs.core_properties.title='Medaka  |  BioPano-7B and EmbryoNet  |  Mean ± SD'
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
 def plot(self):
  self.note='Legend'
  for i,x in enumerate((96,369)):
   c=self.c[i]
   self.line(x-18,29,x+18,29,c,3.4);self.marker(x,29,i,6.5)
   self.label(x+113,29,'BioPano-7B '+names[i],17.5,ink)
  self.line(599,29,640,29,ink,2,True);self.label(698,29,'EmbryoNet',17.5)
  self.note='Grid'
  for v in range(60,96,5):
   h=y(v)
   if v>60:self.line(L,h,R,h,'#DEE5EB',.9)
   for i,(x,d) in enumerate(((L,-1),(R,1))):
    self.line(x,h,x+d*6,h,self.c[i],1.3);self.label(x+d*24,h,str(v),16.5,self.c[i])
  for i,x in enumerate([L,R]):
   self.note=names[i]+' axis';self.line(x,top,x,bottom,self.c[i],1.6)
   self.label(25 if not i else 775,(top+bottom)/2,names[i]+' (%)',20,self.c[i],True,-90 if not i else 90)
  self.note='Budget';self.line(L,bottom,R,bottom,ink,1.4)
  centres=[191,345,499,653]
  for x,r in zip(centres,stats[:4]):
   self.line(x,bottom,x,bottom+6,ink,1.4)
   self.label(x,451,str(r['pct'])+'%',18,ink,True);self.label(x,474,str(r['embryos']),16,sub)
  self.label(400,504,'Training budget (% and number of embryos)',18.5)
  self.label(400,537,'Mean ± 1 SD     /     10 subset draws at 25–75%     /     3 training seeds at 100%',15,sub)
  for i,c in enumerate(self.c):
   ref=stats[4*i]['EmbryoNet'];self.note='EmbryoNet '+names[i]
   self.line(150,y(ref),R,y(ref),shade(c,.16),2,True)
   self.label(122,y(ref),f'{ref:.2f}',16,c,True)
  for i,c in enumerate(self.c):
   vv=stats[i*4:i*4+4];xs=[a+(-11 if i==0 else 11) for a in centres]
   for j,(x,r) in enumerate(zip(xs,vv)):
    self.note=names[i]+' SD '+str(r['pct'])+'%'
    a,b=y(r['high']),y(r['low']);col=shade(c,.14)
    self.line(x,a,x,b,col,2.1)
    for h in [a,b]:self.line(x-7,h,x+7,h,col,2.1)
   self.note='BioPano-7B '+names[i]
   for j in range(3):self.line(xs[j],y(vv[j]['mean']),xs[j+1],y(vv[j+1]['mean']),c,3.6)
   for j,(x,r) in enumerate(zip(xs,vv)):
    self.marker(x,y(r['mean']),i,7.2)
    dx=[-37,-36,-36,-36] if not i else [37,37,38,-42]
    dy=[-4,-11,-14,-14] if not i else [7,12,28,31]
    self.label(x+dx[j],y(r['mean'])+dy[j],f"{r['mean']:.2f}",16.5,c,True)
  return '\n'.join(self.svg)
def svg(w,h,body):
 return f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n{body}\n</svg>'
def render(path,s,scale):
 path.with_suffix('.svg').write_text(s)
 cairosvg.svg2pdf(bytestring=s.encode(),write_to=str(path.with_suffix('.pdf')))
 cairosvg.svg2png(bytestring=s.encode(),write_to=str(path.with_suffix('.png')),scale=scale,background_color='white')
cards=[]
for j,(tag,c1,c2) in enumerate(palettes):
 g=Graph(tag,c1,c2);parts=g.plot()
 render(B/tag,svg(W,H,parts),3)
 xx=24+(W+34)*(j%2);yy=24+(H+73)*(j//2)
 title=tag.replace('_',' ').title()
 cards.append(f'<g transform="translate({xx} {yy})"><rect x="0" y="0" width="{W}" height="43" fill="#F0F4F7"/><text x="18" y="29" font-size="22" font-weight="bold" font-family="Arial" fill="{ink}">{escape(title)}</text><g transform="translate(0 46)">{parts}</g></g>')
render(B/'palette_overview',svg(2*W+82,3*(H+73)+20,''.join(cards)),1)
prs.save(B/'Medaka_mean_SD_editable.pptx')
for ext in ['svg','pdf','png']:
 shutil.copyfile(B/('01_blue_orange.'+ext),O/('medaka_19414_biopano7b_dual_axis_sd.'+ext))
# Check that each single-chart SVG is flat geometry and that Office has native text.
for tag,_,_ in palettes:
 root=ET.parse(B/(tag+'.svg')).getroot()
 assert all(q.tag.split('}')[-1] in ('svg','path','circle','polygon') for q in root.iter())
 assert len(root.findall('{*}circle'))==len(root.findall('{*}polygon'))==5
check=Presentation(B/'Medaka_mean_SD_editable.pptx')
assert len(check.slides)==6
for page in check.slides:
 labels=[q.text for q in page.shapes if q.has_text_frame]
 assert all(f"{r['mean']:.2f}" in labels for r in stats)
 assert len([q for q in page.shapes if q.name.startswith(('Accuracy SD ','Macro-F1 SD '))])==24
with zipfile.ZipFile(B/'Medaka_mean_SD_editable.pptx') as z:
 assert z.testzip() is None and not any(n.startswith('ppt/media/') for n in z.namelist())
shutil.copyfile(A/'per_run.csv',B/'per_run.csv')
(B/'README.md').write_text("""# Medaka · 双轴均值与标准差

沿用 19,414 个有明确发布标签的测试目标，来自 97 条胚胎轨迹。BioPano-7B 和 EmbryoNet 使用共同裁剪、八视角平均、无轨迹校正。EmbryoNet 的时间分母为内部验证集所选的 9000。未重训。

两轴采用相同的百分比刻度，圆点为 Accuracy，菱形为 Macro-F1。为分开重叠的误差棒，同一预算的两个点在水平方向等距错开。点旁数值为均值，误差棒为 ±1 个样本标准差（分母 n−1）。前三档各用 10 次训练子集抽样，全量用 3 个训练种子。重复的变异来源不同。标准差不表示置信区间。虚线为固定发布模型的独立重评，仅一次预测，不计算跨拟合标准差。

01 至 06 的 SVG 只含平面矢量图形，文字已转轮廓，适于在支持此功能的 PowerPoint 版本中转换为形状。直接编辑文字和线条时，推荐使用 Medaka_mean_SD_editable.pptx，每页一种配色，数字为独立文本框。palette_overview 为总览。mean_sd_percent.csv 使用百分数和百分点，per_run.csv 使用 0–1 分数。
""")
with zipfile.ZipFile(O/'medaka_19414_dual_axis_sd.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in sorted(B.iterdir()):
  if p.is_file():z.write(p,p.name)
with zipfile.ZipFile(O/'medaka_19414_dual_axis_sd.zip') as z:assert z.testzip() is None
print(len(check.slides),len(check.slides[0].shapes))
