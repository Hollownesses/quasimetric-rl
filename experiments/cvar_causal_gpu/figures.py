"""Static research figures from compact output tables. Python 3 and Pillow."""
from pathlib import Path
import math
import sys
import csv
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont

BASE=Path(__file__).resolve().parents[2]
DATA=Path(sys.argv[1]) if len(sys.argv)>1 else BASE/'results/cvar_causal_20261216'
INK='#152B3F'
GREY='#566877'
RULE='#DEE5E8'
COLOR={'A':'#2056AD','B':'#CC511B','C':'#007F72','D':'#8B459D'}
NAME={'A':'动态尾部','B':'冻结尾部选择器','C':'同池均匀权重','D':'只更新 actor'}
S=2


@lru_cache(None)
def font(sz,bold=False,en=False):
    folder=Path('/System/Library/Fonts')
    if en:
        path=folder/'Supplemental'/('Arial Bold.ttf' if bold else 'Arial.ttf')
        if path.is_file():
            return ImageFont.truetype(str(path),int(sz*S))
    path=folder/('STHeiti Medium.ttc' if bold else 'STHeiti Light.ttc')
    if path.is_file():
        return ImageFont.truetype(str(path),int(sz*S),index=1)
    path=Path('/usr/share/fonts/opentype/noto')/('NotoSansCJK-Bold.ttc' if bold else 'NotoSansCJK-Regular.ttc')
    return ImageFont.truetype(str(path),int(sz*S),index=2)


class Canvas:
    def __init__(self,width,height):
        self.img=Image.new('RGB',(width*S,height*S),'white')
        self.d=ImageDraw.Draw(self.img)
    def text(self,x,y,t,sz,col=INK,b=False,align='l',en=False):
        f=font(sz,b,en)
        w=self.d.textlength(t,font=f)
        box=self.d.textbbox((0,0),t,font=f)
        self.d.text((int(S*x-{'l':0,'m':w/2,'r':w}[align]),int(S*y-(box[1]+box[3])/2)),t,font=f,fill=col)
    def line(self,pts,col=RULE,width=1):
        self.d.line([(round(x*S),round(y*S)) for x,y in pts],fill=col,width=round(width*S),joint='curve')
    def marker(self,x,y,k,r=4):
        x,y,r=x*S,y*S,r*S
        bbox=(x-r,y-r,x+r,y+r)
        if k=='A':
            self.d.ellipse(bbox,fill=COLOR[k])
        elif k=='B':
            self.d.polygon([(x-r*1.2,y),(x,y+r*1.2),(x+r*1.2,y),(x,y-r*1.2)],fill=COLOR[k])
        elif k=='C':
            self.d.rectangle(bbox,fill=COLOR[k])
        else:
            self.d.polygon([(x-r*1.2,y+r),(x+r*1.2,y+r),(x,y-r*1.3)],fill=COLOR[k])
    def save(self,name):
        self.img.save(DATA/name,dpi=(180,180))


def read(name):
    with (DATA/name).open() as f:
        return list(csv.DictReader(f))


def curves():
    c=Canvas(1380,978)
    rows=read('fork.csv')
    c.text(58,49,'同一个检查点，四种后续训练方式',32,b=True)
    c.text(1325,49,'POINTMAZE MEDIUM    /    B 1024    /    SEED 1',17,GREY,True,'r',True)
    c.text(58,93,'每 5,000 步评估同一批起点与目标。前三幅图来自独立 CPU 复测，右下图取自训练时使用的样本池。',19,GREY)
    for k,x in zip('ABCD',(67,322,675,1036)):
        c.marker(x,146,k,6)
        c.text(x+19,146,k+'   '+NAME[k],20,COLOR[k],True)
    c.line([(58,180),(1324,180)])
    for n,(column,title,yt) in enumerate([
            ('t3','Task 3 成功数  /  50 例',[0,10,20,30,40,50]),
            ('kept','保留的初始成功案例  /  23 例',[0,5,10,15,20,23]),
            ('right','首步向右的案例  /  50 例',[0,10,20,30,40,50]),
            ('live_panel_cvar','当前距离下的尾部风险  /  对数刻度',[]) ]):
        ox=58+(n%2)*658
        oy=219+int(n/2)*351
        c.text(ox,oy,title,21,b=True)
        x0,x1=ox+70,ox+593
        y0,y1=oy+43,oy+272
        log=n==3
        top=max(math.log10(float(row[column])) for row in rows) if log else 0.
        if log:
            upper=max(2,math.ceil(top))
            lower=-2
            yt=[10**i for i in range(lower,upper+1,2 if upper>=5 else 1)]
            if 10**upper not in yt and upper-round(math.log10(yt[-1]))>=2:
                yt.append(10**upper)
        else:
            lower,upper=0,yt[-1]
        def X(step):
            return x0+(x1-x0)*(step-100000)/100000
        def Y(z):
            p=math.log10(z) if log else z
            return y1-(y1-y0)*(p-lower)/(upper-lower)
        for tick in yt:
            y=Y(tick)
            c.line([(x0,y),(x1,y)])
            lab=(f'1e{int(math.log10(tick))}' if tick>=10000 else f'{tick:g}')
            c.text(x0-12,y,lab,16,GREY,False,'r',True)
        for tick in range(10,21,2):
            c.text(X(10000*tick),y1+23,str(tick),16,GREY,False,'m',True)
        c.text(x1+11,y1+23,'万步',14,GREY)
        for j in ('DABC' if log else 'ABCD'):
            pts=[(X(int(row['step'])),Y(float(row[column]))) for row in rows if row['job']==j]
            if log and j=='D':
                continue
            c.line(pts,COLOR[j],2.5)
            for x,y in pts:
                c.marker(x,y,j,3.1)
        if log:
            c.text(x1-4,Y(.05)-11,'A 与 D 重合于 0.05',14,COLOR['A'],True,'r')
    c.line([(58,900),(1324,900)])
    c.text(58,936,'右下图按当前 critic 排序，计算违反量平方最高的 25% 的均值。B 仅限制冻结 critic 所选的尾部，C 仅限制全池均值。',17,GREY)
    c.save('fork.png')


def cross():
    c=Canvas(1380,698)
    table=[r for r in read('cross.csv') if r['device']=='gpu']
    c.text(58,48,'初始化与采样交叉实验',32,b=True)
    c.text(1325,48,'POINTMAZE MEDIUM    /    B 256    /    50K STEPS',17,GREY,True,'r',True)
    c.text(58,93,'每格给出 250 个固定案例的总成功率。下方依次列出 Task 1 到 Task 5 的成功数，每个任务 50 例。',19,GREY)
    c.line([(58,132),(1325,132)])
    for n,(kind,heading) in enumerate([('separate','首次运行 · 各进程独立编译'),('shared','数值复核 · 共享编译结果')]):
        ox=56+n*660
        c.text(ox,174,heading,22,b=True)
        for k in range(2):
            c.text(ox+221+244*k,226,f'采样 {k}',17,GREY,True,'m')
            c.text(ox,326+176*k,f'初始化 {k}',17,GREY,True)
        for r in table:
            if r['compilation']!=kind:
                continue
            x=ox+104+244*int(r['sampling'])
            y=248+176*int(r['init'])
            hits=int(r['hits'])
            rate=hits/250
            intensity=rate
            col=tuple(round(248*(1-intensity)+v*intensity) for v in (22,86,152))
            fg='white' if rate>.58 else INK
            c.d.rounded_rectangle(tuple(v*S for v in [x,y,x+234,y+164]),radius=9*S,fill=col)
            c.text(x+117,y+57,f'{rate*100:.1f}%',37,fg,True,'m',True)
            labels='   '.join(r['task'+str(k)] for k in range(1,6))
            c.text(x+117,y+115,labels,17,fg,False,'m',True)
    c.line([(58,624),(1325,624)])
    c.text(58,659,'两轮使用相同的两个种子。右侧四个进程通过同输入回放校验，结果用于检验数值敏感性，不能算作新增的独立种子。',17,GREY)
    c.save('cross.png')


if __name__=='__main__':
    curves()
    cross()
