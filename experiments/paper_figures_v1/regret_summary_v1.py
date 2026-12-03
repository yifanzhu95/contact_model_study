"""Approved Figure 3: horizontal metric headings and original audited values."""

from pathlib import Path

import hashlib,importlib.metadata,json

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt

from matplotlib.lines import Line2D

from matplotlib.ticker import NullLocator,MaxNLocator

import numpy as np

import scienceplots

from pypdf import PdfReader

ORDER=['M0','M1','M2','M3','M4','M5','Multi']

NAMES={'M0':'Kamino','M1':'Stiff MuJoCo','M2':'MuJoCo','M3':'ComFreeV2','M4':'ComFree','M5':'XPBD','Multi':'Multi-model'}

COLORS={'M0':'#4a3aa7','M1':'#2a78d6','M2':'#eb6834','M3':'#e87ba4','M4':'#1baf7a','M5':'#eda100','Multi':'#555555'}

TASKS={'cube_reorient':'Cube','ball_reorient':'Ball','duck_reorient':'Duck'}

GEOM={'low':(-.23,'^','L'),'med':(0,'s','M'),'high':(.23,'o','H')}

STYLE={'font.family':'serif','font.serif':['Liberation Serif'],'mathtext.fontset':'stix','text.usetex':False,
 'font.size':7.3,'axes.labelsize':7.3,'axes.titlesize':8.2,'axes.linewidth':.5,
 'xtick.labelsize':6.8,'ytick.labelsize':6.8,'xtick.major.width':.5,'ytick.major.width':.5,
 'xtick.major.size':2,'ytick.major.size':2.5,'xtick.minor.visible':False,'ytick.minor.visible':False,
 'xtick.top':False,'ytick.right':False,'xtick.direction':'out','ytick.direction':'out',
 'figure.dpi':160,'savefig.bbox':None,'pdf.fonttype':42,'figure.facecolor':'white','savefig.facecolor':'white'}

def handle(marker,label,fill=True,color='#444444'):
    return Line2D([],[],ls='',marker=marker,ms=4,mfc=color if fill else 'white',mec=color,mew=.7,label=label)

def row_major(handles,columns):
    """Matplotlib fills legend columns first; preserve the requested reading order."""
    return [handles[i] for col in range(columns) for i in range(col,len(handles),columns)]

def axes_style(ax,success=True):
    ax.spines[['top','right']].set_visible(False);ax.set_axisbelow(True)
    ax.grid(axis='y',color='#e6e6e6',lw=.45)
    ax.xaxis.set_minor_locator(NullLocator());ax.yaxis.set_minor_locator(NullLocator())
    if success:ax.set_ylim(0,103);ax.set_yticks([0,20,40,60,80,100])
    else:ax.yaxis.set_major_locator(MaxNLocator(nbins=5))

def errorpoint(ax,x,y,lo,hi,color,marker,fill=True,ms=3.7):
    ax.errorbar(x,y,yerr=[[max(0,y-lo)],[max(0,hi-y)]],fmt=marker,ms=ms,
        mfc=color if fill else 'white',mec=color,mew=.7,color=color,
        elinewidth=.65,capsize=1.6,capthick=.65,linestyle='none',zorder=4)

def model_ticks(ax,models,full=True,compact=False):
    labels=[]
    for m in models:
        if not full:labels.append(m)
        elif m=='Multi':labels.append('Multi-\nmodel' if compact else 'Multi-model')
        elif compact and m=='M1':labels.append('M1\nStiff\nMuJoCo')
        else:labels.append(f'{m}\n{NAMES[m]}')
    ax.set_xticks(range(len(models)),labels);ax.set_xlim(-.55,len(models)-.45)
    ax.tick_params(axis='x',pad=4,labelsize=6.6 if compact else 7)
    for i in range(len(models)-1):ax.axvline(i+.5,color='#dddddd',lw=.4,ls=(0,(1,3)),zorder=0)

class Renderer:
    def __init__(self,root,out):
        self.root=Path(root);self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True)
        self.source=self.root/'paper_res/figure_sources_v1/regret_summary_T0.1_v1.json'
        self.d=json.loads(self.source.read_text());self.records=[]
        for name,sha in self.d['audit']['sources'].items():
            assert hashlib.sha256((self.root/'paper_res'/name).read_bytes()).hexdigest()==sha,('Source changed',name)

    def export(self,fig,stem,size,n,caption,alt):
        fig.canvas.draw();r=fig.canvas.get_renderer();w,h=fig.canvas.get_width_height()
        # Matplotlib keeps Text objects for locator ticks outside the view even
        # when Axis.draw omits them. Audit only labels that can actually draw.
        not_drawn=set()
        for ax in fig.axes:
            for axis in [ax.xaxis,ax.yaxis]:
                low,high=sorted(axis.get_view_interval())
                for tick in axis.get_major_ticks()+axis.get_minor_ticks():
                    if not low-1e-10<=tick.get_loc()<=high+1e-10:
                        not_drawn.update([id(tick.label1),id(tick.label2)])
        boxes=[]
        for t in fig.findobj(matplotlib.text.Text):
            if id(t) not in not_drawn and t.get_visible() and t.get_text():
                b=t.get_window_extent(r)
                if b.width and b.height:boxes.append((t.get_text(),b))
        clipped=[s for s,b in boxes if b.x0<-.5 or b.y0<-.5 or b.x1>w+.5 or b.y1>h+.5]
        assert not clipped,(stem,'clipped',clipped)
        collisions=[(s,t) for i,(s,b) in enumerate(boxes) for t,c in boxes[i+1:] if b.overlaps(c)]
        if clipped or collisions:fig.savefig(self.out/f'{stem}_layout_debug.png',dpi=180,bbox_inches=None)
        assert not collisions,(stem,'text overlaps',collisions)
        fig.savefig(self.out/f'{stem}.pdf',dpi=600,bbox_inches=None)
        fig.savefig(self.out/f'{stem}.png',dpi=400,bbox_inches=None)
        plt.close(fig)
        pdf=self.out/f'{stem}.pdf';page=PdfReader(pdf).pages[0]
        mm=[float(page.mediabox.width)*25.4/72,float(page.mediabox.height)*25.4/72]
        assert np.allclose(mm,size,atol=.001)
        fonts=[];resources=page['/Resources']
        for f in resources['/Font'].get_object().values() if '/Font' in resources else []:
            f=f.get_object();assert f['/Subtype']=='/Type0'
            desc=f['/DescendantFonts'][0].get_object()['/FontDescriptor'].get_object()
            assert '/FontFile2' in desc;fonts.append(str(f['/BaseFont']))
        (self.out/f'{stem}_caption.txt').write_text(caption+'\n')
        (self.out/f'{stem}_alt.txt').write_text(alt+'\n')
        rec=dict(stem=stem,size_mm=mm,plotted=n,fonts=fonts,pdf_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),
            source_sha256=hashlib.sha256(self.source.read_bytes()).hexdigest(),
            checks=dict(text_clipping='passed',text_overlap='passed',pdf_size='passed',font_embedding='passed'),visual_review='pending')
        (self.out/f'{stem}_manifest.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2)+'\n')
        self.records.append(rec);print(stem)

    def summaries(self,temperatures=(.1,)):
        for temp in temperatures:
            size=(180,132);fig,axes=plt.subplots(3,2,figsize=np.array(size)/25.4)
            fig.subplots_adjust(left=.075,right=.987,bottom=.10,top=.82,hspace=.39,wspace=.25)
            for ax,label in zip(axes[0],['Success rate (%)','Regret']):
                position=ax.get_position()
                fig.text((position.x0+position.x1)/2,.867,label,ha='center',va='center',fontsize=8)
            models=ORDER[:6];n=0
            for j,(task,name) in enumerate(TASKS.items()):
                for c,metric in enumerate(['rate','regret']):
                    ax=axes[j,c];axes_style(ax,success=c==0);model_ticks(ax,models,full=False)
                    rows=[r for r in self.d['cells'] if r['task']==task and r['temperature']==temp]
                    for r in rows:
                        dx,m,_=GEOM[r['geometry']];x=models.index(r['model'])+dx
                        if metric=='rate':y,lo,hi=[r[k]*100 for k in ['rate','lower','upper']]
                        else:y,lo,hi=[r[k] for k in ['regret','regret_lower','regret_upper']]
                        errorpoint(ax,x,y,lo,hi,COLORS[r['model']],m,ms=3.1);n+=1
                        if metric=='regret' and not r['regret_mean_reconciled']:
                            ax.annotate('*',(x,hi),xytext=(0,3),textcoords='offset points',ha='center',va='bottom',fontsize=7)
                    if c==1:ax.set_ylim(0,max(r['regret_upper'] for r in rows)*1.12)
                    if c==0:ax.text(0,1.035,name,transform=ax.transAxes,ha='left',va='bottom',fontsize=7.3)
                    if j<2:ax.tick_params(axis='x',labelbottom=False)
                    else:ax.set_xlabel('Contact model',labelpad=3)
            hs=[handle('o',f'{m} {NAMES[m]}',True,COLORS[m]) for m in models]
            fig.legend(handles=row_major(hs,3),loc='upper center',bbox_to_anchor=(.54,.995),ncol=3,frameon=False,fontsize=7,
                handlelength=.8,handletextpad=.5,columnspacing=2.0,labelspacing=.6)
            fig.legend(handles=[handle(m,{'L':'Low geometry','M':'Medium geometry','H':'High geometry'}[l]) for dx,m,l in GEOM.values()],
                loc='upper center',bbox_to_anchor=(.54,.93),ncol=3,frameon=False,fontsize=7,handlelength=.8,columnspacing=1.8)
            fig.text(.53,.027,'Success: 95% Wilson intervals. Regret: pooled-step 95% t reference intervals.',ha='center',fontsize=6.5)
            if temp!=.1:fig.text(.53,.009,'* Supplied aggregate retained; corresponding episode summaries do not fully reconcile.',ha='center',fontsize=6.2)
            self.export(fig,f'regret_summary_T{temp:g}_v1',size,n,
                f'MPC success rate and free-energy regret for Cube, Ball and Duck at source temperature {temp:g}, 6 contact models and3 hand geometries per object. Each success rate uses 30 episodes with the original 95% Wilson interval; all failures remain in its denominator. Regret means and interval endpoints are copied without change from final_results.csv. The original processing code pools finite analyzed-step values and reports a95% t interval that treats steps as independent. Correlated within-episode steps mean these are reference bars, not independent-episode confidence intervals. 160 of 162 cell means reconcile to the available step-weighted episode summaries. Cells 110 and 116 (Stiff MuJoCo, Duck, low geometry, temperatures0.5 and0.02) each have 25/30 finite episode-regret means and do not fully reconcile using the supplied total-step counts; they are retained and marked with an asterisk rather than replaced or hidden. Source row counts and this limitation are retained in the audit. Models use the requested paper names/order; geometry markers and original colors are preserved. Temperature is recorded here and in the filename, not repeatedly overprinted on the plot.',
                f'Six panels compare success rates and reported regret for Cube, Ball and Duck at temperature {temp:g}, using all six paper models and three geometries with original source intervals.')

def render(repo_root,output_dir):
    renderer=Renderer(repo_root,output_dir)
    with plt.style.context(['science','ieee','no-latex']),plt.rc_context(STYLE):
        renderer.summaries(temperatures=[.1])
    return renderer.records[0]
