"""Four requested panels, with Figure 3 geometry markers and three eval slots."""
from pathlib import Path
from html import escape
import hashlib,importlib.metadata,json,zipfile
import numpy as np
from matplotlib.lines import Line2D
from .regret_summary_v1 import Renderer as CheckedExporter,STYLE,COLORS,NAMES,ORDER,plt,axes_style,row_major,handle

GEOM={'low':(-.26,'^','L'),'med':(0,'s','M'),'high':(.26,'o','H')}
ARMS={'nominal':(-.30,'Nom.'),'PG':(0,'PG'),'PGK':(.30,'PGK'),'Mixed':(0,'Mixed')}
EVAL={'same':(-.075,'left','Own-model*'),'kamino':(0,'full','Kamino'),'hardware':(.075,'none','Hardware')}

class Renderer(CheckedExporter):
    def __init__(self,root,out):
        self.root=Path(root);self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True)
        self.source=self.root/'paper_res/figure_sources_v1/sr_sources_T0.1_v1.json'
        self.d=json.loads(self.source.read_text());self.records=[]

    def point(self,ax,x,r,color,marker,fillstyle):
        y=float(r['rate'])*100;lo=float(r['lower'])*100;hi=float(r['upper'])*100
        ax.errorbar(x,y,yerr=[[max(0,y-lo)],[max(0,hi-y)]],fmt=marker,
            ms=3.0,mec=color,mew=.6,mfc=color if fillstyle!='none' else 'white',
            markerfacecoloralt='white',fillstyle=fillstyle,color=color,
            elinewidth=.5,capsize=1.0,capthick=.5,linestyle='none',zorder=4)

    def panel(self,ax,method,task,title):
        axes_style(ax);ax.set_ylim(-1.5,104);ax.set_yticks([0,20,40,60,80,100])
        models=ORDER[:6] if method=='MPC' else ORDER[1:]
        ax.set_xlim(-.53,len(models)-.47);ax.set_xticks(range(len(models)),
            [m if m!='Multi' else 'Multi-\nmodel' for m in models])
        ax.tick_params(axis='x',pad=16,labelsize=6.6)
        ax.text(0,1.07,title,transform=ax.transAxes,ha='left',va='bottom',fontsize=8)
        ax.text(1,1.07,'Success rate (%)',transform=ax.transAxes,ha='right',va='bottom',fontsize=6.8)
        for i in range(len(models)-1):ax.axvline(i+.5,color='#d9d9d9',lw=.4,ls=(0,(1,3)),zorder=0)
        count=0
        for i,model in enumerate(models):
            groups=list(GEOM) if method=='MPC' else ['Mixed'] if model=='Multi' else ['nominal','PG','PGK']
            for group in groups:
                dx,marker,label=GEOM[group] if method=='MPC' else (ARMS[group][0],'o',ARMS[group][1])
                ax.text(i+dx,-.115,label,transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=5.1 if method=='RL' else 5.5,color='#555555')
                for evaluation,(offset,fillstyle,_) in EVAL.items():
                    row=next(r for r in self.d['coverage'] if r['method']==method and r['task']==task and r['model']==model and r['group']==group and r['evaluation']==evaluation)
                    x=i+dx+offset
                    if row['status'].startswith('verified'):self.point(ax,x,row,COLORS[model],marker,fillstyle);count+=1
                    else:
                        # A separate strip outside the data axes; never encode missing as 0%.
                        ax.plot([x-.018,x+.018],[-.047,-.047],transform=ax.get_xaxis_transform(),
                            color='#8a8a8a',lw=.6,clip_on=False,solid_capstyle='butt')
        return count

    def run(self):
        size=(180,138)
        with plt.style.context(['science','ieee','no-latex']),plt.rc_context(STYLE):
            fig,axs=plt.subplots(2,2,figsize=np.array(size)/25.4)
            fig.subplots_adjust(left=.06,right=.987,bottom=.15,top=.82,wspace=.18,hspace=.65)
            count=0
            for ax,spec in zip(axs.flat,[('MPC','cube_reorient','(a) Cube · MPC'),
                ('RL','cube_reorient','(b) Cube · RL'),('MPC','ball_reorient','(c) Ball · MPC'),
                ('MPC','duck_reorient','(d) Duck · MPC')]):count+=self.panel(ax,*spec)
            assert count==109
            hs=[handle('o',f'{m} {NAMES[m]}',True,COLORS[m]) for m in ORDER[:6]]
            fig.legend(handles=row_major(hs,3),loc='upper center',bbox_to_anchor=(.50,.995),
                ncol=3,frameon=False,fontsize=6.8,handlelength=.8,handletextpad=.45,columnspacing=1.7,labelspacing=.5)
            fig.legend(handles=[handle(m,{'L':'Low','M':'Medium','H':'High'}[label]) for _,m,label in GEOM.values()],
                loc='upper center',bbox_to_anchor=(.24,.925),ncol=3,frameon=False,fontsize=6.5,
                handlelength=.8,handletextpad=.45,columnspacing=1.1)
            hs=[Line2D([],[],ls='',marker='o',ms=3.6,mec='#444444',mew=.6,
                mfc='#444444' if fill!='none' else 'white',markerfacecoloralt='white',fillstyle=fill,label=label)
                for _,fill,label in EVAL.values()]
            fig.legend(handles=hs,loc='upper center',bbox_to_anchor=(.75,.925),ncol=3,
                frameon=False,fontsize=6.5,handlelength=.8,handletextpad=.45,columnspacing=1.0)
            fig.text(.5,.064,'* RL own-model: training SR over the last 50 updates. Kamino: independent evaluation.',ha='center',fontsize=6.2)
            fig.text(.5,.043,'RL: high geometry; Nom. = Nominal. Dashes below the axes mark unavailable results, not zero.',ha='center',fontsize=6.2)
            fig.text(.5,.022,'Bars: RL training/Kamino = 3-seed SD; MPC/hardware = 95% Wilson reference intervals.',ha='center',fontsize=6.1)
            caption=('Success rates in the user-requested two-row layout: Cube MPC and Cube RL above, Ball MPC and Duck MPC below. '
                'For each model/geometry or model/training-arm group, horizontal slots are Own-model, Kamino and Hardware. '
                'Own-model markers are half-filled, Kamino markers solid and hardware markers hollow. Geometry symbols '
                'match published Figure 3: triangles Low, squares Medium, circles High. All RL training arms therefore use '
                'circles; Nom., PG and PGK are horizontal subgroup labels rather than reused geometry symbols. Multi-model '
                'has its own separate Mixed group. Model colors and order match Figure 3. '
                'MPC simulation uses T=0.1 and all 54 cells, 30 episodes each, with original 95% Wilson intervals. '
                'MPC hardware includes all 15 verified Cube cells, 12 trials each; Ball/Duck hardware tables are unavailable. '
                'RL simulation retains all 45 Kamino seed endpoints in 15 groups, mean and sample SD across three trainings, '
                '640 fixed cases per seed. Per the user request, RL own-model points use training-model SR, uniformly '
                'computed from the last 50 accepted PPO updates ending at each endpoint update. Completed-episode '
                'successes and denominators are pooled within each seed window; the displayed estimator is the equal '
                'mean and sample SD over the three training seeds. All 45 training series are retained. Policies evolve '
                'within these windows; these values are training statistics under their own DR distributions, not '
                'independent frozen-checkpoint evaluations. M1 engineering-exclusion rules remain unchanged. Mixed '
                'retains the source equal mean of its five component-model success rates within each seed window, '
                'rather than reweighting by differing episode counts. The verified independent ComFree native '
                'assessment is preserved in sources.json as supplementary evidence, but it is not mixed into these '
                'uniform training statistics. RL hardware retains '
                'the 10 selected deployed actors, 20 fixed goals each, with conditional 95% Wilson reference intervals. '
                'Its actor-specific Kamino results and identity matches are preserved in the coverage table; the displayed '
                'simulation aggregate and single-actor hardware result are descriptive group summaries, not matched-seed '
                'estimates of one checkpoint. M1 uses retrained policies only and ComFree historical policies only. '
                'M0 RL is absent. XPBD PGK was not run. Mixed own-model here means its observed training-distribution '
                'statistic, not a newly invented unique native evaluation simulator. MPC M0 already shares the Kamino contact backend; it is shown once in the Kamino slot, without duplicating observations as independent measurements. Separate fully matched own-model/geometry evaluations are unavailable in the supplied tables; sharing the '
                'Kamino contact backend alone is insufficient to infer identical rollout and evaluation geometry. '
                'A separate below-axis dash strip identifies unverified or unavailable slots without assigning zero. '
                'All 210 requested structural slots are retained in data_coverage.csv: 94 verified evaluation estimates, '
                '15 verified training statistics, 98 missing and 3 from the unrun XPBD PGK arm. Different success definitions, '
                'budgets, physical protocols and horizons are recorded in the source audit; these panels do not establish '
                'a controlled MPC-versus-RL ranking. This is an incomplete-data figure, not a claim that all three '
                'evaluation sources have been measured. No new simulations, training or hardware runs were performed.')
            self.export(fig,'sr_sources_T0.1_v1',size,count,caption,
                'Four panels: Cube MPC upper left, Cube RL upper right, Ball MPC lower left and Duck MPC lower right. '
                'Each subgroup reserves left/middle/right slots for Own-model/Kamino/Hardware. RL own-model uses explicitly labelled training statistics. Marker shapes preserve '
                'the geometry convention in Figure 3. Missing values appear as dashes in a separate below-axis strip.')
        rec=self.records[0];rec['versions']={p:importlib.metadata.version(p) for p in ['matplotlib','numpy','SciencePlots','pypdf']}
        rec['coverage_counts']=self.d['audit']['coverage_counts'];rec['incomplete_data']=True
        (self.out/'sr_sources_T0.1_v1_manifest.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2)+'\n')
        return rec


def render(repo_root,output_dir):
    return Renderer(repo_root,output_dir).run()
