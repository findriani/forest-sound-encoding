"""Replot published result CSVs; no models, scores or intervals are recomputed.

Figures are drawn at their printed size in the RESTI template (A4, 2.5 cm margins: text width 6.30 in,
column width 3.07 in), so the font sizes below are the sizes on the page."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import NullLocator

BASE=Path(__file__).resolve().parent
if BASE.name=='papermanuscript':BASE=BASE.parent
OUT=BASE/'results'/'figures'
TEXT_W=6.30; COL_W=3.07  # inches
BLUE='#0072B2'; ORANGE='#E69F00'; GREEN='#009E73'; VERMILION='#D55E00'
GROUPS={'animal':('Animal',GREEN,'o'),'environment':('Environmental',BLUE,'s'),
        'human':('Human activity',ORANGE,'^')}
# Times New Roman to match the RESTI template text; STIX keeps the Greek in Figure 4 in a matching serif.
plt.rcParams.update({'font.family':'Times New Roman','mathtext.fontset':'stix','font.size':8.5,'axes.titlesize':9,
 'axes.labelsize':8.5,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,
 'axes.spines.top':False,'axes.spines.right':False,
 'svg.fonttype':'none','savefig.facecolor':'white'})

def save(fig,name):
 fig.savefig(OUT/f'{name}.png',dpi=300)
 fig.savefig(OUT/f'{name}.svg')
 plt.close(fig)

def place_labels(ax,rows,col,renderer):
 """Greedy pixel-space placement with all label boxes kept inside each axes."""
 from matplotlib.transforms import Bbox
 boxes=[]; failures=[]
 # Spread dense names first; stable order makes the figure reproducible.
 for r in sorted(rows.itertuples(),key=lambda r:len(r.cls),reverse=True):
  x=getattr(r,col); y=r.recall_change
  label={'WingFlaping':'Wing flapping','BirdChirping':'Bird chirping',
   'VehicleEngine':'Vehicle engine','TreeFalling':'Tree falling','WaterDrops':'Water drops',
   'WolfHowl':'Wolf howl'}.get(r.cls,r.cls)
  ann=ax.annotate(label,(x,y),xytext=(4,4),textcoords='offset points',fontsize=7,
   color='#333333',ha='left',va='center',annotation_clip=False,
   arrowprops={'arrowstyle':'-','color':'#999999','lw':0.45,'shrinkA':2,'shrinkB':3})
  candidates=[]
  for rad in [5,10,16,23,31,40]:
   for dx,dy in [(rad,rad),(rad,-rad),(-rad,rad),(-rad,-rad),(rad,0),(-rad,0),(0,rad),(0,-rad)]:
    ann.set_position((dx,dy));ann.set_ha('right' if dx<0 else 'left' if dx>0 else 'center')
    ann.update_positions(renderer)
    b=ann.get_window_extent(renderer) if ann.arrow_patch is None else ann.get_tightbbox(renderer)
    # Text extent excludes the leader line.
    b=matplotlib.text.Text.get_window_extent(ann,renderer).expanded(1.035,1.18)
    outside=not ax.bbox.contains(b.x0,b.y0) or not ax.bbox.contains(b.x1,b.y1)
    area=sum(max(0,min(b.x1,z.x1)-max(b.x0,z.x0))*max(0,min(b.y1,z.y1)-max(b.y0,z.y0)) for z in boxes)
    points=ax.transData.transform(rows[[col,'recall_change']].to_numpy())
    covered=sum(b.contains(*p) for p in points)
    score=area*1000+outside*1e8+covered*100+abs(dx)+abs(dy)
    candidates.append((score,dx,dy,b))
  score,dx,dy,b=min(candidates,key=lambda t:t[0])
  ann.set_position((dx,dy));ann.set_ha('right' if dx<0 else 'left' if dx>0 else 'center')
  if abs(dx)+abs(dy)<14:ann.arrow_patch.set_visible(False)
  boxes.append(b)
  if score>=1e8: failures.append(label)
 return failures

def class_scatter():
 """Figures S1 (CLAP) and S2 (CNN): class-level recall change against class medians."""
 cors=pd.read_csv(BASE/'results/07_fragility/class_correlations.csv')
 audit={}
 for model in ['cnn','clap']:
  d=pd.read_csv(OUT/f'fig3_fragility_{model}.csv')
  fig,axes=plt.subplots(2,2,figsize=(TEXT_W,7.2),sharey='row')  # supplement: taller, for label room
  pending=[]
  for i,setting in enumerate(['sr16k','pcm8']):
   s=d[d.setting==setting]
   for j,(prop,col,xlabel) in enumerate([
    ('high-frequency share','hf_share_median','Median energy share above 8 kHz'),
    ('recorded level','level_median_dbfs','Median recorded level (dBFS)')]):
    ax=axes[i,j]
    for group,(label,color,marker) in GROUPS.items():
     ss=s[s.group==group]
     ax.scatter(ss[col],ss.recall_change,s=22,color=color,marker=marker,
      edgecolor='white',linewidth=.4,zorder=3)
    ax.axhline(0,color='#888888',lw=.8,zorder=0)
    if j==0:
     assert (s[col]>0).all();ax.set_xscale('log')
     ax.set_xlim(s[col].min()/2.7,s[col].max()*2.7)
    else:ax.set_xlim(s[col].min()-3.2,s[col].max()+3.2)
    ax.set_ylim(s.recall_change.min()-.09,s.recall_change.max()+.09)
    rho=cors[(cors.model==model)&(cors.setting==setting)&(cors.property==prop)].iloc[0]
    setting_label='16 kHz, 16-bit' if setting=='sr16k' else '44.1 kHz, 8-bit'
    rho_text=f'{rho.spearman_rho:.2f}'.replace('-','−')
    ax.set_title(f'{chr(97+2*i+j)}) {setting_label}, Spearman ρ = {rho_text}',loc='left',pad=6)
    ax.set_xlabel(xlabel+(' (log scale)' if j==0 else ''))
    pending.append((ax,s,col))
  fig.legend([Line2D([],[],marker=m,color=c,ls='',markersize=5) for _,c,m in GROUPS.values()],
   [v[0] for v in GROUPS.values()],loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,.0))
  fig.supylabel('Change in class recall',fontsize=8.5,x=.01)
  fig.subplots_adjust(left=.11,right=.985,top=.96,bottom=.1,wspace=.12,hspace=.3)
  fig.canvas.draw();renderer=fig.canvas.get_renderer()
  audit[model]=[place_labels(ax,s,col,renderer) for ax,s,col in pending]
  save(fig,f'fig3_fragility_{model}')
 (OUT/'figure_label_check.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')

def fig2():
 """Figure 2: for each setting, the change in macro-F1 of the sound group with the lowest bound, with its
 Bonferroni-adjusted bootstrap bounds; settings sorted by measured storage. That group decides the all-group
 verdict: the setting is acceptable for all three groups when its lower bound lies above -0.02."""
 settings=[('sr32k','32 kHz'),('sr16k','16 kHz'),('sr8k','8 kHz'),('pcm8','8-bit'),('mp3_128','MP3 128'),
  ('mp3_64','MP3 64'),('mp3_32','MP3 32'),('opus_128','Opus 128'),('opus_64','Opus 64'),('opus_32','Opus 32')]
 v=pd.read_csv(BASE/'results/06_metrics/verdicts.csv');v=v[v.group!='all']
 mb=pd.read_csv(BASE/'results'/'02_audio'/'storage.csv').set_index('version').encoded_mb_per_hour
 order=sorted(settings,key=lambda t:-mb[t[0]])  # largest files at the top
 rows=[]
 fig,axes=plt.subplots(1,2,figsize=(COL_W,3.0),sharey=True)
 for ax,model in zip(axes,['clap','cnn']):
  ax.axvline(0,color='#999999',lw=.6)
  ax.axvline(-.02,color=VERMILION,lw=.9,ls=(0,(3,2)))
  for k,(scen,color,mfc) in enumerate([('A',BLUE,BLUE),('B',ORANGE,'white')]):
   for i,(stg,_) in enumerate(order):
    d=v[(v.model==model)&(v.scenario==scen)&(v.setting==stg)]
    r=d.sort_values('lo_bonferroni').iloc[0];y=i+(k-.5)*.34
    ax.plot([r.lo_bonferroni,r.hi_bonferroni],[y,y],color=color,lw=1,zorder=2)
    ax.plot(r.delta,y,marker='o',color=color,mfc=mfc,ms=3.4,mew=.9,zorder=3)
    rows.append({'model':model,'scenario':scen,'setting':stg,'mb_per_hour':round(mb[stg],1),'group':r.group,
     'delta':r.delta,'lo_bonferroni':r.lo_bonferroni,'hi_bonferroni':r.hi_bonferroni,
     'acceptable_all_groups':bool((d.verdict=='Acceptable').all())})
  ax.set_title('CLAP' if model=='clap' else 'CNN',pad=3)
  if model=='clap':ax.set_xlim(-.19,.1);ax.set_xticks([-.1,0]);ax.set_xticklabels(['−0.1','0'])
  else:ax.set_xlim(-.45,.17);ax.set_xticks([-.4,-.2,0]);ax.set_xticklabels(['−0.4','−0.2','0'])
  ax.tick_params(axis='y',length=0);ax.spines['left'].set_visible(False)
 pd.DataFrame(rows).to_csv(OUT/'fig2_worst_group.csv',index=False)
 axes[0].set_yticks(range(len(order)))
 axes[0].set_yticklabels([f'{lab} ({mb[s]:.0f})' for s,lab in order])
 axes[0].invert_yaxis()
 axes[0].text(-.02,1.02,'MB/h',transform=axes[0].transAxes,ha='right',fontsize=7.5,color='#555555')
 fig.supxlabel('Change in macro-F1, worst sound group',y=.1,fontsize=8.5)
 handles=[Line2D([],[],color=BLUE,marker='o',lw=1,ms=3.4,label='Scenario A'),
  Line2D([],[],color=ORANGE,marker='o',mfc='white',lw=1,ms=3.4,label='Scenario B'),
  Line2D([],[],color=VERMILION,lw=.9,ls=(0,(3,2)),label='−0.02')]
 fig.legend(handles=handles,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.55,0),handlelength=1.4,
  columnspacing=.9,fontsize=7.5)
 fig.subplots_adjust(left=.3,right=.97,top=.92,bottom=.2,wspace=.18)
 save(fig,'fig2_worst_group')

def fig3():
 """Figure 3: verdict per sound group (Equation 4) as tiles, with the measured storage of each setting."""
 settings=[('sr32k','32 kHz'),('sr16k','16 kHz'),('sr8k','8 kHz'),('pcm8','8-bit'),('mp3_128','MP3 128'),
  ('mp3_64','MP3 64'),('mp3_32','MP3 32'),('opus_128','Opus 128'),('opus_64','Opus 64'),('opus_32','Opus 32')]
 family_gap={'pcm8':.45,'mp3_128':.45,'opus_128':.45}  # space between sample rate, bit depth, MP3 and Opus
 v=pd.read_csv(BASE/'results/06_metrics/verdicts.csv');v=v[v.group!='all']
 mb=pd.read_csv(BASE/'results'/'02_audio'/'storage.csv').set_index('version').encoded_mb_per_hour
 # Hatching gives "too much loss" a second cue besides colour (greyscale print, colour-vision deficiency).
 style={'Acceptable':(BLUE,None),'Not established':('#E3E3E3',None),'Too much loss':(VERMILION,'////')}
 blocks=[('clap','A',0.),('clap','B',3.45),('cnn','A',7.25),('cnn','B',10.7)]  # x of each three-tile block
 groups=list(GROUPS)
 plt.rcParams['hatch.linewidth']=.7
 fig,ax=plt.subplots(figsize=(COL_W,3.1))
 ys=[];y=0.
 rows=[]
 for k,(stg,label) in enumerate(settings):
  y+=family_gap.get(stg,0.)+(1 if k else 0);ys.append(y)
  ax.text(-.35,y,f'{mb[stg]:.1f}',ha='right',va='center_baseline',fontsize=8)
  for model,scen,x0 in blocks:
   d=v[(v.model==model)&(v.scenario==scen)&(v.setting==stg)].set_index('group')
   for g,group in enumerate(groups):
    verdict=d.loc[group,'verdict'];fc,hatch=style[verdict]
    ax.add_patch(Rectangle((x0+g+.05,y-.42),.9,.84,facecolor=fc,edgecolor='white',lw=.8,hatch=hatch))
    rows.append({'setting':stg,'mb_per_hour':round(mb[stg],1),'model':model,'scenario':scen,'group':group,'verdict':verdict})
 pd.DataFrame(rows).to_csv(OUT/'fig3_verdicts.csv',index=False)
 top=-1.0
 ax.text(-.35,top,'MB/h',ha='right',va='center',fontsize=8)
 for model,scen,x0 in blocks:ax.text(x0+1.5,top,scen,ha='center',va='center',fontsize=8.5)
 for name,xa,xb in [('CLAP',0.,6.45),('CNN',7.25,13.7)]:
  ax.plot([xa+.05,xb-.05],[top-.55]*2,color='#555555',lw=.7)
  ax.text((xa+xb)/2,top-1.0,name,ha='center',va='center',fontsize=9,fontweight='bold')
 for model,scen,x0 in blocks:
  for g,lab in enumerate(['Animal','Env.','Human']):
   ax.text(x0+g+.5,ys[-1]+.65,lab,ha='center',va='top',rotation=90,fontsize=7,color='#333333')
 ax.set_yticks(ys);ax.set_yticklabels([l for _,l in settings]);ax.tick_params(axis='y',length=0,pad=7)
 ax.set_xticks([]);ax.set_xlim(-2.5,13.75);ax.set_ylim(ys[-1]+3.1,top-1.5)
 for sp in ax.spines.values():sp.set_visible(False)
 handles=[Patch(facecolor=fc,edgecolor='white',hatch=h,label=lab) for lab,(fc,h) in style.items()]
 fig.legend(handles=handles,loc='lower center',ncol=3,frameon=False,fontsize=7.5,handlelength=1.0,
  handleheight=1.0,handletextpad=.4,columnspacing=.9,bbox_to_anchor=(.5,0.))
 fig.subplots_adjust(left=.21,right=.99,top=.99,bottom=.09)
 save(fig,'fig3_verdicts')

def fig4():
 """Figure 4: share of previously correct clips that became misclassified (Scenario A), by quarter of recorded level
 within class (level_z of Equation 5, quartiles per model and setting). 8-bit highlighted, other settings grey."""
 d=pd.read_csv(BASE/'results/07_fragility/clip_level_data.csv')
 d['quarter']=d.groupby(['model','setting']).level_z.transform(lambda x:pd.qcut(x,4,labels=False))+1
 t=d.groupby(['model','setting','quarter']).wrong_under_setting.agg(['size','mean']).reset_index()
 t=t.rename(columns={'size':'clips','mean':'share_misclassified'})
 t.to_csv(OUT/'fig4_level_quartiles.csv',index=False)
 fig,axes=plt.subplots(1,2,figsize=(COL_W,2.6))
 for ax,model in zip(axes,['clap','cnn']):
  m=t[t.model==model]
  for s in m.setting.unique():
   if s in ('pcm8','pcm8_bestgain'):continue
   r=m[m.setting==s];ax.plot(r.quarter,100*r.share_misclassified,color='#C8C8C8',lw=.8,zorder=1)
  r=m[m.setting=='pcm8_bestgain']
  ax.plot(r.quarter,100*r.share_misclassified,color=BLUE,lw=1.3,ls=(0,(3,2)),marker='o',mfc='white',ms=3.6,mew=1,zorder=3)
  r=m[m.setting=='pcm8']
  ax.plot(r.quarter,100*r.share_misclassified,color=VERMILION,lw=1.6,marker='o',ms=3.8,zorder=4)
  ax.set_title('CLAP' if model=='clap' else 'CNN',pad=4)
  ax.set_xticks([1,2,3,4]);ax.set_xticklabels(['Quietest','','','Loudest']);ax.set_xlim(.65,4.35)
  ax.set_ylim(0,25 if model=='clap' else 65)
  ax.yaxis.grid(True,color='#EEEEEE',lw=.6);ax.set_axisbelow(True)
 axes[0].set_ylabel('Previously correct clips\nmisclassified (%)')
 fig.supxlabel('Recorded level within class (quarters)',y=.17,fontsize=8.5)
 handles=[Line2D([],[],color=VERMILION,lw=1.6,marker='o',ms=3.8,label='8-bit'),
  Line2D([],[],color=BLUE,lw=1.3,ls=(0,(3,2)),marker='o',mfc='white',ms=3.6,label='8-bit, best-case gain'),
  Line2D([],[],color='#C8C8C8',lw=.8,label='Other settings')]
 fig.legend(handles=handles,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.53,0),handlelength=1.6,
  columnspacing=.8,fontsize=7.5)
 fig.subplots_adjust(left=.17,right=.95,top=.9,bottom=.3,wspace=.32)
 save(fig,'fig4_level_quartiles')

def figS3():
 """Figure S3 (Figure 4 in drafts 6 to 8): clip-level coefficients of Equation 5 with 95% recording-bootstrap
 intervals (Scenario A)."""
 settings=[('sr32k','32 kHz'),('sr16k','16 kHz'),('sr8k','8 kHz'),('pcm8','8-bit'),
  ('pcm8_bestgain','8-bit, best-case'),('mp3_128','MP3 128'),('mp3_64','MP3 64'),('mp3_32','MP3 32'),
  ('opus_128','Opus 128'),('opus_64','Opus 64'),('opus_32','Opus 32')]
 models={'clap':('CLAP',VERMILION,'o',-.17),'cnn':('CNN',GREEN,'s',.17)}
 d=pd.read_csv(BASE/'results/07_fragility/clip_level_coefficients.csv')
 d['term']=d.term.map(lambda t:'level' if t.startswith('level') else 'hf_share')
 order={s:k for k,(s,_) in enumerate(settings)}
 d=d[d.setting.isin(order)].assign(row=lambda x:x.setting.map(order)).sort_values(['term','model','row'])
 d.drop(columns='row').to_csv(OUT/'figS3_clip_coefficients.csv',index=False)
 fig,axes=plt.subplots(2,1,figsize=(COL_W,4.8),sharex=True)
 for ax,(term,title) in zip(axes,[('level',r'a) Recorded level, $\beta_\ell$'),
                                  ('hf_share',r'b) High-frequency share, $\beta_h$')]):
  ax.axvline(0,color='#888888',lw=.8,zorder=0)
  if term=='level':ax.axhspan(order['pcm8']-.5,order['pcm8']+.5,color='#EBEBEB',lw=0,zorder=-1)
  for m,(name,color,mk,off) in models.items():
   s=d[(d.model==m)&(d.term==term)].set_index('setting')
   for st,_ in settings:
    r=s.loc[st];y=order[st]+off
    if np.isnan(r.estimate):  # too few misclassified clips; an open marker keeps the model identity
     ax.plot(-1.1,y,mk,ms=3.8,mfc='white',mec=color,mew=.9)
     ax.text(-1.05,y,'not fitted',fontsize=7,color='#555555',ha='left',va='center')
    else:
     ax.errorbar(r.estimate,y,xerr=[[r.estimate-r.lo_2_5],[r.hi_97_5-r.estimate]],
      fmt=mk,color=color,ms=3.8,lw=.9,capsize=0)
  ax.set_yticks(range(len(settings)));ax.set_yticklabels([l for _,l in settings])
  ax.set_ylim(len(settings)-.5,-.5);ax.tick_params(axis='y',length=0)
  ax.set_title(title,loc='left')
 axes[1].set_xlim(-1.15,.6);axes[1].set_xticks([-1,-.5,0,.5])
 axes[1].set_xlabel('Coefficient (log-odds per SD)')
 handles=[Line2D([],[],marker=mk,color=c,ls='',markersize=4.5,label=n) for n,c,mk,_ in models.values()]
 fig.legend(handles=handles,loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.62,1.0))
 fig.subplots_adjust(left=.36,right=.97,top=.9,bottom=.09,hspace=.25)
 save(fig,'figS3_clip_coefficients')

if __name__=='__main__':
 OUT.mkdir(parents=True,exist_ok=True);fig2();fig3();fig4();figS3();class_scatter()
 print('Replotted Figures 2, 3, 4, S1, S2 and S3 at print size in PNG and SVG using Okabe-Ito colors')
