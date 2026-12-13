"""Figure 4 of the paper: sound-group confusion matrices (Scenario A), one 3x3 matrix per setting and model.

Draws the values of results/06_metrics/group_confusion.csv (from code/group_confusion.py); nothing is recomputed.
The style and the output folder come from redraw_manuscript_figures.py, which must sit next to this file."""
import pandas as pd
import matplotlib.pyplot as plt
from redraw_manuscript_figures import BASE, OUT, COL_W, save

SETTINGS=[('ref','Reference'),('sr32k','32 kHz'),('pcm8','8-bit')]
MODELS=[('cnn','CNN'),('clap','CLAP')]
GROUPS=['animal','environment','human']

def main():
 d=pd.read_csv(BASE/'results/06_metrics/group_confusion.csv')
 d=d[['model','setting','true_group','predicted_group','share']]
 OUT.mkdir(parents=True,exist_ok=True)
 d.to_csv(OUT/'fig_group_confusion.csv',index=False)
 v=d.set_index(['model','setting','true_group','predicted_group']).share*100
 fig,axes=plt.subplots(2,3,figsize=(COL_W,1.95))
 for i,(model,model_name) in enumerate(MODELS):
  for j,(setting,setting_name) in enumerate(SETTINGS):
   ax=axes[i,j]
   m=[[v[model,setting,t,p] for p in GROUPS] for t in GROUPS]
   ax.imshow(m,cmap='Blues',vmin=0,vmax=100,aspect='auto')
   for r in range(3):
    for c in range(3):
     ax.text(c,r,f'{m[r][c]:.1f}',ha='center',va='center',fontsize=7,color='white' if m[r][c]>55 else '#111111')
   for s in ax.spines.values():s.set_visible(True);s.set_color('#555555');s.set_linewidth(.6)
   ax.tick_params(length=0,pad=1.5,labelsize=7.5)
   ax.set_xticks(range(3));ax.set_yticks(range(3))
   ax.set_xticklabels(['A','E','H'] if i==1 else []);ax.set_yticklabels(['A','E','H'] if j==0 else [])
   if i==0:ax.set_title(setting_name,pad=3,fontsize=8.5)
  axes[i,0].set_ylabel(f'{model_name}: true',labelpad=2,fontsize=8)
 fig.supxlabel('Predicted group',y=.005,x=.55,fontsize=8)
 fig.subplots_adjust(left=.12,right=.99,top=.91,bottom=.155,wspace=.08,hspace=.12)
 save(fig,'fig_group_confusion')
 print('Drew Figure 4 (sound-group confusion matrices)')

if __name__=='__main__':main()
