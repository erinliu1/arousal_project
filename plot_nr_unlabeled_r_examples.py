"""Zoom two nearest-snapped NR -> unlabeled -> R transitions."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

OUTPUT_DIR=Path('plots/arousal_transition_exploration')
EXAMPLES=(('AAN_03','run01',788),('AAN_05','run02',2238))


def main():
    transitions=pd.read_csv(OUTPUT_DIR/'all_bounded_NR_transitions.csv')
    transitions=transitions.loc[transitions.transition.eq('NR_to_unlabeled_to_R')]
    root=Path('plots/non_responsiveness/T_min=20,BP=nearest')
    nr=pd.concat([pd.read_csv(root/name) for name in
        ('non_responsive_intervals.csv','non_responsive_end_intervals.csv','non_responsive_whole_runs.csv')])
    r=pd.read_csv('plots/responsiveness/W=30,S=1,N_min=8,G_max=4,BP=nearest/responsive_intervals.csv')
    for participant,run,start in EXAMPLES:
        selected=transitions.loc[transitions.participant.eq(participant)&transitions.run.eq(run)&transitions.nonresponsive_start_TR.eq(start)]
        assert len(selected)==1
        t=selected.iloc[0]
        end=int(t.nonresponsive_end_TR_exclusive)
        r_start,r_end=int(t.next_interval_start_TR),int(t.next_interval_end_TR_exclusive)
        n=nr.loc[nr.participant.eq(participant)&nr.run.eq(run)]
        responsive=r.loc[r.participant.eq(participant)&r.run.eq(run)]
        assert not ((n.start_TR<r_start)&(n.end_TR>end)).any()
        assert not ((responsive.start_TR<r_start)&(responsive.end_TR>end)).any()
        left=max(0,start-40);right=r_end+10
        fig,ax=plt.subplots(figsize=(12,4),layout='constrained')
        for frame,color,alpha in ((n,'#E15759',.17),(responsive,'#59A14F',.2)):
            for row in frame.loc[frame.start_TR.lt(right)&frame.end_TR.gt(left)].itertuples():
                ax.axvspan(row.start_TR,row.end_TR,color=color,alpha=alpha,linewidth=0)
        raw=np.load(Path('raw_data')/participant/run/'bps.npy')
        presses=np.unique(np.floor(raw/.98+.5).astype(int))
        assert end in presses
        presses=presses[(presses>=left)&(presses<=right)]
        ax.vlines(presses,.42,.58,color='#222222',linewidth=1.8,zorder=3)
        ax.axvline(end,color='red',linestyle='--',linewidth=2,zorder=4)
        for center,text,color in (((start+end)/2,f'NR = {end-start} TRs','#8c2528'),
                                  ((r_start+r_end)/2,f'R = {r_end-r_start} TRs','#286c2a')):
            ax.text(center,.87,text,ha='center',va='center',fontsize=18,color=color)
        ax.text((end+r_start)/2,.72,f'Unlabeled\n{r_start-end} TRs',ha='center',va='center',fontsize=15,color='.3')
        ax.set_title(f'{participant} {run}',fontsize=24,pad=16)
        ax.set_xlim(left,right);ax.set_ylim(0,1.1);ax.set_yticks([])
        ax.set_xlabel('TR',fontsize=19);ax.tick_params(axis='x',labelsize=16,width=1.8,length=7)
        ax.grid(axis='x',alpha=.15);ax.spines[['top','right','left']].set_visible(False)
        ax.spines['bottom'].set_linewidth(1.8)
        handles=[Patch(facecolor='#E15759',alpha=.17,label='Non-responsive interval'),
                 Patch(facecolor='white',edgecolor='.75',label='Unlabeled'),
                 Patch(facecolor='#59A14F',alpha=.2,label='Responsive interval'),
                 Line2D([],[],marker='|',linestyle='none',color='#222222',markersize=13,label='Nearest-snapped press')]
        fig.legend(handles=handles,loc='outside lower center',ncol=4,fontsize=11,frameon=False)
        output=OUTPUT_DIR/f'NR_to_unlabeled_to_R,{participant}_{run},start={start}.png'
        fig.savefig(output,dpi=200);plt.close(fig)
        print(f'Saved {output}: NR={end-start}, unlabeled={r_start-end}, R={r_end-r_start} TRs')


if __name__=='__main__':main()
