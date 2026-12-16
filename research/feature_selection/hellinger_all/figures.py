from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np,pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
R=Path(__file__).resolve().parent/'results'
colors={1:'#828996',2:'#7951A6',3:'#284B68',4:'#007D6D',5:'#CA5527'}
names={1:'12.0-D',2:'12.0-D + a18',3:'Полное дерево',4:'Дерево · фиксация',5:'Дерево · переотбор'}
def render(df):
    with PdfPages(R/'Figures.pdf') as pdf:
        for key,title,subtitle,fields,arms in [
          ('dimensions','Насколько сократился профиль','Доля исключённых независимых координат. У вариантов 4 и 5 одинаковый исходный состав.',[('shrink','Сокращение, %')],[2,4]),
          ('width','Как изменилась ширина групп','Полный TV в процентных пунктах. Меньше — лучше. У вариантов 4 и 5 одна исходная разметка.',[('q','Общий Q95'),('worst','Худший групповой Q95')],[1,2,3,4]),
          ('stability','Что меняет повторный выбор признаков','Средние ARI на четырёх повторах каждой модели. Один исходный лист не даёт оценки устойчивости.',[('ariH','H  ·  без возвращения'),('ariM','M  ·  с возвращением')],[1,2,3,4,5])]:
            fig,axs=plt.subplots(2,len(fields),squeeze=False,figsize=(11.7,11.8))
            fig.subplots_adjust(left=.244,right=.958,top=.846,bottom=.092,hspace=.235,wspace=.12)
            fig.text(.028,.958,'PROJECT CLUSTER     /     24 КАМПАНИИ                                     ХЕЛЛИНГЕР   ×   a18d560b',size=10,color='#006B61',weight='bold')
            fig.text(.028,.913,title,size=21,weight='bold',color='#173853')
            fig.text(.028,.881,subtitle,size=11,color='#344D5E')
            for row,typ in enumerate(['Дума','Президент']):
                frame=df.query('type==@typ')
                labels=frame[frame.v==3].sort_values('id')
                ix=np.arange(len(labels))
                for col,(metric,head) in enumerate(fields):
                    ax=axs[row,col]
                    ax.set_title(head,fontsize=11,loc='left',pad=8,color='#244463',weight='bold')
                    if not col:ax.text(-.213 if len(fields)==1 else -.53,1.027,typ+'  '+('2021' if row==0 else '2024'),transform=ax.transAxes,color='#173853',weight='bold',fontsize=12)
                    ax.set_yticks(ix,labels=[f'{a.id:02}   {a.region.replace("город ","")}' for a in labels.itertuples()] if not col else [])
                    ax.set_ylim(len(ix)-.5,-.5)
                    for h in ix[::2]:ax.axhspan(h-.49,h+.49,color='#EFF4F7',zorder=-5)
                    ax.spines[:].set_visible(False)
                    ax.tick_params(length=0,pad=6,colors='#243C50',labelsize=9.4)
                    ax.grid(axis='x',color='#DFE5EB',lw=.8)
                    ax.set_axisbelow(True)
                    if key=='dimensions':ax.set_xlim(-2,82)
                    elif key=='width':ax.set_xlim(0,5*np.ceil(20*df[metric].max()))
                    else:ax.set_xlim(min(-.03,df[metric].min()-.03),1.04)
                    for off,v in zip(np.linspace(-.24,.24,len(arms)),arms):
                        vals=frame[frame.v==v].set_index('id').loc[labels.id,metric].values
                        if key!='stability':vals=vals*100
                        if key=='dimensions':
                            ax.barh(ix+off,vals,height=.31,color=colors[v])
                            for j,u in enumerate(vals):ax.text(u+.6,j+off,f'{u:.1f}'.replace('.',','),va='center',color=colors[v],fontsize=9)
                        else:
                            ax.scatter(vals,ix+off,s=24,color=colors[v],marker='o',zorder=4)
                            for j,u in enumerate(vals):
                                if np.isnan(u):ax.text(.01,j+off,'–',color=colors[v],va='center',fontsize=11)
                    if key!='stability':
                        for j,k in enumerate(labels.k):
                            if k==1:ax.text(.993,j,'¹',transform=ax.get_yaxis_transform(),ha='right',color='#A9472A',size=13)
            fig.legend([Line2D([],[],color=colors[v],marker='o',ls='') for v in arms],[names[v] for v in arms],loc='lower center',bbox_to_anchor=(.5,.034),frameon=False,ncol=len(arms),fontsize=11)
            fig.text(.028,.016,'¹ Полное дерево не разделилось. Ширина всей совокупности не доказывает качества типологии.' if key!='stability' else 'Прочерк — нет разделения на исходных голосах. Для закреплённого состава дерево строится заново.',size=9,color='#536474')
            pdf.savefig(fig);fig.savefig(R/(key+'.png'),dpi=150)
            plt.close(fig)
if __name__=='__main__':render(pd.read_csv(R/'summary.csv'))
