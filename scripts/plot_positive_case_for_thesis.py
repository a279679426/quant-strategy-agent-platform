"""Plot all six configurations of the disclosed strategy-specific case."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.font_manager import FontProperties

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'docs/positive-case-20261125'
OUT=ROOT.parent/'revision_work/positive_case_1126'
OUT.mkdir(exist_ok=True)
df=pd.read_csv(DATA/'case_nav_means.csv',index_col=0,parse_dates=True)
font=FontProperties(fname='/System/Library/Fonts/Supplemental/Songti.ttc',size=14)
plt.rcParams.update({'font.size':12,'axes.unicode_minus':False,
    'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#a1adb8'})
fig,ax=plt.subplots(figsize=(8,4.3),layout='constrained')
configurations=[('base','原始模板','#343e4a','-'),('random','随机搜索','#9ea7b1','--'),
    ('grid','稀疏网格','#8581a5','-.'),('single','单智能体','#cc8b45','-'),
    ('no_review','无模型评审','#548b70','-'),('full','完整协同','#126782','-')]
for key,label,color,style in configurations:
    ax.plot(df.index,1+df[key],color=color,ls=style,lw=2.7 if key=='full' else 1.5,label=label)
ax.set_ylabel('平均归一化净值',fontproperties=font)
ax.grid(axis='y',color='#e7ecef',lw=.8)
ax.legend(prop=font,ncol=3,frameon=False,loc='lower center',bbox_to_anchor=(.5,1.01),columnspacing=1.5)
ax.xaxis.set_major_locator(mdates.MonthLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax.set_xlim(df.index.min(),df.index.max())
ax.margins(y=.13)
fig.savefig(OUT/'positive_case_nav_thesis.png',dpi=300)
plt.close(fig)
print(OUT/'positive_case_nav_thesis.png')
