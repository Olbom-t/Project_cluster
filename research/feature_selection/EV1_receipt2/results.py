"""Downloadable EV1 audit and scientific tables for the eight fixed campaign identifiers."""
from collections import defaultdict
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from scipy.stats import binomtest, t

from intake2 import D,P
sys.path.insert(0,str(P/'EV1_results'))
from publish import branches,common,interval,gate

MODELS=('hyper','multi')
OUT=D/'tables'
OUT.mkdir(exist_ok=True)
T=defaultdict(list)

def src(folder,tag):
    return pd.read_csv(D/'runs'/folder/f'{tag}.csv',dtype={'s':str})
def add(key,i,data):
    frame=pd.DataFrame(data).copy()
    frame.insert(0,'ID',i)
    T[key].append(frame)
def result(key):
    return pd.concat(T[key],ignore_index=True)
def status_bin(low,high):
    return 'подтверждена' if low>=.8 else 'не подтверждена' if high<.8 else 'недостаточно данных'
def and_status(values):
    return 'не подтверждена' if 'не подтверждена' in values else 'подтверждена' if set(values)=={'подтверждена'} else 'недостаточно данных'
def group_names(s, names):
    get=[int(a) for a in s.split('.')]
    return [next((' + '.join(ns for j,ns in enumerate(names) if (1<<j)&z) for z in get if z&(1<<l)),None) for l in range(len(names))]
def summarize(entry):
    i=entry.id
    inp=pd.read_csv(D/'normalized'/f'{i}.csv')
    names=[k.removeprefix('votes | ') for k in inp.columns[2:]]
    num=len(names)
    labels=src('B_labels',f'{i}_adaptive')
    assert inp[['uik','source_line']].equals(labels[['uik','source_line']])
    assert labels.uik.is_unique and labels.label.notna().all() and len(labels)==entry.eligible
    dec=src('decisions',i).query("mode=='default'").iloc[0]
    orig_b=src('B_choices',i).set_index('mode')
    a=src('A',i).iloc[0]
    y=labels.label
    assert not orig_b.reduced.any() and y.equals(src('labels',i).full.rename('label'))
    assert y.equals(src('B_labels',f'{i}_fixed').label)
    g=src('groups',i).query('alg==@dec.alg and k==@dec.k').sort_values('group').set_index('group')
    assert np.array_equal(g.n, y.value_counts().sort_index()) and len(g)==dec.k
    for lev in (5,10,15,20):
        for col,stat in [('q','obs'),('upper','c')]:
            count=int(g.loc[g[col]<=lev/100,'n'].sum())
            assert np.isclose(count/len(y),dec[f'{stat}{lev}'])
            add('coverage',i,[dict(level_pp=lev,estimate=stat,n_UIK=count,N=len(y),fraction=count/len(y))])
    candidate=src('B_candidates',i)
    candidate['именованный_состав']=[' | '.join(branches(s,names)) for s in candidate.s]
    add('candidates',i,candidate)
    add('selection_A',i,[a.to_dict()]);add('selection_B',i,orig_b.reset_index())
    add('structural_grid',i,src('grid',i))
    add('structure_choice',i,[dec.to_dict()])
    fgrid=src('fixed_grid',i).query('alg==@dec.alg and k==@dec.k')
    fgroups=src('fixed_groups',i).query('alg==@dec.alg and k==@dec.k')
    add('fixed',i,fgrid)
    reason=('У всех номинантов обоих режимов C10 ниже 0,90' if not candidate.absolute.any() else
            'Номинанты с абсолютным допуском не прошли совокупную проверку формы и устойчивости')
    details=group_names(a.s,names)
    for j,name in enumerate(names):
        add('features',i,[dict(номер=j+1,признак=name,голоса=int(inp.iloc[:,j+2].sum()),A_блок=details[j],
                            A_решение='исключён' if details[j] is None else 'сохранён отдельно' if details[j]==name else 'объединён',
                            A_основание='максимум TV и ошибка реконструкции в допуске' if a.dim<num-1 else 'в банке нет сертифицированного сокращения',
                            Б_решение='сохранён отдельно',Б_основание=reason)])
    row=dict(массив=entry.file,выборка='внешняя EV1',статус='расчёт завершён',
             УИК=len(y),признаков=num,размерность_исходная=num-1,A_dim=int(a.dim),
             Б_dim=int(orig_b.loc['adaptive','dim']),сохранено=num,агрегировано=0,исключено=0,
             признаки=' | '.join(names),решение=reason,алгоритм=dec.alg,k=int(dec.k),база_Q95=dec.q,
             изменение_Q95=orig_b.loc['adaptive','q']-dec.q,**common(dec),
             доля_крупнейшей=dec.big/len(y),источник='12.0-D-EV1, вторая поставка',
             строк_территории=entry.raw_rows-entry.empty,примечание={
               13:'19 УИК вне поставки; 1 898 из 1 917 участковых записей основного архива.',
               14:'Повторно использованы результаты той же кампании, с тем же SHA-256 и семенами.',
               15:'397 полностью пустых строк исключены.',
               19:'Два служебных счётчика одной УИК расходятся с публичной копией; голоса совпадают.',
               20:'Исключён отдельный агрегат ДЭГ без номера УИК.'}.get(i,'Все переданные УИК учтены.'))
    all_cost=src('timing',i).iloc[0].seconds
    rss=src('timing',i).iloc[0].maxrss_KiB
    rep_status=defaultdict(list);ari_status=[]
    for m in MODELS:
        peers=[];grps=[];base_peers=[];ari_rows=defaultdict(list);matched=defaultdict(list)
        for j in range(32):
            tag=f'{i}_{m}_{j:02}'
            choices=src('B_choices',tag).set_index('mode')
            opt=src('outer',tag).set_index('mode')
            a1=src('A',tag).iloc[0]; tm=src('timing',tag).iloc[0]
            all_cost+=tm.seconds;rss=max(rss,tm.maxrss_KiB)
            for mode,z in opt.iterrows():
                ari_rows['full_'+mode].append((z.ari,int(z.k),z.alg))
            for mode,z in choices.iterrows():
                ari_rows['B_'+mode].append((z.ari_procedure,int(z.k),z.alg))
                matched['B_'+mode].append((z.s,int(z.dim)))
            matched['A'].append((a1.s,int(a1.dim)))
            b=choices.loc['adaptive']
            rec=dict(model=m,rep=j,seed=8121000+i*1000+100000*(m=='multi')+j,A=a1.s,A_dim=a1.dim,
                     A_exact=a1.exact,A_maxloss=a1.maxloss,A_reconstruction=a1.reconstruction,
                     B_fixed=choices.loc['fixed','s'],B=b.s,B_dim=b.dim,alg=b.alg,k=b.k,
                     ARI_B=b.ari_procedure,seconds=tm.seconds,maxrss_KiB=tm.maxrss_KiB)
            add('replays',i,[rec])
            peers.append(np.load(D/'runs/B_peers'/f'{tag}.npy'))
            grps.append(src('B_groups',tag).sort_values('group').J.values)
            with np.load(D/'runs/peers'/f'{tag}.npz') as p:base_peers.append(p['joint'])
        for arm,values in ari_rows.items():
            est=interval([z[0] for z in values]); st=gate(est['mean'],est['low'],est['high'],m) if arm=='B_adaptive' else ''
            x=dict(model=m,procedure=arm,same_k=np.mean([z[1]==dec.k for z in values]),
                   same_alg=np.mean([z[2]==dec.alg for z in values]),same_structure=np.mean([tuple(z[1:])==(dec.k,dec.alg) for z in values]),
                   **est,criterion=st)
            add('ARI',i,[x])
            if arm=='B_adaptive':
                ari_status.append(st)
                row.update({f'ARI_Б_{m}':est['mean'],f'ARI_low_{m}':est['low'],f'ARI_high_{m}':est['high'],
                            f'R_Б_{m}':est['R'],f'повтор_структуры_{m}':x['same_structure']})
        for arm,items in matched.items():
            orig_s=a.s if arm=='A' else orig_b.loc[arm.removeprefix('B_'),'s']
            dim=a.dim if arm=='A' else orig_b.loc[arm.removeprefix('B_'),'dim']
            for metric,tests in [('точный состав',[z[0]==orig_s for z in items]),
                                 ('есть сокращение',[z[1]<num-1 for z in items]),('та же размерность',[z[1]==dim for z in items])]:
                hit=sum(tests);ci=binomtest(hit,32).proportion_ci(.95,method='exact')
                status=status_bin(ci.low,ci.high) if metric=='точный состав' else ''
                add('repeatability',i,[dict(model=m,branch=arm,metric=metric,hits=hit,R=32,rate=hit/32,low=ci.low,high=ci.high,criterion=status)])
                if metric=='точный состав':
                    rep_status[arm].append(status)
                    if arm in ('A','B_adaptive'):
                        name='A' if arm=='A' else 'Б'
                        row[f'состав_{name}_{m}']=hit/32
        labels['J_'+m]=np.mean(peers,axis=0)
        labels['weak_'+m]=labels['J_'+m]<.5
        g['J_'+m]=np.mean(grps,axis=0)
        g['weak_UIK_'+m]=labels.groupby('label')['weak_'+m].mean()
        g['fixed_J_'+m]=fgroups.query('model==@m').set_index('group').J
        fx=fgrid.query('model==@m').iloc[0]
        row.update({f'R_A_{m}':32,f'ARI_фикс_{m}':fx.ari,f'слабые_Б_{m}':labels['weak_'+m].mean(),
                    f'слабые_перевыбор_структуры_{m}':float(np.mean(np.mean(base_peers,0)<.5)),
                    f'слабые_группы_{m}':(g['J_'+m]<.5).mean()})
    row.update(время_задач_с=all_cost,пик_процесса_МиБ=rss/1024,ARI_исход=and_status(ari_status),
               C10_достигнут=bool(dec.c10>=.90),основной_успех=bool(dec.c10>=.90 and and_status(ari_status)=='подтверждена'),
               A_состав_исход=and_status(rep_status['A']),Б_состав_исход=and_status(rep_status['B_adaptive']))
    add('groups',i,g.reset_index());add('labels',i,labels);add('external_8',i,[row])
    return row

def export():
    registry=pd.read_csv(D/'registry.csv')
    for r in registry.itertuples():summarize(r)
    historical=pd.read_csv(P/'EV1_results/tables/summary_20.csv').query('ID<=12').copy()
    summed=pd.concat([historical,result('external_8')],ignore_index=True)
    summed.insert(2,'год',np.where(summed.массив.str.contains('дума',case=False),2021,2024))
    assert summed.ID.tolist()==list(range(1,21)) and summed.УИК.notna().all()
    T['summary_20']=[summed]
    for k in T:result(k).to_csv(OUT/f'{k}.csv',index=False,encoding='utf-8-sig')
    assert len(result('replays'))==512 and result('replays').seed.nunique()==512
    assert len(result('labels'))==8990
    assert not result('labels').duplicated(['ID','uik']).any()
    assert result('labels').groupby('ID').label.nunique().tolist()==result('external_8').k.tolist()
    return summed

if __name__=='__main__':export()
