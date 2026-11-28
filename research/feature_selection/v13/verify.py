from study13 import *
from scipy.stats import binom
import hashlib
from openpyxl import load_workbook

def verify():
    # Direct finite-sample identity for the multinomial risk contrast.
    for N in (3,11):
        for prob in (.02,.58):
            counts=np.arange(N+1)
            p=np.column_stack([counts/N,1-counts/N]);theta=np.array([prob,1-prob]);w=np.array([.3,.7])
            truth=np.sum((w-theta)**2)-np.sum((p-theta)**2,axis=1)
            est=lossrows(p,np.full(len(p),N),(0,1),w)
            assert abs(binom.pmf(counts,N,prob)@(est-truth))<1e-12
    for file in (ROOT/'DESIGN.sha256',ROOT/'PREFIX.sha256',ROOT/'BOUNDS_CORRECTION.sha256'):
        for row in file.read_text().splitlines():
            digest,name=row.split()
            p=ROOT/name if not (file.name=='DESIGN.sha256' and name=='study13.py') else ROOT/'archive/study13_initial.py.txt'
            assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
    wb=load_workbook(ROOT/'AUDIT_13.xlsx',read_only=True)
    for sheet,n in [('Сводка 20',20),('Метки и окружение',38733),('Отказы 12',106),('Повторы 13.1',640)]:
        assert wb[sheet].max_row==n+1
    wb.close()
    rows=pd.read_csv(ROOT/'tables/Сводка 20.csv')
    for r in rows.itertuples():
        f,c,ids=load(r.ID);y=pd.read_csv(R/'prefix_labels'/f'{r.ID:02}.csv')
        assert f.equals(y[['source_line','uik']]) and y.label.nunique()==r.k13 and len(y)==r.n
        drawlog=pd.read_csv(R/'prefix_outer'/f'{r.ID:02}.csv');assert len(drawlog)==32 and len(drawlog.drop_duplicates(['rep','model']))==32
    assert len(list((R/'synthetic_legacy').glob('*.csv')))==60
    print('20 files / 38 733 assignments / 640 real outer replays 13.1 / 60 paired synthetic files / 106 archived candidate-arm decisions verified')
if __name__=='__main__':verify()
