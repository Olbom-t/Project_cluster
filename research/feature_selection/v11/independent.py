import numpy as np
NAMES={1:"Тройное точное дублирование",2:"Два независимых точных блока",3:"Приближённое дублирование",4:"Слабый уникальный контраст",5:"Совместный сигнал",6:"Нестабильный блок",7:"Гладкий градиент",8:"Пять типов без дубликатов"}
def generate(sc,rep):
    rng=np.random.default_rng(np.random.SeedSequence([20261125,11011,sc,rep]))
    n=180;tier=rep%3
    budgets=[(60,180),(240,640),(900,1600)]
    N=rng.integers(*budgets[tier],size=n)
    k=3 if sc<=3 or sc==6 else 5 if sc==8 else 4
    y=np.arange(n)%k;rng.shuffle(y);blocks=[]
    if sc<=3: p=.15+.55*np.eye(3)[y]
    elif sc in (4,5):
        a=y//2;b=y%2;contrast=.05 if sc==4 else .20
        p=np.column_stack([.14+.22*a,.36-.22*a,.25+contrast*(b-.5),.25-contrast*(b-.5)])
    elif sc==6:
        u=rng.beta(.5,.5,n);mass=.12
        p=np.column_stack([(.22+.34*np.eye(3)[y])*(1-mass),mass*u,mass*(1-u)]);blocks=[(3,4)]
    elif sc==7:
        u=rng.random(n);p=np.column_stack([.12+.42*u,.60-.42*u,.13+.07*u,.15-.07*u]);y=None
    else:p=.075+.625*np.eye(5)[y]
    # Keep totals commensurate across scenarios even for integer-exact splits.
    scale=3 if sc==1 else 2 if sc==2 else 1
    c=np.stack([rng.multinomial(max(1,int(t)//scale),row) for t,row in zip(N,p)])
    if sc==1:
        a,b,h=c.T;c=np.column_stack([3*a,3*b,h,h,h]);blocks=[(2,3,4)]
    elif sc==2:
        a,b,h=c.T;c=np.column_stack([a,a,b,b,2*h]);blocks=[(0,1),(2,3)]
    elif sc==3:
        a,b,h=c.T
        # Rounding error and independent +/- one vote perturb the near half split.
        half=np.clip(a//2+rng.integers(-1,2,n),0,a)
        c=np.column_stack([half,a-half,b,h]);blocks=[(0,1)]
    return c,y,blocks
