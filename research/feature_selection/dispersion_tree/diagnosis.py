import json
from scipy.special import entr
from archived import HERE,np,pd,archive,load

def main():
    rows=[]
    for i in [5,7,19]:
        path=archive(i)
        keys,x,*_=load(i)
        a=pd.read_csv(path/'assignments.csv')
        np.testing.assert_array_equal(keys.source_line,a.source_line)
        z=np.sqrt((x+.5)/(x.sum(1,keepdims=True)+x.shape[1]/2))
        tree=json.loads((path/'tree.json').read_text())
        for node in tree:
            if 'label' not in node or 'gain' not in node:continue
            g=node['label']+1
            u=z[a.group==g]
            m,d=u.shape
            c=u-u.mean(0)
            w,V=np.linalg.eigh(c.T@c)
            v=V[:,-1];v*=np.sign(v[np.argmax(abs(v))])
            s=u@v;order=np.argsort(s,kind='stable')
            ranks=np.arange(2,m-1);ranks=ranks[s[order[ranks-1]]<s[order[ranks]]]
            sums=c[order].cumsum(0)[ranks-1]
            reduction=(sums*sums).sum(1)*m/(ranks*(m-ranks))
            best=reduction.argmax();j=ranks[best];p=j/m
            fit=-m*(d-1)/2*np.log(max(1-reduction[best]/np.trace(c.T@c),np.finfo(float).eps))
            mix=m*(entr(p)+entr(1-p));bic=d*np.log(m)/2
            total=fit-mix-bic-node['boundary_entropy']
            np.testing.assert_allclose(total,node['gain'],atol=1e-7)
            rows.append(dict(id=i,group=g,n=m,left=j,right=m-j,geometry=fit,labels=mix,bic=bic,noise=node['boundary_entropy'],gain=total))
    df=pd.DataFrame(rows);df.to_csv(HERE/'decomposition.csv',index=False)
    print(df.query('n>=500 or n==56').round(1).to_string(index=False))
if __name__=='__main__':main()
