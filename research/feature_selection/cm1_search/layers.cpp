// Counterexample-guided search in the layers of smallest dimension.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <vector>
using namespace std;
using I=int64_t;
using Bits=uint64_t;
constexpr int D=14, ALL=(1<<D)-1, MAX=512;
struct Core { I line, label, n; array<I,D> x; };
struct Pair { I a,b,den; array<I,D> z; };
vector<Core> core;
vector<Pair> panel;
vector<array<int,MAX>> cost(ALL+1);
vector<array<Bits,MAX/64>> eligible(ALL+1);
set<string> archived;
ofstream additions,promising,logfile;
int found=0, layer=0;
I visited=0,oracles=0;
array<int,4> groups;

void add(const Pair& p){
    int w=panel.size();
    panel.push_back(p);
    vector<I> z(ALL+1);
    for(int s=0;s<=ALL;++s){
        if(s) z[s]=z[s&(s-1)]+p.z[__builtin_ctz(s)];
        if(abs(z[s])>INT32_MAX) throw runtime_error("cost overflow");
        cost[s][w]=abs(z[s]);
        if(25*abs(z[s])<=p.den) eligible[s][w/64]|=Bits(1)<<(w%64);
    }
}
string mask(int k){
    auto sorted=groups;
    sort(sorted.begin(),sorted.begin()+k);
    string s;
    for(int j=0;j<k;++j) s+=(j?".":"")+to_string(sorted[j]);
    return s;
}
bool refine=false;
void check(int k){
    ++visited;
    for(size_t word=0;word<(panel.size()+63)/64;++word){
        Bits viable=~Bits(0);
        for(int j=0;j<k;++j) viable&=eligible[groups[j]][word];
        while(viable){
            int w=64*word+__builtin_ctzll(viable);
            viable&=viable-1;
            I sum=0;
            for(int j=0;j<k;++j) sum+=cost[groups[j]][w];
            if(25*sum<=panel[w].den) return;
        }
    }
    ++oracles;
    vector<array<I,4>> projected(core.size());
    for(size_t u=0;u<core.size();++u)
        for(int j=0;j<k;++j)
            for(int b=groups[j];b;b&=b-1) projected[u][j]+=core[u].x[__builtin_ctz(b)];
    Pair best{}; int freeBest=-1, inspected=0; double roomBest=-1;
    for(size_t i=0;i<core.size() && inspected<(refine?128:1);++i) for(size_t j=0;j<i && inspected<(refine?128:1);++j){
        const auto& a=core[i]; const auto& b=core[j];
        if(a.label==b.label) continue;
        I den=a.n*b.n,dist=0;
        for(int h=0;h<k;++h) dist+=abs(projected[i][h]*b.n-projected[j][h]*a.n);
        if(25*dist>den) continue;
        Pair p{a.line,b.line,den,{}};
        I f=0;
        for(int h=0;h<D;++h){p.z[h]=a.x[h]*b.n-b.x[h]*a.n; f+=abs(p.z[h]);}
        if(double(f)/(2*den)<=.10+1e-12) continue;
        ++inspected;
        auto differences=p.z;
        for(auto& val:differences) val=abs(val);
        sort(differences.begin(),differences.end());
        int free=0; I budget=den/25-dist;
        while(free<D && 2*differences[free]<=budget) budget-=2*differences[free++];
        double room=double(budget)/den;
        if(free>freeBest || (free==freeBest && room>roomBest)){
            best=p;freeBest=free;roomBest=room;
        }
    }
    if(inspected){
        const auto& p=best;
        add(p);
        additions<<p.a<<" "<<p.b<<" "<<p.den;
        for(auto v:p.z) additions<<" "<<v;
        additions<<"\n";
        return;
    }
    string s=mask(k);
    if(!archived.count(s)){
        promising<<s<<","<<layer<<"\n";
        ++found;
    }
}
bool stop(){return found==2 || panel.size()>=(refine?MAX:128);}
void split(int remaining,int k,int at){
    if(stop()) return;
    if(k==1){groups[at]=remaining; check(at+1); return;}
    int first=remaining&-remaining, rest=remaining^first;
    for(int s=rest;;s=(s-1)&rest){
        int next=rest^s;
        if(__builtin_popcount(next)>=k-1){
            groups[at]=first|s;
            split(next,k-1,at+1);
            if(stop()) return;
        }
        if(!s) break;
    }
}
int main(int argc,char** argv){
    if(argc<2 || argc>3) return 2;
    refine=argc==3;
    string dir=argv[1];
    ifstream c(dir+"/core.txt"), pairs(dir+(refine?"/all_pairs.txt":"/pairs.txt")), known(dir+"/fitted.txt");
    Core u;
    while(c>>u.line>>u.label>>u.n){for(auto& v:u.x)c>>v; core.push_back(u);}
    Pair p;
    while(pairs>>p.a>>p.b>>p.den){for(auto& v:p.z)pairs>>v; add(p);}
    if(core.empty()||panel.empty()) return 3;
    string s;while(known>>s)archived.insert(s);
    additions.open(dir+(refine?"/refined.txt":"/additional.txt")); promising.open(dir+(refine?"/refined_candidates.csv":"/global_candidates.csv"));
    logfile.open(dir+(refine?"/refined_log.csv":"/layer_log.csv")); logfile<<"dim,visited,oracle,panel_size,complete\n";
    promising<<"mask,dim\n";
    for(layer=2;layer<=3 && !stop();++layer){
        visited=oracles=0;
        for(int omitted=0;omitted<ALL && !stop();++omitted){
            int k=layer+(omitted==0);
            if(__builtin_popcount(ALL^omitted)>=k) split(ALL^omitted,k,0);
        }
        logfile<<layer<<","<<visited<<","<<oracles<<","<<panel.size()<<","<<!stop()<<"\n";
    }
}
