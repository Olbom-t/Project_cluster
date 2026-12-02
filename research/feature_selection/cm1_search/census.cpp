// Count exactly the union of protected-pair certificates over all partial partitions.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace std;
using I = int64_t;
using Bits = uint64_t;
constexpr int D=14, marker=1<<D, states=1<<(D+1), cap=512;
using Budgets=array<I,cap>;
int witnesses;
vector<Budgets> cost(states), upperBound(states);
using Live=array<Bits,cap/64>;
int words;
vector<Live> possible(states);
array<array<I,D+2>,D+2> stirling{};
array<I,D+1> unresolved{};
I explored=0, certifiedNodes=0, clearNodes=0;
int width(int s){return __builtin_popcount(s);}

void clearSubtree(int remaining,int used,bool emptyOmission){
    ++clearNodes;
    int r=width(remaining);
    for(int k=0;k<=r;++k){
        I total=stirling[r][k];
        if(!total) continue;
        I empty=(remaining&marker) ? (k ? stirling[r-1][k-1] : 0) : (emptyOmission?total:0);
        int blocks=used+k;
        if(blocks>=2) unresolved[blocks-2]+=empty;
        if(blocks>=1) unresolved[blocks-1]+=total-empty;
    }
}

void traverse(int remaining,int used,bool emptyOmission,Live live,const Budgets& budget){
    ++explored;
    // A block containing the omission marker may discard all its ordinary members.
    int pivot=remaining&-remaining, rest=remaining^pivot;
    for(int sub=rest;;sub=(sub-1)&rest){
        int block=sub|pivot, next=remaining^block;
        Live valid{};
        Budgets child;
        bool certified=false, survivor=false;
        for(int word=0;word<words && !certified;++word){
          Bits active=live[word]&possible[block][word];
          while(active){
            int w=word*64+__builtin_ctzll(active);
            active &= active-1;
            I balance=budget[w]-cost[block][w];
            if(balance<0) continue;
            if(upperBound[next][w]<=balance){
                certified=true;
                break;
            }
            valid[word] |= Bits(1)<<(w%64);
            child[w]=balance;
            survivor=true;
          }
        }
        bool empty=emptyOmission || block==marker;
        if(certified) ++certifiedNodes;
        else if(!survivor) clearSubtree(next,used+1,empty);
        else traverse(next,used+1,empty,valid,child);
        if(!sub) break;
    }
}

int main(int argc,char** argv){
    if(argc!=3) return 2;
    ifstream input(argv[1]), ranking(argv[2]);
    array<int,D> order{};
    for(auto& j:order) if(!(ranking>>j)) return 3;
    Budgets budget;
    I line1,line2,den;
    while(input>>line1>>line2>>den){
        int w=witnesses++;
        if(w>=cap) throw runtime_error("panel exceeds word size");
        array<I,D> delta{};
        for(auto& z:delta) input>>z;
        budget[w]=den/25;
        vector<I> sums(marker);
        for(int s=0;s<states;++s){
            if(s && s<marker){
                int j=__builtin_ctz(s), rest=s&(s-1);
                sums[s]=sums[rest]+delta[order[j]];
                upperBound[s][w]=upperBound[rest][w]+abs(delta[order[j]]);
            }
            if(s>=marker) upperBound[s][w]=upperBound[s^marker][w];
            cost[s][w]=s<marker?abs(sums[s]):0;
            if(cost[s][w]<=budget[w]) possible[s][w/64]|=Bits(1)<<(w%64);
        }
    }
    stirling[0][0]=1;
    for(int r=1;r<=D+1;++r)
        for(int k=1;k<=r;++k)
            stirling[r][k]=k*stirling[r-1][k]+stirling[r-1][k-1];
    words=(witnesses+63)/64;
    traverse(states-1,0,false,possible[0],budget);
    cout<<"dim,total,panel_open\n";
    for(int d=1;d<D-1;++d){
        I total=stirling[D][d+1]+stirling[D+1][d+1]-stirling[D][d];
        cout<<d<<","<<total<<","<<unresolved[d]<<"\n";
    }
    cerr<<"nodes "<<explored<<" proofs "<<certifiedNodes<<" clear "<<clearNodes<<"\n";
}
