// Same rules/evaluation as the bounded baseline, with a fixed-size transposition table.
#define reversi_q reversi_uncached_q
#include "reversi.cpp"
#undef reversi_q
#include <vector>

namespace {
struct Entry {
    U own=0,other=0;
    double value=0;
    uint64_t generation=0;
    int depth=0,flag=0;
};
struct Search {
    const Rules rules;
    std::vector<Entry>& table;
    uint64_t generation;
    static U mix(U x) {
        x^=x>>30; x*=0xbf58476d1ce4e5b9ULL;
        x^=x>>27; x*=0x94d049bb133111ebULL;
        return x^(x>>31);
    }
    double solve(U p,U o,int depth,double alpha,double beta) {
        int empty=rules.area-Rules::count(p|o);
        int keydepth=empty<=rules.exact ? -1 : std::max(depth,0);
        Entry& entry=table[(mix(p)^mix(o+0x9e3779b97f4a7c15ULL))&(table.size()-1)];
        double original_alpha=alpha,original_beta=beta;
        if(entry.generation==generation && entry.own==p && entry.other==o && entry.depth==keydepth) {
            if(entry.flag==0)return entry.value;
            if(entry.flag==1)alpha=std::max(alpha,entry.value);
            else beta=std::min(beta,entry.value);
            if(alpha>=beta)return entry.value;
        }
        U legal=rules.moves(p,o);
        double best;
        if(!legal) {
            best=rules.moves(o,p) ? -solve(o,p,depth,-beta,-alpha) : Rules::count(p)-Rules::count(o);
        } else if(depth<=0 && empty>rules.exact) {
            best=rules.eval(p,o);
        } else {
            struct Move {U bit,flip;double order;};
            std::array<Move,64> list; int length=0;
            while(legal) {
                U bit=legal&-legal;legal^=bit;U flip=rules.flips(p,o,bit);
                list[length++]={bit,flip,-rules.eval(o^flip,p|bit|flip)};
            }
            std::sort(list.begin(),list.begin()+length,[](const Move&a,const Move&b){return a.order>b.order;});
            best=-1000;
            for(int i=0;i<length;i++) {
                auto m=list[i];
                best=std::max(best,-solve(o^m.flip,p|m.bit|m.flip,depth-1,-beta,-alpha));
                alpha=std::max(alpha,best);
                if(alpha>=beta)break;
            }
        }
        // Recursive calls may have replaced this slot; overwrite only after reading it.
        entry={p,o,best,generation,keydepth,best<=original_alpha ? 2 : best>=original_beta ? 1 : 0};
        return best;
    }
};
}
extern "C" uint64_t reversi_q(int size,U own,U other,int depth,int exact,double*out) {
    // Per-thread bounded storage; a new generation prevents rule/depth leakage across queries.
    static thread_local std::vector<Entry> table(1<<18);
    static thread_local uint64_t generation=0;
    Search s{Rules(size,exact),table,++generation};
    U legal=s.rules.moves(own,other),original=legal;
    std::fill(out,out+s.rules.area+1,-1000.0);
    if(!legal) {
        if(s.rules.moves(other,own))out[s.rules.area]=-s.solve(other,own,depth,-1000,1000);
        return 0;
    }
    while(legal) {
        U bit=legal&-legal;legal^=bit;U flip=s.rules.flips(own,other,bit);
        out[__builtin_ctzll(bit)]=-s.solve(other^flip,own|bit|flip,depth-1,-1000,1000);
    }
    return original;
}
