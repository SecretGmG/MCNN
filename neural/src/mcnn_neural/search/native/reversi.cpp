// Bounded alpha-beta teaching baseline, not a tournament-strength engine.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
using U = uint64_t;
struct Rules {
    int n, area, exact; U full, notleft, notright;
    Rules(int size, int e): n(size),area(n*n),exact(e) {
        full=area==64 ? ~U(0) : (U(1)<<area)-1;
        U left=0; for(int r=0;r<n;r++) left|=U(1)<<(r*n);
        notleft=full^left; notright=full^(left<<(n-1));
    }
    U shift(U b,int d) const {
        switch(d) {
            case 0: return (b<<1)&notleft;
            case 1: return (b>>1)&notright;
            case 2: return (b<<n)&full;
            case 3: return b>>n;
            case 4: return (b<<(n+1))&notleft;
            case 5: return (b<<(n-1))&notright;
            case 6: return (b>>(n-1))&notleft;
            default:return (b>>(n+1))&notright;
        }
    }
    U moves(U p,U o) const {
        U out=0;
        for(int d=0;d<8;d++) {
            U line=shift(p,d)&o;
            for(int i=0;i<n-2;i++) line|=shift(line,d)&o;
            out|=shift(line,d);
        }
        return out & (full^(p|o));
    }
    U flips(U p,U o,U b) const {
        U out=0;
        for(int d=0;d<8;d++) {
            U ray=shift(b,d),line=0;
            while(ray&o) {line|=ray;ray=shift(ray,d);}
            if(ray&p) out|=line;
        }
        return out;
    }
    static int count(U b) {return __builtin_popcountll(b);}
    double eval(U p,U o) const {
        int empties=area-count(p|o);
        double phase=1.0-double(empties)/area;
        double score=(0.10+0.90*phase*phase*phase)*(count(p)-count(o));
        score+=0.65*(count(moves(p,o))-count(moves(o,p)));
        U adjacent=0, empty=full^(p|o);
        for(int d=0;d<8;d++) adjacent|=shift(empty,d);
        score+=0.20*(count(o&adjacent)-count(p&adjacent));
        const int corners[4]={0,n-1,n*(n-1),area-1};
        for(int c:corners) {
            U bit=U(1)<<c;
            if((p|o)&bit) {
                score+=7*((p&bit)?1:-1);
                // Conservative corner-connected edge stability feature.
                int r=c/n,col=c%n, dr=r==0?1:-1,dc=col==0?1:-1;
                for(int dir=0;dir<2;dir++) {
                    for(int k=1;k<n;k++) {
                        int i=dir ? (r+dr*k)*n+col : r*n+col+dc*k;
                        U edge=U(1)<<i;
                        if((p&bit) && (p&edge)) score+=0.6;
                        else if((o&bit) && (o&edge)) score-=0.6;
                        else break;
                    }
                }
            } else {
                int r=c/n,col=c%n,dr=r==0?1:-1,dc=col==0?1:-1;
                for(int i:{r*n+col+dc,(r+dr)*n+col,(r+dr)*n+col+dc}) {
                    U b=U(1)<<i; score+=1.8*((o&b?1:0)-(p&b?1:0));
                }
            }
        }
        return std::clamp(score,-double(area-1),double(area-1));
    }
    double solve(U p,U o,int depth,double alpha,double beta) const {
        U legal=moves(p,o);
        if(!legal) {
            if(!moves(o,p)) return count(p)-count(o);
            return -solve(o,p,depth,-beta,-alpha); // Pass does not consume a placement.
        }
        int empty=area-count(p|o);
        if(depth<=0 && empty>exact) return eval(p,o);
        struct Move {U bit,flip;double order;};
        std::array<Move,64> list; int length=0;
        while(legal) {
            U b=legal&-legal;legal^=b;
            U f=flips(p,o,b);
            list[length++]={b,f,-eval(o^f,p|b|f)};
        }
        std::sort(list.begin(),list.begin()+length,[](const Move&a,const Move&b){return a.order>b.order;});
        double best=-1000;
        for(int i=0;i<length;i++) {
            auto m=list[i];
            double v=-solve(o^m.flip,p|m.bit|m.flip,depth-1,-beta,-alpha);
            best=std::max(best,v); alpha=std::max(alpha,v);
            if(alpha>=beta) break;
        }
        return best;
    }
};
extern "C" uint64_t reversi_q(int size,U own,U other,int depth,int exact,double*out) {
    Rules r(size,exact);U legal=r.moves(own,other),original=legal;
    std::fill(out,out+r.area+1,-1000.0);
    if(!legal) {
        if(r.moves(other,own)) out[r.area]=-r.solve(other,own,depth,-1000,1000);
        return 0;
    }
    while(legal) {
        U b=legal&-legal; legal^=b;U f=r.flips(own,other,b);
        out[__builtin_ctzll(b)]=-r.solve(other^f,own|b|f,depth-1,-1000,1000);
    }
    return original;
}
