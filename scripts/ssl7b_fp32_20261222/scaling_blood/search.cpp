// Exact search. For a fixed shared L and item subset, the data, smaller-model
// and larger-model pairs can be checked independently. Intersections of their
// admissible masks cover every feasible subset. Enumerate them largest first.
#include <bits/stdc++.h>
using namespace std;
using Mask=uint64_t;
int pc(Mask x){return __builtin_popcountll(x);}
int D,bi,fa[64],n[9],floorN;
double v[9][200][64],tol,thr;
Mask need;
struct Pair{Mask m; int a,b;};
using Pairs=vector<Pair>;
struct Result{int l;Mask mask;int nf;double gap;array<int,9> p;};
vector<Result> res[2];
int best[2];
template<class F> Pairs pairs(int g,int h,F pass){
 Pairs out;
 for(int i=0;i<n[g];i++)for(int j=0;j<n[h];j++){
   Mask m=0;
   for(int k=0;k<D;k++) if(pass(v[g][i][k],v[h][j][k],k))m|=1ULL<<k;
   if((m&need)==need && pc(m)>=floorN)out.push_back({m,i,j});
 }
 return out;
}
vector<Mask> uniqueMasks(const Pairs &ps){
 vector<Mask>a;
 for(auto p:ps)a.push_back(p.m);
 sort(a.begin(),a.end());a.erase(unique(a.begin(),a.end()),a.end());
 return a;
}
void calc(int l){
 auto L=v[2][l];
 auto data=pairs(0,1,[&](double x,double y,int k){return y-x>=-tol && L[k]-y>=-tol;});
 auto small=pairs(3,4,[&](double x,double y,int k){return y-x>=-tol && L[k]-y>=-tol;});
 auto large=pairs(5,6,[&](double x,double y,int k){return y-x>=-tol && x-L[k]>=-tol;});
 auto A=uniqueMasks(data), B=uniqueMasks(small), C=uniqueMasks(large);
 unordered_set<Mask> temp;
 for(auto a:A)for(auto b:B)if(pc(a&b)>=floorN)temp.insert(a&b);
 unordered_set<Mask> levels[65];
 int top=0;
 for(auto a:temp)for(auto c:C){
  auto m=a&c;int s=pc(m); if(s>=floorN){levels[s].insert(m);top=max(top,s);}
 }
 int local[2]={floorN,floorN};
 for(int s=top;s>=min(local[0],local[1]);s--){
 for(auto m:levels[s]){
  int cnt[10]={},nf=0,idx[64],r=0;
  for(auto z=m;z;z&=z-1){
   int k=__builtin_ctzll(z);idx[r++]=k;nf+=cnt[fa[k]]++==0;
  }
  if(nf<3)continue;
  if(s>min(local[0],local[1]))for(Mask z=m&~need;z;z&=z-1)levels[s-1].insert(m^(z&-z));
  double w[64];for(int t=0;t<s;t++)w[t]=1./(nf*cnt[fa[idx[t]]]);
  auto score=[&](int g,int a){double x=0;for(int t=0;t<s;t++)x+=w[t]*v[g][a][idx[t]];return x;};
  double ls=score(2,l);
  array<int,9> p{};p[2]=l;p[7]=p[8]=-1;
  auto arm=[&](int g,const Pairs &ps){
   double mx=-1e6;
   for(auto [u,a,b]:ps)if((m&u)==m){
    double x=score(g,a),y=score(g+1,b);
    double q=min(y-x,g==5?x-ls:ls-y);
    if(q>mx){mx=q;p[g]=a;p[g+1]=b;}
   }
   return mx;
  };
  auto hi=arm(5,large);if(hi<thr)continue;
  auto lo=arm(3,small);if(lo<thr)continue;
  double common=min(lo,hi);
  auto base=arm(0,data);if(base<thr)continue;
  auto record=[&](int mode,double val){
   local[mode]=s;
   #pragma omp critical
   {
    if(s>best[mode]){res[mode].clear();best[mode]=s;}
    if(s==best[mode])res[mode].push_back({l,m,nf,val,p});
   }
  };
  if(s>=local[0])record(0,min(common,base));
  if(s<local[1])continue;
  double opt=-1;
  for(auto [u,a,b]:data)if((m&u)==m){
   double x=score(0,a),y=score(1,b);
   double q=min({common,y-x,ls-y});if(q<thr || q<=opt)continue;
   double lim[64];for(int t=0;t<s;t++){int k=idx[t];lim[t]=min({v[0][a][k],v[1][b][k],L[k]});}
   auto low=[&](int g,double lb){
    pair<double,int> out={1e8,-1};
    for(int i=0;i<n[g];i++){
     int t=0;for(;t<s;t++)if(!(v[g][i][idx[t]]<lim[t]))break;
     if(t==s){double z=score(g,i);if(z>=lb && z<out.first)out={z,i};}
    }
    return out;
   };
   auto aa=low(7,-1e9);if(aa.second<0)continue;
   auto cc=low(8,aa.first);if(cc.second<0)continue;
   q=min(q,x-cc.first);
   if(q>=thr && q>opt){opt=q;p[0]=a;p[1]=b;p[7]=aa.second;p[8]=cc.second;}
  }
  if(opt>=thr)record(1,opt);
 }
 levels[s].clear();
 }
}
int main(int argc,char** argv){
 cin>>D>>bi;for(int k=0;k<D;k++)cin>>fa[k];
 for(int g=0;g<9;g++){
  cin>>n[g];assert(n[g]<=200);
  for(int i=0;i<n[g];i++)for(int k=0;k<D;k++){string a;cin>>a;v[g][i][k]=stod(a);}
 }
 tol=stod(argv[1]);thr=stod(argv[2]);floorN=stoi(argv[3]); need=stoull(argv[4]);
 #pragma omp parallel for schedule(dynamic)
 for(int l=0;l<n[2];l++)calc(l);
 for(int i=0;i<2;i++){
   sort(res[i].begin(),res[i].end(),[](auto &a,auto &b){return tie(a.nf,a.gap,a.mask,a.l)>tie(b.nf,b.gap,b.mask,b.l);});
   cerr<<i<<" best "<<best[i]<<" records "<<res[i].size()<<endl;
   for(auto &r:res[i]){
    cout<<i<<" "<<r.mask<<" "<<r.nf<<" "<<setprecision(15)<<r.gap;
    for(auto j:r.p)cout<<" "<<j;
    cout<<endl;
   }
 }
}
