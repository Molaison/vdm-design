// Exact finite pages and sparse sphere queries. Distances use double, xyz
// reduction order and -ffp-contract=off as in the NumPy axis=1 oracle.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
using i64 = int64_t;
using byte = unsigned char;
struct Entry { int index; float phi, psi; };

inline bool within(double value, double angle, double tol) {
    double d=value-angle+180.;
    if (d < -360. || d >= 720.) d=std::fmod(d,360.);
    if (d < 0.) d+=360.;
    else if (d >= 360.) d-=360.;
    return std::abs(d-180.)<=tol;
}

// The catalog groups are read-only, disjoint mmap views in source order.
// Stable DSSP partitioning happens only once per resident inventory.
struct Columns {
    const float* phi;
    const float* psi;
    const uint32_t* dssp;
    const float* coords;
    uintptr_t stride;
};
static_assert(sizeof(Entry)==12);
inline int sse(const Columns& c,int index) {
    if (!c.stride) return 0;
    auto s=c.dssp+index*c.stride;
    if (c.stride>1 && s[1]) return 0;
    return *s=='H'||*s=='G'||*s=='I' ? 1 : *s=='E'||*s=='B' ? 2 : 0;
}
extern "C" void partition(int groups,const Columns* inputs,const i64* ends,Entry* rows,int* offsets) {
    int start=0;
    for (int g=0;g<groups;++g) {
        for (int i=start;i<ends[g];++i) ++offsets[1+sse(inputs[g],i-start)];
        start=ends[g];
    }
    offsets[2]+=offsets[1];
    offsets[3]+=offsets[2];
    int next[3]={0,offsets[1],offsets[2]};
    start=0;
    for (int g=0;g<groups;++g) {
        const auto& col=inputs[g];
        for (int i=start;i<ends[g];++i) {
            int j=i-start;
            rows[next[sse(col,j)]++]={i,col.phi[j],col.psi[j]};
        }
        start=ends[g];
    }
}

extern "C" void gather(const Columns* inputs,const i64* ends,int size,int n,const i64* indices,float* out) {
    int g=0;
    for (int k=0;k<n;++k) {
        while (indices[k]>=ends[g]) ++g;
        size_t offset=indices[k]-(g?ends[g-1]:0);
        std::copy_n(inputs[g].coords+offset*size,size,out+size_t(k)*size);
    }
}

extern "C" void backbone(const Entry* bucket, const int* offsets, int groups, const i64* ends,
                        int sites,const double* queries, double tolerance, int width, int capacity,
                        int workers, i64* output, i64* counts) {
    #pragma omp parallel num_threads(workers) if(sites>1 && workers>1)
    {
        std::vector<int> ids;
        #pragma omp for schedule(dynamic,1)
        for (int s=0;s<sites;++s) {
            const double* q=queries+5*s;
            int kind=int(q[2]);
            int n=offsets[kind+1]-offsets[kind];
            const auto* rows=bucket+offsets[kind];
            const bool use_phi=q[3], use_psi=q[4];
            ids.resize(n);
            int hits=0;
            for (int j=0;j<n;++j) {
                const auto& row=rows[j];
                bool keep=(!use_phi || within(row.phi,q[0],tolerance)) &
                          (!use_psi || within(row.psi,q[1],tolerance));
                ids[hits]=row.index;
                hits+=keep;
            }
            int start=0,used=0;
            auto out=output+size_t(s)*capacity;
            for (int g=0;g<groups;++g) {
                int stop=std::lower_bound(ids.begin()+start,ids.begin()+hits,ends[g])-ids.begin();
                int size=stop-start;
                int take=width ? std::min(width,size) : size;
                for (int k=0;k<take;++k) out[used++]=ids[start+i64(k)*size/take];
                start=stop;
            }
            counts[2*s]=used;
            counts[2*s+1]=hits;
        }
    }
}

// Each cell is a contiguous range of (x,y,z,radius,position,flags) rows.
// Padded slab bounds are conservative. Only the narrow predicate decides a hit.
struct Grid {
    const double* rows;
    const i64* bins;
    double origin[3], step, max_radius;
    i64 shape[3];
    template<typename Predicate>
    bool any(const double* xyz, double bound, Predicate test) const {
        int lo[3],hi[3],center[3];
        for (int a=0;a<3;++a) {
            double x=xyz[a]-origin[a];
            lo[a]=std::max(0,int(std::floor((x-bound-1e-8)/step)));
            hi[a]=std::min(int(shape[a])-1,int(std::floor((x+bound+1e-8)/step)));
            if (lo[a]>hi[a]) return false;
            center[a]=std::clamp(int(std::floor(x/step)),lo[a],hi[a]);
        }
        // Probe the central cell first, then all possible support cells.
        auto middle=(center[0]*shape[1]+center[1])*shape[2]+center[2];
        for (auto k=bins[middle];k<bins[middle+1];++k)
            if (test(rows+6*k)) return true;
        for (int i=lo[0];i<=hi[0];++i)
            for (int j=lo[1];j<=hi[1];++j) {
                auto offset=(i*shape[1]+j)*shape[2];
                auto stop=bins[offset+hi[2]+1];
                for (auto k=bins[offset+lo[2]];k<stop;++k)
                    if (test(rows+6*k)) return true;
            }
        return false;
    }
};
inline double distance(const double* x,const double* y) {
    const double a=x[0]-y[0],b=x[1]-y[1],c=x[2]-y[2];
    return std::sqrt(a*a+b*b+c*c);
}

// Own-bond exemptions are bitsets. The high bit exempts preceding proline C.
extern "C" void immutable(const Grid* grid,int n,int m,const double* xyz,int pos,
                          const double* radii,const int* exempt,double scale,byte* keep) {
    for (int i=0;i<n;++i) {
        keep[i]=1;
        for (int j=0;j<m;++j) {
            auto p=xyz+(size_t(i)*m+j)*3;
            bool collision=grid->any(p,scale*(radii[j]+grid->max_radius),[&](const double* q){
                if (q[4]==pos && (int(q[5]) & exempt[j])) return false;
                if (exempt[j]<0 && q[4]==pos-1 && q[5]==1.) return false;
                return distance(p,q)<scale*(radii[j]+q[3]);
            });
            if (collision) { keep[i]=0; break; }
        }
    }
}

extern "C" void cavities(const Grid* grid,int n,int m,const double* xyz,const double* radii,
                          double half,byte* hits) {
    for (int i=0;i<n;++i)
        for (int j=0;j<m;++j) {
            const double* p=xyz+(size_t(i)*m+j)*3;
            if (grid->any(p,radii[j]+half,[&](const double* q){
                double a=std::max(std::abs(q[0]-p[0])-half,0.);
                double b=std::max(std::abs(q[1]-p[1])-half,0.);
                double c=std::max(std::abs(q[2]-p[2])-half,0.);
                return (a*a+b*b+c*c) <= radii[j]*radii[j];
            })) { hits[i]=1;break; }
        }
}

extern "C" void secondary(const Grid* grid,int n,int m,const double* xyz,int pos,
                          const int* roles,double radius,byte* hits) {
    for (int i=0;i<n;++i)
        for (int j=0;j<m;++j) if (roles[j]) {
            const double* p=xyz+(size_t(i)*m+j)*3;
            if (grid->any(p,radius,[&](const double* q){
                return q[4]!=pos && (int(q[5])&roles[j]) && distance(p,q)<=radius;
            })) { hits[i]=1;break; }
        }
}

extern "C" void direct(int nt,const double* targets,int n,int m,const double* xyz,
                       int pos,const int* roles,double radius,i64* out,i64* removal_out) {
    for (int k=0;k<nt;++k) {
        auto q=targets+6*k;
        bool own=q[4]==pos;
        auto bit=i64(1)<<k;
        if (own) {
            if (q[5] && removal_out!=nullptr) {
                for (int i=0;i<n;++i) removal_out[i]|=bit;
            }
            continue;
        }
        if (m<=0) continue;
        for (int i=0;i<n;++i) {
            for (int j=0;j<m;++j)
                if ((roles[j]&int(q[3])) && distance(xyz+(size_t(i)*m+j)*3,q)<=radius) {
                    out[i]|=bit;break;
                }
        }
    }
}

extern "C" void displace(const Grid* grid,int n,int m,const double* xyz,int pos,
                         const double* radii,double scale,byte* displaced) {
    for (int i=0;i<n;++i)
        for (int j=0;j<m;++j) {
            auto p=xyz+(size_t(i)*m+j)*3;
            grid->any(p,scale*(radii[j]+grid->max_radius),[&](const double* q){
                int other=int(q[4]);
                if (other!=pos && !displaced[other] && distance(p,q)<scale*(radii[j]+q[3]))
                    displaced[other]=1;
                return false;
            });
        }
}


// Inputs and outputs belong to one (parent, residue, AA) job. Jobs never
// share mutable buffers. A source is kept iff immutable() accepts it.
struct Job {
    i64 n,pos;
    double* xyz;
    const int* exemptions;
    i64* sources;
    i64* inverse;
    i64* mask;
    i64* removal_mask;
    byte* cavity;
    byte* displaced;
    i64 accepted,unique_count;
};
inline double stored(double x) {
    double scaled=x*1000., v;
    if (std::abs(scaled-std::floor(scaled)-.5)<=std::abs(scaled)*2.221e-16) {
        char text[64];
        std::snprintf(text,sizeof(text),"%.3f",x);
        v=std::strtod(text,nullptr);
    } else v=std::nearbyint(scaled)/1000.;
    return v==0. ? 0. : v;
}
extern "C" void states(int workers,int nj,Job* jobs,int m,const int* roles,const double* radii,
                       const Grid* fixed,double scale,const Grid* free_cells,double half,
                       int nt,const double* targets,double radius,const Grid* old) {
    #pragma omp parallel for schedule(dynamic,1) num_threads(workers) if(workers>1 && nj>1)
    for(int h=0;h<nj;++h) {
        auto& r=jobs[h];
        size_t width=m*3, bytes=width*sizeof(double);
        std::vector<byte> keep(r.n);
        for (size_t k=0;k<width*r.n;++k) r.xyz[k]=stored(r.xyz[k]);
        immutable(fixed,r.n,m,r.xyz,r.pos,radii,r.exemptions,scale,keep.data());
        std::vector<int> order;
        order.reserve(r.n);
        for (int k=0;k<r.n;++k) if (keep[k]) {
            int j=order.size();
            order.push_back(j);
            r.sources[j]=r.sources[k];
            if (j!=k) std::copy_n(r.xyz+width*k,width,r.xyz+width*j);
        }
        r.accepted=order.size();
        auto compare=[&](int a,int b){return std::memcmp(r.xyz+width*a,r.xyz+width*b,bytes);};
        std::sort(order.begin(), order.end(), [&](int a,int b){return compare(a,b)<0;});
        std::vector<double> sorted(width*r.accepted);
        int unique=0;
        for (int j=0;j<r.accepted;++j) {
            int k=order[j];
            if (j==0 || compare(k,order[j-1])!=0) {
                if (m) std::copy_n(r.xyz+width*k,width,sorted.data()+width*unique);
                ++unique;
            }
            r.inverse[k]=unique-1;
        }
        r.unique_count=unique;
        if (m) std::copy_n(sorted.data(),width*unique,r.xyz);
        direct(nt,targets,unique,m,r.xyz,r.pos,roles,radius,r.mask,r.removal_mask);
        cavities(free_cells,unique,m,r.xyz,radii,half,r.cavity);
        if (old)
            for (int j=0;j<unique;++j)
                if (r.mask[j] || (r.removal_mask && r.removal_mask[j]) || r.cavity[j])
                    displace(old,1,m,r.xyz+width*j,r.pos,radii,scale,r.displaced);
    }
}

struct Support {
    i64 position, n, atoms;
    const double* xyz;
    const int* roles;
    byte* match;
};
extern "C" void support(int workers,int count,const Grid* grid,double radius,const Support* jobs) {
    #pragma omp parallel for schedule(dynamic,4) num_threads(workers) if(workers>1 && count>1)
    for (int i=0;i<count;++i) {
        auto& job=jobs[i];
        secondary(grid,job.n,job.atoms,job.xyz,job.position,job.roles,radius,job.match);
    }
}
