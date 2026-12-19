// Candidate screening only. Final membership and RMSD are computed by the original NumPy predicate.
#include <cstdint>
#include <vector>
#include <cmath>
#include <omp.h>

using Index = std::int64_t;
struct Hit { Index query, id; };

extern "C" Index filter_cells(const float* coordinates, const double* probes, const Index* ranges,
                              Index n, int width, double cutoff, int workers, Hit* result, Index capacity) {
    // The envelope dominates summation order in the descriptor dimensions (6..30 here).
    const double limit = (cutoff + 1e-8) * (cutoff + 1e-8);
    std::vector<std::vector<Hit>> found(workers);
    #pragma omp parallel num_threads(workers) if(workers > 1)
    {
        auto& hits = found[omp_get_thread_num()];
        #pragma omp for schedule(static)
        for (Index t=0; t<n; ++t) {
            const Index qid = ranges[3*t];
            const double* query = probes + qid*width;
            const Index stop = ranges[3*t+2];
            for (Index row=ranges[3*t+1]; row<stop; ++row) {
                const float* point = coordinates + row*width;
                double d=0.;
                for (int j=0; j<width; j+=3) {
                    const double x=point[j]-query[j], y=point[j+1]-query[j+1], z=point[j+2]-query[j+2];
                    d += x*x + y*y + z*z;
                    if (d > limit) break;
                }
                if (d <= limit) hits.push_back({qid,row});
            }
        }
    }
    Index total=0;
    for (const auto& bucket: found) total += bucket.size();
    if (total <= capacity)
        for (const auto& bucket: found)
            for (const auto& hit: bucket) *result++ = hit;
    return total;
}
