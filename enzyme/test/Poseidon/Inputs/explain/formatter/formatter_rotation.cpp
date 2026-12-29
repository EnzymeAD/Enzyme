// One step of attitude integration: four quaternion components solved as one FP subgraph.
namespace std { double sqrt(double); double sin(double); double cos(double); }
extern int poseidon_unused;


template <typename R, typename... T> R __poseidon_fp_optimize(void *, T...);
extern int enzyme_dup;

__attribute__((noinline)) void rotation(const double *w, double *q, int n) {
  for (int i = 0; i < n; ++i) {
    double x = w[3 * i], y = w[3 * i + 1], z = w[3 * i + 2];
    double angle = std::sqrt(x * x + y * y + z * z);
    double s = std::sin(0.5 * angle) / angle;
    q[4 * i] = std::cos(0.5 * angle);
    q[4 * i + 1] = s * x;
    q[4 * i + 2] = s * y;
    q[4 * i + 3] = s * z;
  }
}
