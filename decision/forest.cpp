// Small-batch inference for exported threshold trees. One row per node.
#include <cmath>
#include <algorithm>

extern "C" void forest(const double *nodes, const int *roots, const double *bias,
                       int models, int stages, int width, const float *x,
                       int rows, int cols, int classification, double *out) {
    for (int i = 0; i < rows; ++i) {
        for (int m = 0; m < models; ++m) {
            double scores[32] = {};
            for (int j = 0; j < stages * width; ++j) {
                int n = roots[m * stages * width + j];
                while (true) {
                    const double *v = nodes + n * 5;
                    if (v[2] == n) {
                        scores[j % width] += v[4];
                        break;
                    }
                    n = static_cast<int>(v[x[i * cols + static_cast<int>(v[0])] <= v[1] ? 2 : 3]);
                }
            }
            for (int k = 0; k < width; ++k) scores[k] += bias[m * width + k];
            if (!classification) {
                out[i] += scores[0] * bias[models * width + m];
                continue;
            }
            if (width == 1) {
                scores[1] = scores[0];
                scores[0] = 0;
            }
            const int size = std::max(2, width);
            const double top = *std::max_element(scores, scores + size);
            double sum = 0;
            for (int k = 0; k < size; ++k) sum += (scores[k] = std::exp(scores[k] - top));
            for (int k = 0; k < size; ++k)
                out[i * size + k] += scores[k] / sum * bias[models * width + m];
        }
    }
}
