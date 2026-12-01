#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

struct GridHash {
    double bw;
    double bh;
    double clearance;
    double margin;
    double eps;
    double cell;
    int nx;
    int ny;
    std::vector<std::vector<int>> buckets;

    GridHash(double bw_, double bh_, double clearance_, double margin_, double eps_)
        : bw(bw_), bh(bh_), clearance(clearance_), margin(margin_), eps(eps_) {
        cell = std::max(2.0, 0.05 * std::min(bw, bh));
        nx = std::max(1, static_cast<int>(std::ceil(bw / cell)));
        ny = std::max(1, static_cast<int>(std::ceil(bh / cell)));
        buckets.assign(static_cast<size_t>(nx * ny), std::vector<int>());
    }

    void cell_bounds(
        double cx, double cy, double wi, double hi,
        int& gx0, int& gx1, int& gy0, int& gy1
    ) const {
        double hx = 0.5 * wi + 0.5 * clearance + eps;
        double hy = 0.5 * hi + 0.5 * clearance + eps;
        gx0 = std::max(0, std::min(nx - 1, static_cast<int>(std::floor((cx - hx) / cell))));
        gx1 = std::max(0, std::min(nx - 1, static_cast<int>(std::floor((cx + hx) / cell))));
        gy0 = std::max(0, std::min(ny - 1, static_cast<int>(std::floor((cy - hy) / cell))));
        gy1 = std::max(0, std::min(ny - 1, static_cast<int>(std::floor((cy + hy) / cell))));
    }

    void insert(int cid, double cx, double cy, double wi, double hi) {
        int gx0, gx1, gy0, gy1;
        cell_bounds(cx, cy, wi, hi, gx0, gx1, gy0, gy1);
        for (int gy = gy0; gy <= gy1; ++gy) {
            int row_off = gy * nx;
            for (int gx = gx0; gx <= gx1; ++gx) {
                buckets[static_cast<size_t>(row_off + gx)].push_back(cid);
            }
        }
    }

    void remove(int cid, double cx, double cy, double wi, double hi) {
        int gx0, gx1, gy0, gy1;
        cell_bounds(cx, cy, wi, hi, gx0, gx1, gy0, gy1);
        for (int gy = gy0; gy <= gy1; ++gy) {
            int row_off = gy * nx;
            for (int gx = gx0; gx <= gx1; ++gx) {
                auto& vec = buckets[static_cast<size_t>(row_off + gx)];
                for (size_t k = 0; k < vec.size(); ++k) {
                    if (vec[k] == cid) {
                        vec[k] = vec.back();
                        vec.pop_back();
                        break;
                    }
                }
            }
        }
    }

    bool feasible(
        int cid, double cx, double cy,
        const double* w, const double* h,
        const double* out_x, const double* out_y,
        int n_ko, const double* ko_xywh,
        int ignore_a = -1, int ignore_b = -1
    ) const {
        double wi = w[cid];
        double hi = h[cid];
        if (cx < margin + 0.5 * wi - 1e-12 || cx > bw - margin - 0.5 * wi + 1e-12) {
            return false;
        }
        if (cy < margin + 0.5 * hi - 1e-12 || cy > bh - margin - 0.5 * hi + 1e-12) {
            return false;
        }
        for (int k = 0; k < n_ko; ++k) {
            double kx = ko_xywh[4 * k + 0];
            double ky = ko_xywh[4 * k + 1];
            double kw = ko_xywh[4 * k + 2];
            double kh = ko_xywh[4 * k + 3];
            if (std::abs(cx - kx) < 0.5 * (wi + kw) + eps &&
                std::abs(cy - ky) < 0.5 * (hi + kh) + eps) {
                return false;
            }
        }
        int gx0, gx1, gy0, gy1;
        cell_bounds(cx, cy, wi, hi, gx0, gx1, gy0, gy1);
        for (int gy = gy0; gy <= gy1; ++gy) {
            int row_off = gy * nx;
            for (int gx = gx0; gx <= gx1; ++gx) {
                const auto& vec = buckets[static_cast<size_t>(row_off + gx)];
                for (int j : vec) {
                    if (j == cid || j == ignore_a || j == ignore_b) {
                        continue;
                    }
                    if (std::abs(cx - out_x[j]) < 0.5 * (wi + w[j]) + clearance + eps &&
                        std::abs(cy - out_y[j]) < 0.5 * (hi + h[j]) + clearance + eps) {
                        return false;
                    }
                }
            }
        }
        return true;
    }
};

bool legalise_impl(
    int n, double bw, double bh, double clearance, double margin,
    const double* w, const double* h, const uint8_t* fixed,
    const double* x0, const double* y0,
    const double* tx, const double* ty,
    int n_ko, const double* ko_xywh,
    double* out_x, double* out_y
) {
    if (n <= 0) {
        return true;
    }
    const double eps = 1e-6;
    GridHash grid(bw, bh, clearance, margin, eps);

    std::vector<int> movable;
    movable.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        if (fixed[i]) {
            out_x[i] = x0[i];
            out_y[i] = y0[i];
            grid.insert(i, x0[i], y0[i], w[i], h[i]);
        } else {
            movable.push_back(i);
        }
    }

    std::sort(movable.begin(), movable.end(), [&](int a, int b) {
        double area_a = w[a] * h[a];
        double area_b = w[b] * h[b];
        if (area_a != area_b) {
            return area_a > area_b;
        }
        return a < b;
    });

    double step = std::max(0.25, std::min(1.0, 0.012 * std::min(bw, bh)));
    bool all_ok = true;

    for (int i : movable) {
        double wi = w[i];
        double hi = h[i];
        double xmin = margin + 0.5 * wi;
        double xmax = bw - margin - 0.5 * wi;
        double ymin = margin + 0.5 * hi;
        double ymax = bh - margin - 0.5 * hi;
        double t_xi = tx[i];
        double t_yi = ty[i];
        double cx0 = std::min(std::max(t_xi, xmin), xmax);
        double cy0 = std::min(std::max(t_yi, ymin), ymax);

        if (grid.feasible(i, cx0, cy0, w, h, out_x, out_y, n_ko, ko_xywh)) {
            out_x[i] = cx0;
            out_y[i] = cy0;
            grid.insert(i, cx0, cy0, wi, hi);
            continue;
        }

        double max_span = std::max({cx0 - xmin, xmax - cx0, cy0 - ymin, ymax - cy0});
        int max_r = static_cast<int>(std::ceil(max_span / step)) + 1;
        int stop_r = max_r;
        double best_d2 = std::numeric_limits<double>::infinity();
        double best_cx = cx0;
        double best_cy = cy0;
        bool found = false;

        auto try_point = [&](double raw_x, double raw_y) {
            if (raw_x < xmin - step || raw_x > xmax + step) {
                return;
            }
            if (raw_y < ymin - step || raw_y > ymax + step) {
                return;
            }
            double cx = std::min(std::max(raw_x, xmin), xmax);
            double cy = std::min(std::max(raw_y, ymin), ymax);
            double d2 = (cx - t_xi) * (cx - t_xi) + (cy - t_yi) * (cy - t_yi);
            if (d2 >= best_d2 - 1e-12) {
                return;
            }
            if (grid.feasible(i, cx, cy, w, h, out_x, out_y, n_ko, ko_xywh)) {
                best_d2 = d2;
                best_cx = cx;
                best_cy = cy;
                found = true;
                int bound_r = static_cast<int>(std::ceil(std::sqrt(best_d2) / step));
                if (bound_r < stop_r) {
                    stop_r = bound_r;
                }
            }
        };

        for (int r = 1; r <= max_r; ++r) {
            if (r > stop_r) {
                break;
            }
            for (int dx = -r; dx <= r; ++dx) {
                try_point(cx0 + dx * step, cy0 - r * step);
            }
            for (int dx = -r; dx <= r; ++dx) {
                try_point(cx0 + dx * step, cy0 + r * step);
            }
            for (int dy = -r + 1; dy < r; ++dy) {
                try_point(cx0 - r * step, cy0 + dy * step);
                try_point(cx0 + r * step, cy0 + dy * step);
            }
        }

        if (!found) {
            double fine_step = 0.2;
            for (double raw_y = ymin; raw_y <= ymax + 0.5 * fine_step; raw_y += fine_step) {
                double cy = std::min(std::max(raw_y, ymin), ymax);
                for (double raw_x = xmin; raw_x <= xmax + 0.5 * fine_step; raw_x += fine_step) {
                    double cx = std::min(std::max(raw_x, xmin), xmax);
                    double d2 = (cx - t_xi) * (cx - t_xi) + (cy - t_yi) * (cy - t_yi);
                    if (d2 < best_d2 - 1e-12 &&
                        grid.feasible(i, cx, cy, w, h, out_x, out_y, n_ko, ko_xywh)) {
                        best_d2 = d2;
                        best_cx = cx;
                        best_cy = cy;
                        found = true;
                    }
                }
            }
        }

        if (!found) {
            all_ok = false;
        }
        out_x[i] = best_cx;
        out_y[i] = best_cy;
        grid.insert(i, best_cx, best_cy, wi, hi);
    }
    return all_ok;
}

}  // namespace

extern "C" {

int diffplace_abi_version() {
    return 1;
}

int diffplace_legalise(
    int n, double bw, double bh, double clearance, double margin,
    const double* w, const double* h, const uint8_t* fixed,
    const double* x0, const double* y0,
    const double* tx, const double* ty,
    int n_ko, const double* ko_xywh,
    double* out_x, double* out_y
) {
    return legalise_impl(
        n, bw, bh, clearance, margin,
        w, h, fixed, x0, y0, tx, ty,
        n_ko, ko_xywh, out_x, out_y
    ) ? 1 : 0;
}

}
