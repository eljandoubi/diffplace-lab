#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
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
        buckets.assign(
            static_cast<size_t>(nx) * static_cast<size_t>(ny),
            std::vector<int>()
        );
    }

    int cell_index(double coordinate, int count) const {
        double raw = std::floor(coordinate / cell);
        if (raw <= 0.0) {
            return 0;
        }
        if (raw >= static_cast<double>(count - 1)) {
            return count - 1;
        }
        return static_cast<int>(raw);
    }

    void cell_bounds(
        double cx, double cy, double wi, double hi,
        int& gx0, int& gx1, int& gy0, int& gy1
    ) const {
        double hx = 0.5 * wi + 0.5 * clearance + eps;
        double hy = 0.5 * hi + 0.5 * clearance + eps;
        gx0 = cell_index(cx - hx, nx);
        gx1 = cell_index(cx + hx, nx);
        gy0 = cell_index(cy - hy, ny);
        gy1 = cell_index(cy + hy, ny);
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

constexpr int kLegalisationFailed = 0;
constexpr int kLegalisationOk = 1;
constexpr int kFixedOverlap = 2;
constexpr int kFixedKeepoutOverlap = 3;
constexpr int kFixedOutsideBoard = 4;
constexpr int kInvalidInput = 5;

bool grid_dimensions_valid(double bw, double bh) {
    if (!std::isfinite(bw) || !std::isfinite(bh) || bw <= 0.0 || bh <= 0.0) {
        return false;
    }
    double cell = std::max(2.0, 0.05 * std::min(bw, bh));
    double raw_nx = std::ceil(bw / cell);
    double raw_ny = std::ceil(bh / cell);
    double max_int = static_cast<double>(std::numeric_limits<int>::max());
    if (raw_nx < 1.0 || raw_ny < 1.0 || raw_nx > max_int || raw_ny > max_int) {
        return false;
    }
    return static_cast<size_t>(raw_nx) <=
           std::numeric_limits<size_t>::max() / static_cast<size_t>(raw_ny);
}

int validate_fixed_geometry(
    int n, double bw, double bh, double clearance, double margin,
    const double* w, const double* h, const uint8_t* fixed,
    const double* x0, const double* y0,
    int n_ko, const double* ko_xywh
) {
    if (n < 0 || !grid_dimensions_valid(bw, bh) ||
        !std::isfinite(clearance) || clearance < 0.0 ||
        !std::isfinite(margin) || margin < 0.0 || n_ko < 0) {
        return kInvalidInput;
    }
    const double eps = 1e-6;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(w[i]) || !std::isfinite(h[i]) || w[i] <= 0.0 || h[i] <= 0.0) {
            return kInvalidInput;
        }
        if (!fixed[i]) {
            continue;
        }
        if (!std::isfinite(x0[i]) || !std::isfinite(y0[i])) {
            return kInvalidInput;
        }
        if (x0[i] < margin + 0.5 * w[i] - 1e-12 ||
            x0[i] > bw - margin - 0.5 * w[i] + 1e-12 ||
            y0[i] < margin + 0.5 * h[i] - 1e-12 ||
            y0[i] > bh - margin - 0.5 * h[i] + 1e-12) {
            return kFixedOutsideBoard;
        }
        for (int k = 0; k < n_ko; ++k) {
            double kx = ko_xywh[4 * k + 0];
            double ky = ko_xywh[4 * k + 1];
            double kw = ko_xywh[4 * k + 2];
            double kh = ko_xywh[4 * k + 3];
            if (std::abs(x0[i] - kx) < 0.5 * (w[i] + kw) + eps &&
                std::abs(y0[i] - ky) < 0.5 * (h[i] + kh) + eps) {
                return kFixedKeepoutOverlap;
            }
        }
        for (int j = 0; j < i; ++j) {
            if (!fixed[j]) {
                continue;
            }
            if (std::abs(x0[i] - x0[j]) <
                    0.5 * (w[i] + w[j]) + clearance + eps &&
                std::abs(y0[i] - y0[j]) <
                    0.5 * (h[i] + h[j]) + clearance + eps) {
                return kFixedOverlap;
            }
        }
    }
    return kLegalisationOk;
}

bool legalise_single_pass(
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

int legalise_impl(
    int n, double bw, double bh, double clearance, double margin,
    const double* w, const double* h, const uint8_t* fixed,
    const double* x0, const double* y0,
    const double* tx, const double* ty,
    int n_ko, const double* ko_xywh,
    double* out_x, double* out_y
) {
    int status = validate_fixed_geometry(
        n, bw, bh, clearance, margin, w, h, fixed, x0, y0, n_ko, ko_xywh
    );
    if (status != kLegalisationOk) {
        for (int i = 0; i < n; ++i) {
            out_x[i] = 0.0;
            out_y[i] = 0.0;
        }
        return status;
    }
    if (legalise_single_pass(
            n, bw, bh, clearance, margin, w, h, fixed, x0, y0, tx, ty, n_ko, ko_xywh, out_x, out_y
        )) {
        return kLegalisationOk;
    }

    static const double kAnchors[12][2] = {
        {0.25, 0.25}, {0.75, 0.75}, {0.75, 0.25}, {0.25, 0.75},
        {0.18, 0.50}, {0.82, 0.50}, {0.50, 0.18}, {0.50, 0.82},
        {0.0, 0.0}, {1.0, 1.0}, {1.0, 0.0}, {0.0, 1.0}
    };
    std::vector<int> ordered;
    for (int i = 0; i < n; ++i) {
        if (!fixed[i]) {
            ordered.push_back(i);
        }
    }
    std::sort(ordered.begin(), ordered.end(), [&](int a, int b) {
        double aa = w[a] * h[a];
        double ab = w[b] * h[b];
        return aa != ab ? aa > ab : a < b;
    });
    if (ordered.empty()) {
        return kLegalisationFailed;
    }

    std::vector<double> alt_x(static_cast<size_t>(n));
    std::vector<double> alt_y(static_cast<size_t>(n));
    std::vector<double> cand_x(static_cast<size_t>(n));
    std::vector<double> cand_y(static_cast<size_t>(n));

    for (int attempt = 0; attempt < 16; ++attempt) {
        for (int i = 0; i < n; ++i) {
            alt_x[static_cast<size_t>(i)] = tx[i];
            alt_y[static_cast<size_t>(i)] = ty[i];
        }
        size_t k_top = std::min(ordered.size(), static_cast<size_t>(2 + (attempt / 2)));
        for (size_t k = 0; k < k_top; ++k) {
            int cid = ordered[k];
            const double* anc = kAnchors[(static_cast<size_t>(attempt) + k) % 12];
            double xmin = margin + 0.5 * w[cid];
            double xmax = std::max(xmin, bw - margin - 0.5 * w[cid]);
            double ymin = margin + 0.5 * h[cid];
            double ymax = std::max(ymin, bh - margin - 0.5 * h[cid]);
            alt_x[static_cast<size_t>(cid)] = xmin + anc[0] * (xmax - xmin);
            alt_y[static_cast<size_t>(cid)] = ymin + anc[1] * (ymax - ymin);
        }
        if (legalise_single_pass(
                n, bw, bh, clearance, margin, w, h, fixed, x0, y0,
                alt_x.data(), alt_y.data(), n_ko, ko_xywh, cand_x.data(), cand_y.data()
            )) {
            for (int i = 0; i < n; ++i) {
                out_x[i] = cand_x[static_cast<size_t>(i)];
                out_y[i] = cand_y[static_cast<size_t>(i)];
            }
            return kLegalisationOk;
        }
    }
    return kLegalisationFailed;
}

int count_decoupling_violations(
    int n_dec, const int32_t* dec_cap, const int32_t* dec_ic,
    const double* dec_dx, const double* dec_dy, const double* dec_dmax,
    const double* xs, const double* ys
) {
    int total = 0;
    const double tol = 1e-7;
    for (int r = 0; r < n_dec; ++r) {
        int cap = dec_cap[r];
        int ic = dec_ic[r];
        double dx = xs[cap] - (xs[ic] + dec_dx[r]);
        double dy = ys[cap] - (ys[ic] + dec_dy[r]);
        if (std::hypot(dx, dy) > dec_dmax[r] + tol) {
            ++total;
        }
    }
    return total;
}

int repair_decoupling_impl(
    int n, double bw, double bh, double clearance, double margin,
    const double* w, const double* h, const uint8_t* fixed,
    const double* x0, const double* y0,
    const double* x_in, const double* y_in,
    int n_ko, const double* ko_xywh,
    int n_dec, const int32_t* dec_cap, const int32_t* dec_ic,
    const double* dec_dx, const double* dec_dy, const double* dec_dmax,
    double* out_x, double* out_y
) {
    int status = validate_fixed_geometry(
        n, bw, bh, clearance, margin, w, h, fixed, x0, y0, n_ko, ko_xywh
    );
    if (status != kLegalisationOk || n_dec < 0) {
        return kLegalisationFailed;
    }
    double step = std::max(0.25, std::min(1.0, 0.012 * std::min(bw, bh)));
    for (int r = 0; r < n_dec; ++r) {
        if (dec_cap[r] < 0 || dec_cap[r] >= n ||
            dec_ic[r] < 0 || dec_ic[r] >= n ||
            !std::isfinite(dec_dmax[r]) || dec_dmax[r] <= 0.0 ||
            std::ceil(dec_dmax[r] / step) >= std::numeric_limits<int>::max() - 1 ||
            !std::isfinite(dec_dx[r]) || !std::isfinite(dec_dy[r])) {
            return kLegalisationFailed;
        }
    }

    std::copy(x_in, x_in + n, out_x);
    std::copy(y_in, y_in + n, out_y);
    GridHash grid(bw, bh, clearance, margin, 1e-6);
    for (int cid = 0; cid < n; ++cid) {
        if (!std::isfinite(out_x[cid]) || !std::isfinite(out_y[cid]) ||
            !grid.feasible(
                cid, out_x[cid], out_y[cid], w, h, out_x, out_y,
                n_ko, ko_xywh
            )) {
            return kLegalisationFailed;
        }
        if (fixed[cid] &&
            (std::abs(out_x[cid] - x0[cid]) > 1e-7 ||
             std::abs(out_y[cid] - y0[cid]) > 1e-7)) {
            return kLegalisationFailed;
        }
        grid.insert(cid, out_x[cid], out_y[cid], w[cid], h[cid]);
    }

    for (int r = 0; r < n_dec; ++r) {
        int cap = dec_cap[r];
        int ic = dec_ic[r];
        if (fixed[cap]) {
            continue;
        }

        double pin_x = out_x[ic] + dec_dx[r];
        double pin_y = out_y[ic] + dec_dy[r];
        double old_x = out_x[cap];
        double old_y = out_y[cap];
        double old_d = std::hypot(old_x - pin_x, old_y - pin_y);
        if (old_d <= dec_dmax[r] + 1e-7) {
            continue;
        }

        int old_violations = count_decoupling_violations(
            n_dec, dec_cap, dec_ic, dec_dx, dec_dy, dec_dmax, out_x, out_y
        );
        int max_r = static_cast<int>(std::ceil(dec_dmax[r] / step)) + 1;
        double best_d2 = std::numeric_limits<double>::infinity();
        double best_x = old_x;
        double best_y = old_y;
        grid.remove(cap, old_x, old_y, w[cap], h[cap]);

        auto try_candidate = [&](double candidate_x, double candidate_y) {
            double from_pin_x = candidate_x - pin_x;
            double from_pin_y = candidate_y - pin_y;
            if (std::hypot(from_pin_x, from_pin_y) > dec_dmax[r] + 1e-7 ||
                !grid.feasible(
                    cap, candidate_x, candidate_y, w, h, out_x, out_y,
                    n_ko, ko_xywh
                )) {
                return;
            }
            double old_dx = candidate_x - old_x;
            double old_dy = candidate_y - old_y;
            double candidate_d2 = old_dx * old_dx + old_dy * old_dy;
            if (candidate_d2 >= best_d2 - 1e-12) {
                return;
            }
            out_x[cap] = candidate_x;
            out_y[cap] = candidate_y;
            int candidate_violations = count_decoupling_violations(
                n_dec, dec_cap, dec_ic, dec_dx, dec_dy, dec_dmax, out_x, out_y
            );
            if (candidate_violations <= old_violations) {
                best_d2 = candidate_d2;
                best_x = candidate_x;
                best_y = candidate_y;
            }
        };

        try_candidate(pin_x, pin_y);
        for (int ring = 1; ring <= max_r; ++ring) {
            for (int dx = -ring; dx <= ring; ++dx) {
                try_candidate(pin_x + dx * step, pin_y - ring * step);
                try_candidate(pin_x + dx * step, pin_y + ring * step);
            }
            for (int dy = -ring + 1; dy < ring; ++dy) {
                try_candidate(pin_x - ring * step, pin_y + dy * step);
                try_candidate(pin_x + ring * step, pin_y + dy * step);
            }
        }
        out_x[cap] = best_x;
        out_y[cap] = best_y;
        grid.insert(cap, best_x, best_y, w[cap], h[cap]);
    }

    return kLegalisationOk;
}

double compute_net_span(
    int e,
    const int32_t* net_offsets,
    const int32_t* pin_comp,
    const double* pin_dx,
    const double* pin_dy,
    const double* xs,
    const double* ys
) {
    int p0 = net_offsets[e];
    int p1 = net_offsets[e + 1];
    if (p1 - p0 < 2) {
        return 0.0;
    }
    int c_first = pin_comp[p0];
    double xmin = xs[c_first] + pin_dx[p0];
    double xmax = xmin;
    double ymin = ys[c_first] + pin_dy[p0];
    double ymax = ymin;
    for (int p = p0 + 1; p < p1; ++p) {
        int cid = pin_comp[p];
        double px = xs[cid] + pin_dx[p];
        double py = ys[cid] + pin_dy[p];
        if (px < xmin) xmin = px;
        if (px > xmax) xmax = px;
        if (py < ymin) ymin = py;
        if (py > ymax) ymax = py;
    }
    return (xmax - xmin) + (ymax - ymin);
}

double compute_dec_cost(
    int r,
    const int32_t* dec_cap,
    const int32_t* dec_ic,
    const double* dec_dx,
    const double* dec_dy,
    const double* dec_dmax,
    double dec_weight,
    const double* xs,
    const double* ys
) {
    if (dec_weight <= 0.0) {
        return 0.0;
    }
    int cap = dec_cap[r];
    int ic = dec_ic[r];
    double dx = xs[cap] - (xs[ic] + dec_dx[r]);
    double dy = ys[cap] - (ys[ic] + dec_dy[r]);
    double dist = std::hypot(dx, dy);
    return dec_weight * std::max(0.0, dist - dec_dmax[r]);
}

bool anneal_impl(
    int n, double bw, double bh, double clearance, double margin,
    const double* w, const double* h, const uint8_t* fixed,
    const double* x0, const double* y0,
    int n_ko, const double* ko_xywh,
    int n_nets, const int32_t* net_offsets, const int32_t* pin_comp,
    const double* pin_dx, const double* pin_dy,
    int n_dec, const int32_t* dec_cap, const int32_t* dec_ic,
    const double* dec_dx, const double* dec_dy, const double* dec_dmax,
    double dec_weight,
    uint64_t seed, double budget_sec, int64_t max_moves,
    double c_t0, double r_cool, double p_swap, double s_scale,
    double* out_x, double* out_y,
    double* final_out_x, double* final_out_y,
    double* stats_out
) {
    auto t_start = std::chrono::steady_clock::now();
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_real_distribution<double> usym(-1.0, 1.0);

    std::vector<double> rand_tx(static_cast<size_t>(n), 0.0);
    std::vector<double> rand_ty(static_cast<size_t>(n), 0.0);
    std::vector<int> movable;
    movable.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        if (fixed[i]) {
            rand_tx[static_cast<size_t>(i)] = x0[i];
            rand_ty[static_cast<size_t>(i)] = y0[i];
        } else {
            double xmin = margin + 0.5 * w[i];
            double xmax = bw - margin - 0.5 * w[i];
            double ymin = margin + 0.5 * h[i];
            double ymax = bh - margin - 0.5 * h[i];
            rand_tx[static_cast<size_t>(i)] = xmin + u01(rng) * std::max(0.0, xmax - xmin);
            rand_ty[static_cast<size_t>(i)] = ymin + u01(rng) * std::max(0.0, ymax - ymin);
            movable.push_back(i);
        }
    }

    std::vector<double> cur_x(static_cast<size_t>(n), 0.0);
    std::vector<double> cur_y(static_cast<size_t>(n), 0.0);
    int legal_status = legalise_impl(
        n, bw, bh, clearance, margin,
        w, h, fixed, x0, y0,
        rand_tx.data(), rand_ty.data(),
        n_ko, ko_xywh,
        cur_x.data(), cur_y.data()
    );
    bool legal_ok = legal_status == kLegalisationOk;
    if (legal_status != kLegalisationOk) {
        for (int i = 0; i < 8; ++i) {
            stats_out[i] = 0.0;
        }
        for (int i = 0; i < n; ++i) {
            out_x[i] = 0.0;
            out_y[i] = 0.0;
            final_out_x[i] = 0.0;
            final_out_y[i] = 0.0;
        }
        return false;
    }

    const double eps = 1e-6;
    GridHash grid(bw, bh, clearance, margin, eps);
    for (int i = 0; i < n; ++i) {
        grid.insert(i, cur_x[static_cast<size_t>(i)], cur_y[static_cast<size_t>(i)], w[i], h[i]);
    }

    std::vector<std::vector<int>> comp_nets(static_cast<size_t>(n));
    std::vector<double> cur_net_span(static_cast<size_t>(n_nets), 0.0);
    double cur_hpwl = 0.0;
    for (int e = 0; e < n_nets; ++e) {
        double sp = compute_net_span(
            e, net_offsets, pin_comp, pin_dx, pin_dy, cur_x.data(), cur_y.data()
        );
        cur_net_span[static_cast<size_t>(e)] = sp;
        cur_hpwl += sp;
        for (int p = net_offsets[e]; p < net_offsets[e + 1]; ++p) {
            comp_nets[static_cast<size_t>(pin_comp[p])].push_back(e);
        }
    }

    std::vector<std::vector<int>> comp_decs(static_cast<size_t>(n));
    std::vector<double> cur_dec_cost(static_cast<size_t>(n_dec), 0.0);
    double cur_dec_total = 0.0;
    for (int r = 0; r < n_dec; ++r) {
        double dc = compute_dec_cost(
            r, dec_cap, dec_ic, dec_dx, dec_dy, dec_dmax, dec_weight, cur_x.data(), cur_y.data()
        );
        cur_dec_cost[static_cast<size_t>(r)] = dc;
        cur_dec_total += dc;
        comp_decs[static_cast<size_t>(dec_cap[r])].push_back(r);
        if (dec_ic[r] != dec_cap[r]) {
            comp_decs[static_cast<size_t>(dec_ic[r])].push_back(r);
        }
    }

    double initial_hpwl = cur_hpwl;
    double cur_energy = cur_hpwl + cur_dec_total;
    double best_energy = cur_energy;
    double best_hpwl = cur_hpwl;
    std::vector<double> best_x = cur_x;
    std::vector<double> best_y = cur_y;

    size_t n_mov = movable.size();
    if (n_mov == 0) {
        for (int i = 0; i < n; ++i) {
            out_x[i] = best_x[static_cast<size_t>(i)];
            out_y[i] = best_y[static_cast<size_t>(i)];
        }
        double elapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_start
        ).count();
        stats_out[0] = initial_hpwl;
        stats_out[1] = best_hpwl;
        stats_out[2] = cur_hpwl;
        stats_out[3] = 0.0;
        stats_out[4] = 0.0;
        stats_out[5] = elapsed;
        stats_out[6] = cur_energy;
        stats_out[7] = best_energy;
        for (int i = 0; i < n; ++i) {
            final_out_x[i] = cur_x[static_cast<size_t>(i)];
            final_out_y[i] = cur_y[static_cast<size_t>(i)];
        }
        return legal_ok;
    }

    std::vector<std::vector<int>> swap_peers(n_mov);
    for (size_t ka = 0; ka < n_mov; ++ka) {
        int ia = movable[ka];
        for (size_t kb = 0; kb < n_mov; ++kb) {
            if (ka == kb) continue;
            int ib = movable[kb];
            double dw = std::abs(w[ia] - w[ib]);
            double dh = std::abs(h[ia] - h[ib]);
            if (dw <= 0.25 * std::max(w[ia], w[ib]) && dh <= 0.25 * std::max(h[ia], h[ib])) {
                swap_peers[ka].push_back(ib);
            }
        }
    }

    double min_dim = std::min(bw, bh);
    // Estimate T0 from mean |delta_E| over random feasible shifts without mutating state.
    double sum_abs_delta = 0.0;
    int sample_count = 0;
    for (int trial = 0; trial < 200; ++trial) {
        int cid = movable[rng() % n_mov];
        double step0 = std::max(0.05, s_scale * min_dim);
        double xmin = margin + 0.5 * w[cid];
        double xmax = bw - margin - 0.5 * w[cid];
        double ymin = margin + 0.5 * h[cid];
        double ymax = bh - margin - 0.5 * h[cid];
        double nx = std::min(
            std::max(cur_x[static_cast<size_t>(cid)] + usym(rng) * step0, xmin), xmax
        );
        double ny = std::min(
            std::max(cur_y[static_cast<size_t>(cid)] + usym(rng) * step0, ymin), ymax
        );
        if (!grid.feasible(cid, nx, ny, w, h, cur_x.data(), cur_y.data(), n_ko, ko_xywh, cid)) {
            continue;
        }
        double ox = cur_x[static_cast<size_t>(cid)];
        double oy = cur_y[static_cast<size_t>(cid)];
        cur_x[static_cast<size_t>(cid)] = nx;
        cur_y[static_cast<size_t>(cid)] = ny;
        double d_e = 0.0;
        for (int e : comp_nets[static_cast<size_t>(cid)]) {
            double ns = compute_net_span(
                e, net_offsets, pin_comp, pin_dx, pin_dy, cur_x.data(), cur_y.data()
            );
            d_e += ns - cur_net_span[static_cast<size_t>(e)];
        }
        for (int r : comp_decs[static_cast<size_t>(cid)]) {
            double dc = compute_dec_cost(
                r, dec_cap, dec_ic, dec_dx, dec_dy, dec_dmax, dec_weight,
                cur_x.data(), cur_y.data()
            );
            d_e += dc - cur_dec_cost[static_cast<size_t>(r)];
        }
        cur_x[static_cast<size_t>(cid)] = ox;
        cur_y[static_cast<size_t>(cid)] = oy;
        sum_abs_delta += std::abs(d_e);
        ++sample_count;
    }

    double mean_delta = sample_count > 0 ? (sum_abs_delta / sample_count) : 1.0;
    if (mean_delta < 1e-4) {
        mean_delta = 1.0;
    }
    double t0 = std::max(1e-4, c_t0 * mean_delta);
    double temp = t0;
    double t_min = std::max(1e-6, t0 * r_cool);

    std::vector<uint64_t> seen_net(static_cast<size_t>(n_nets), 0);
    std::vector<uint64_t> seen_dec(static_cast<size_t>(n_dec), 0);
    std::vector<int> touched_nets;
    std::vector<double> new_spans;
    std::vector<int> touched_decs;
    std::vector<double> new_decs;
    touched_nets.reserve(64);
    new_spans.reserve(64);
    touched_decs.reserve(16);
    new_decs.reserve(16);
    uint64_t stamp = 1;

    int64_t total_moves = 0;
    int64_t accepted_moves = 0;

    while (true) {
        if (max_moves > 0 && total_moves >= max_moves) {
            break;
        }
        if (total_moves % 1000 == 0) {
            double elapsed = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t_start
            ).count();
            if (budget_sec > 0.0 && elapsed >= budget_sec) {
                break;
            }
            if (budget_sec > 0.0 && total_moves > 0) {
                double rem_sec = std::max(1e-6, budget_sec - elapsed);
                double sec_per_block = elapsed / (static_cast<double>(total_moves) / 1000.0);
                double rem_blocks = std::max(1.0, rem_sec / std::max(sec_per_block, 1e-9));
                if (temp > t_min) {
                    double alpha = std::pow(t_min / temp, 1.0 / rem_blocks);
                    alpha = std::min(0.9998, std::max(0.5, alpha));
                    temp = std::max(t_min, temp * alpha);
                }
            } else if (max_moves > 0 && total_moves > 0) {
                double blocks_total = std::max(1.0, static_cast<double>(max_moves) / 1000.0);
                double alpha = std::pow(r_cool, 1.0 / blocks_total);
                temp = std::max(t_min, temp * alpha);
            }
        }
        ++total_moves;

        size_t k_a = rng() % n_mov;
        int ia = movable[k_a];
        bool do_swap = (!swap_peers[k_a].empty()) && (u01(rng) < p_swap);

        if (!do_swap) {
            double step = std::max(0.05, s_scale * min_dim * (temp / t0));
            double xmin = margin + 0.5 * w[ia];
            double xmax = bw - margin - 0.5 * w[ia];
            double ymin = margin + 0.5 * h[ia];
            double ymax = bh - margin - 0.5 * h[ia];
            double ox = cur_x[static_cast<size_t>(ia)];
            double oy = cur_y[static_cast<size_t>(ia)];
            double nx = std::min(std::max(ox + usym(rng) * step, xmin), xmax);
            double ny = std::min(std::max(oy + usym(rng) * step, ymin), ymax);

            if (!grid.feasible(ia, nx, ny, w, h, cur_x.data(), cur_y.data(), n_ko, ko_xywh, ia)) {
                continue;
            }
            cur_x[static_cast<size_t>(ia)] = nx;
            cur_y[static_cast<size_t>(ia)] = ny;

            touched_nets.clear();
            new_spans.clear();
            double d_hpwl = 0.0;
            for (int e : comp_nets[static_cast<size_t>(ia)]) {
                double ns = compute_net_span(
                    e, net_offsets, pin_comp, pin_dx, pin_dy, cur_x.data(), cur_y.data()
                );
                touched_nets.push_back(e);
                new_spans.push_back(ns);
                d_hpwl += ns - cur_net_span[static_cast<size_t>(e)];
            }

            touched_decs.clear();
            new_decs.clear();
            double d_dec = 0.0;
            for (int r : comp_decs[static_cast<size_t>(ia)]) {
                double dc = compute_dec_cost(
                    r, dec_cap, dec_ic, dec_dx, dec_dy, dec_dmax, dec_weight,
                    cur_x.data(), cur_y.data()
                );
                touched_decs.push_back(r);
                new_decs.push_back(dc);
                d_dec += dc - cur_dec_cost[static_cast<size_t>(r)];
            }

            double d_e = d_hpwl + d_dec;
            if (d_e <= 0.0 || u01(rng) < std::exp(-d_e / temp)) {
                grid.remove(ia, ox, oy, w[ia], h[ia]);
                grid.insert(ia, nx, ny, w[ia], h[ia]);
                for (size_t idx = 0; idx < touched_nets.size(); ++idx) {
                    cur_net_span[static_cast<size_t>(touched_nets[idx])] = new_spans[idx];
                }
                for (size_t idx = 0; idx < touched_decs.size(); ++idx) {
                    cur_dec_cost[static_cast<size_t>(touched_decs[idx])] = new_decs[idx];
                }
                cur_hpwl += d_hpwl;
                cur_dec_total += d_dec;
                cur_energy = cur_hpwl + cur_dec_total;
                ++accepted_moves;
                if (cur_energy < best_energy - 1e-12) {
                    best_energy = cur_energy;
                    best_hpwl = cur_hpwl;
                    best_x = cur_x;
                    best_y = cur_y;
                }
            } else {
                cur_x[static_cast<size_t>(ia)] = ox;
                cur_y[static_cast<size_t>(ia)] = oy;
            }
        } else {
            const auto& peers = swap_peers[k_a];
            int ib = peers[rng() % peers.size()];
            double ox_a = cur_x[static_cast<size_t>(ia)];
            double oy_a = cur_y[static_cast<size_t>(ia)];
            double ox_b = cur_x[static_cast<size_t>(ib)];
            double oy_b = cur_y[static_cast<size_t>(ib)];

            double nx_a = std::min(
                std::max(ox_b, margin + 0.5 * w[ia]), bw - margin - 0.5 * w[ia]
            );
            double ny_a = std::min(
                std::max(oy_b, margin + 0.5 * h[ia]), bh - margin - 0.5 * h[ia]
            );
            double nx_b = std::min(
                std::max(ox_a, margin + 0.5 * w[ib]), bw - margin - 0.5 * w[ib]
            );
            double ny_b = std::min(
                std::max(oy_a, margin + 0.5 * h[ib]), bh - margin - 0.5 * h[ib]
            );

            if (std::abs(nx_a - nx_b) < 0.5 * (w[ia] + w[ib]) + clearance + eps &&
                std::abs(ny_a - ny_b) < 0.5 * (h[ia] + h[ib]) + clearance + eps) {
                continue;
            }
            if (!grid.feasible(
                    ia, nx_a, ny_a, w, h, cur_x.data(), cur_y.data(), n_ko, ko_xywh, ia, ib
                ) ||
                !grid.feasible(
                    ib, nx_b, ny_b, w, h, cur_x.data(), cur_y.data(), n_ko, ko_xywh, ia, ib
                )) {
                continue;
            }

            cur_x[static_cast<size_t>(ia)] = nx_a;
            cur_y[static_cast<size_t>(ia)] = ny_a;
            cur_x[static_cast<size_t>(ib)] = nx_b;
            cur_y[static_cast<size_t>(ib)] = ny_b;

            ++stamp;
            if (stamp == 0) {
                std::fill(seen_net.begin(), seen_net.end(), 0);
                std::fill(seen_dec.begin(), seen_dec.end(), 0);
                stamp = 1;
            }
            touched_nets.clear();
            new_spans.clear();
            double d_hpwl = 0.0;
            for (int cid : {ia, ib}) {
                for (int e : comp_nets[static_cast<size_t>(cid)]) {
                    if (seen_net[static_cast<size_t>(e)] == stamp) continue;
                    seen_net[static_cast<size_t>(e)] = stamp;
                    double ns = compute_net_span(
                        e, net_offsets, pin_comp, pin_dx, pin_dy, cur_x.data(), cur_y.data()
                    );
                    touched_nets.push_back(e);
                    new_spans.push_back(ns);
                    d_hpwl += ns - cur_net_span[static_cast<size_t>(e)];
                }
            }

            touched_decs.clear();
            new_decs.clear();
            double d_dec = 0.0;
            for (int cid : {ia, ib}) {
                for (int r : comp_decs[static_cast<size_t>(cid)]) {
                    if (seen_dec[static_cast<size_t>(r)] == stamp) continue;
                    seen_dec[static_cast<size_t>(r)] = stamp;
                    double dc = compute_dec_cost(
                        r, dec_cap, dec_ic, dec_dx, dec_dy, dec_dmax, dec_weight,
                        cur_x.data(), cur_y.data()
                    );
                    touched_decs.push_back(r);
                    new_decs.push_back(dc);
                    d_dec += dc - cur_dec_cost[static_cast<size_t>(r)];
                }
            }

            double d_e = d_hpwl + d_dec;
            if (d_e <= 0.0 || u01(rng) < std::exp(-d_e / temp)) {
                grid.remove(ia, ox_a, oy_a, w[ia], h[ia]);
                grid.remove(ib, ox_b, oy_b, w[ib], h[ib]);
                grid.insert(ia, nx_a, ny_a, w[ia], h[ia]);
                grid.insert(ib, nx_b, ny_b, w[ib], h[ib]);
                for (size_t idx = 0; idx < touched_nets.size(); ++idx) {
                    cur_net_span[static_cast<size_t>(touched_nets[idx])] = new_spans[idx];
                }
                for (size_t idx = 0; idx < touched_decs.size(); ++idx) {
                    cur_dec_cost[static_cast<size_t>(touched_decs[idx])] = new_decs[idx];
                }
                cur_hpwl += d_hpwl;
                cur_dec_total += d_dec;
                cur_energy = cur_hpwl + cur_dec_total;
                ++accepted_moves;
                if (cur_energy < best_energy - 1e-12) {
                    best_energy = cur_energy;
                    best_hpwl = cur_hpwl;
                    best_x = cur_x;
                    best_y = cur_y;
                }
            } else {
                cur_x[static_cast<size_t>(ia)] = ox_a;
                cur_y[static_cast<size_t>(ia)] = oy_a;
                cur_x[static_cast<size_t>(ib)] = ox_b;
                cur_y[static_cast<size_t>(ib)] = oy_b;
            }
        }
    }

    double exact_best_hpwl = 0.0;
    for (int e = 0; e < n_nets; ++e) {
        exact_best_hpwl += compute_net_span(
            e, net_offsets, pin_comp, pin_dx, pin_dy, best_x.data(), best_y.data()
        );
    }
    for (int i = 0; i < n; ++i) {
        out_x[i] = best_x[static_cast<size_t>(i)];
        out_y[i] = best_y[static_cast<size_t>(i)];
        final_out_x[i] = cur_x[static_cast<size_t>(i)];
        final_out_y[i] = cur_y[static_cast<size_t>(i)];
    }

    double elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t_start
    ).count();
    stats_out[0] = initial_hpwl;
    stats_out[1] = exact_best_hpwl;
    stats_out[2] = cur_hpwl;
    stats_out[3] = static_cast<double>(total_moves);
    stats_out[4] = static_cast<double>(accepted_moves);
    stats_out[5] = elapsed;
    stats_out[6] = cur_energy;
    stats_out[7] = best_energy;
    return legal_ok;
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
    );
}

int diffplace_repair_decoupling(
    int n, double bw, double bh, double clearance, double margin,
    const double* w, const double* h, const uint8_t* fixed,
    const double* x0, const double* y0,
    const double* x_in, const double* y_in,
    int n_ko, const double* ko_xywh,
    int n_dec, const int32_t* dec_cap, const int32_t* dec_ic,
    const double* dec_dx, const double* dec_dy, const double* dec_dmax,
    double* out_x, double* out_y
) {
    return repair_decoupling_impl(
        n, bw, bh, clearance, margin,
        w, h, fixed, x0, y0, x_in, y_in,
        n_ko, ko_xywh,
        n_dec, dec_cap, dec_ic, dec_dx, dec_dy, dec_dmax,
        out_x, out_y
    );
}

int diffplace_anneal(
    int n, double bw, double bh, double clearance, double margin,
    const double* w, const double* h, const uint8_t* fixed,
    const double* x0, const double* y0,
    int n_ko, const double* ko_xywh,
    int n_nets, const int32_t* net_offsets, const int32_t* pin_comp,
    const double* pin_dx, const double* pin_dy,
    int n_dec, const int32_t* dec_cap, const int32_t* dec_ic,
    const double* dec_dx, const double* dec_dy, const double* dec_dmax,
    double dec_weight,
    uint64_t seed, double budget_sec, int64_t max_moves,
    double c_t0, double r_cool, double p_swap, double s_scale,
    double* out_x, double* out_y,
    double* final_out_x, double* final_out_y,
    double* stats_out
) {
    bool bad_rule = false;
    for (int r = 0; r < n_dec && !bad_rule; ++r) {
        bad_rule = dec_cap[r] < 0 || dec_cap[r] >= n || dec_ic[r] < 0 || dec_ic[r] >= n;
    }
    bool no_stop = std::isnan(budget_sec) || (budget_sec <= 0.0 && max_moves <= 0);
    if (n < 0 || n_dec < 0 || bad_rule || no_stop) {
        for (int i = 0; i < 8; ++i) {
            stats_out[i] = 0.0;
        }
        for (int i = 0; i < n; ++i) {
            out_x[i] = 0.0;
            out_y[i] = 0.0;
            final_out_x[i] = 0.0;
            final_out_y[i] = 0.0;
        }
        return 0;
    }
    return anneal_impl(
        n, bw, bh, clearance, margin,
        w, h, fixed, x0, y0,
        n_ko, ko_xywh,
        n_nets, net_offsets, pin_comp, pin_dx, pin_dy,
        n_dec, dec_cap, dec_ic, dec_dx, dec_dy, dec_dmax, dec_weight,
        seed, budget_sec, max_moves,
        c_t0, r_cool, p_swap, s_scale,
        out_x, out_y, final_out_x, final_out_y, stats_out
    ) ? 1 : 0;
}

}
