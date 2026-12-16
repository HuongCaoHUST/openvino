#include "ocsort_tracker.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>

namespace {

constexpr int kStateDim = 7;
constexpr int kMeasDim = 4;
constexpr double kPi = 3.14159265358979323846;

using Matrix7 = std::array<std::array<double, kStateDim>, kStateDim>;
using Matrix4 = std::array<std::array<double, kMeasDim>, kMeasDim>;
using Matrix74 = std::array<std::array<double, kMeasDim>, kStateDim>;
using Matrix47 = std::array<std::array<double, kStateDim>, kMeasDim>;

double boxWidth(const cv::Rect2f& box) {
    return box.width;
}

double boxHeight(const cv::Rect2f& box) {
    return box.height;
}

cv::Point2f boxCenter(const cv::Rect2f& box) {
    return {box.x + box.width * 0.5f, box.y + box.height * 0.5f};
}

cv::Rect2f detectionBox(const Detection& det) {
    return {static_cast<float>(det.box.x),
            static_cast<float>(det.box.y),
            static_cast<float>(det.box.width),
            static_cast<float>(det.box.height)};
}

float intersectionOverUnion(const cv::Rect2f& a, const cv::Rect2f& b) {
    const float x1 = std::max(a.x, b.x);
    const float y1 = std::max(a.y, b.y);
    const float x2 = std::min(a.x + a.width, b.x + b.width);
    const float y2 = std::min(a.y + a.height, b.y + b.height);
    const float iw = std::max(0.0f, x2 - x1);
    const float ih = std::max(0.0f, y2 - y1);
    const float inter = iw * ih;
    const float area_a = std::max(0.0f, a.width) * std::max(0.0f, a.height);
    const float area_b = std::max(0.0f, b.width) * std::max(0.0f, b.height);
    const float denom = area_a + area_b - inter;
    return denom > 1e-6f ? inter / denom : 0.0f;
}

bool invert4x4(const Matrix4& src, Matrix4& dst) {
    double a[kMeasDim][2 * kMeasDim] = {};
    for (int i = 0; i < kMeasDim; ++i) {
        for (int j = 0; j < kMeasDim; ++j) {
            a[i][j] = src[i][j];
        }
        a[i][kMeasDim + i] = 1.0;
    }

    for (int col = 0; col < kMeasDim; ++col) {
        int pivot = col;
        for (int row = col + 1; row < kMeasDim; ++row) {
            if (std::fabs(a[row][col]) > std::fabs(a[pivot][col])) {
                pivot = row;
            }
        }
        if (std::fabs(a[pivot][col]) < 1e-12) {
            return false;
        }
        if (pivot != col) {
            for (int j = 0; j < 2 * kMeasDim; ++j) {
                std::swap(a[pivot][j], a[col][j]);
            }
        }
        const double div = a[col][col];
        for (int j = 0; j < 2 * kMeasDim; ++j) {
            a[col][j] /= div;
        }
        for (int row = 0; row < kMeasDim; ++row) {
            if (row == col) {
                continue;
            }
            const double factor = a[row][col];
            if (std::fabs(factor) < 1e-18) {
                continue;
            }
            for (int j = 0; j < 2 * kMeasDim; ++j) {
                a[row][j] -= factor * a[col][j];
            }
        }
    }

    for (int i = 0; i < kMeasDim; ++i) {
        for (int j = 0; j < kMeasDim; ++j) {
            dst[i][j] = a[i][kMeasDim + j];
        }
    }
    return true;
}

struct KalmanFilter {
    double x[kStateDim] = {};
    double P[kStateDim][kStateDim] = {};

    void init(const cv::Rect2f& box) {
        const double w = std::max(1.0, static_cast<double>(boxWidth(box)));
        const double h = std::max(1.0, static_cast<double>(boxHeight(box)));
        const double cx = box.x + w * 0.5;
        const double cy = box.y + h * 0.5;
        const double s = w * h;
        const double r = w / (h + 1e-6);

        for (int i = 0; i < kStateDim; ++i) {
            x[i] = 0.0;
            for (int j = 0; j < kStateDim; ++j) {
                P[i][j] = 0.0;
            }
            P[i][i] = 10.0;
        }
        x[0] = cx;
        x[1] = cy;
        x[2] = s;
        x[3] = r;
        for (int i = 4; i < kStateDim; ++i) {
            P[i][i] = 10000.0;
        }
    }

    void predict(double dt) {
        if (!(dt > 0.0)) {
            return;
        }

        double F[kStateDim][kStateDim] = {};
        for (int i = 0; i < kStateDim; ++i) {
            F[i][i] = 1.0;
        }
        F[0][4] = dt;
        F[1][5] = dt;
        F[2][6] = dt;

        double nx[kStateDim] = {};
        for (int i = 0; i < kStateDim; ++i) {
            for (int j = 0; j < kStateDim; ++j) {
                nx[i] += F[i][j] * x[j];
            }
        }

        double FP[kStateDim][kStateDim] = {};
        for (int i = 0; i < kStateDim; ++i) {
            for (int k = 0; k < kStateDim; ++k) {
                const double fik = F[i][k];
                if (fik == 0.0) {
                    continue;
                }
                for (int j = 0; j < kStateDim; ++j) {
                    FP[i][j] += fik * P[k][j];
                }
            }
        }

        double nP[kStateDim][kStateDim] = {};
        for (int i = 0; i < kStateDim; ++i) {
            for (int j = 0; j < kStateDim; ++j) {
                double sum = 0.0;
                for (int k = 0; k < kStateDim; ++k) {
                    sum += FP[i][k] * F[j][k];
                }
                nP[i][j] = sum;
            }
        }

        const double q[kStateDim] = {4.0, 4.0, 4.0, 0.4, 100.0, 100.0, 10.0};
        for (int i = 0; i < kStateDim; ++i) {
            x[i] = nx[i];
            for (int j = 0; j < kStateDim; ++j) {
                P[i][j] = nP[i][j];
            }
            P[i][i] += q[i] * dt;
        }
    }

    void update(const cv::Rect2f& box) {
        const double w = std::max(1.0, static_cast<double>(boxWidth(box)));
        const double h = std::max(1.0, static_cast<double>(boxHeight(box)));
        const double z[kMeasDim] = {
            box.x + w * 0.5,
            box.y + h * 0.5,
            w * h,
            w / (h + 1e-6),
        };

        double y[kMeasDim] = {};
        for (int i = 0; i < kMeasDim; ++i) {
            y[i] = z[i] - x[i];
        }

        const double r_diag[kMeasDim] = {1.0, 1.0, 10.0, 10.0};
        Matrix4 S = {};
        for (int i = 0; i < kMeasDim; ++i) {
            for (int j = 0; j < kMeasDim; ++j) {
                S[i][j] = P[i][j];
            }
            S[i][i] += r_diag[i];
        }

        Matrix4 SI = {};
        if (!invert4x4(S, SI)) {
            return;
        }

        Matrix74 K = {};
        for (int i = 0; i < kStateDim; ++i) {
            for (int j = 0; j < kMeasDim; ++j) {
                double sum = 0.0;
                for (int k = 0; k < kMeasDim; ++k) {
                    sum += P[i][k] * SI[k][j];
                }
                K[i][j] = sum;
            }
        }

        for (int i = 0; i < kStateDim; ++i) {
            for (int j = 0; j < kMeasDim; ++j) {
                x[i] += K[i][j] * y[j];
            }
        }

        Matrix7 A = {};
        for (int i = 0; i < kStateDim; ++i) {
            for (int j = 0; j < kStateDim; ++j) {
                A[i][j] = (i == j ? 1.0 : 0.0) - (j < kMeasDim ? K[i][j] : 0.0);
            }
        }

        double AP[kStateDim][kStateDim] = {};
        for (int i = 0; i < kStateDim; ++i) {
            for (int k = 0; k < kStateDim; ++k) {
                const double aik = A[i][k];
                for (int j = 0; j < kStateDim; ++j) {
                    AP[i][j] += aik * P[k][j];
                }
            }
        }

        double nP[kStateDim][kStateDim] = {};
        for (int i = 0; i < kStateDim; ++i) {
            for (int j = 0; j < kStateDim; ++j) {
                double sum = 0.0;
                for (int k = 0; k < kStateDim; ++k) {
                    sum += AP[i][k] * A[j][k];
                }
                for (int a = 0; a < kMeasDim; ++a) {
                    for (int b = 0; b < kMeasDim; ++b) {
                        const double rab = (a == b ? r_diag[a] : 0.0);
                        sum += K[i][a] * rab * K[j][b];
                    }
                }
                nP[i][j] = sum;
            }
        }
        for (int i = 0; i < kStateDim; ++i) {
            for (int j = 0; j < kStateDim; ++j) {
                P[i][j] = nP[i][j];
            }
        }
    }
};

cv::Rect2f boxFromState(const KalmanFilter& kf, double dt) {
    const double cx = kf.x[0] + kf.x[4] * dt;
    const double cy = kf.x[1] + kf.x[5] * dt;
    double s = kf.x[2] + kf.x[6] * dt;
    const double r = kf.x[3];
    if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(s) || !std::isfinite(r)) {
        return {};
    }
    if (s < 1.0) {
        s = 1.0;
    }
    const double safe_r = std::max(0.05, r);
    const double w = std::sqrt(s * safe_r);
    const double h = s / std::max(w, 1e-6);
    return {static_cast<float>(cx - w * 0.5),
            static_cast<float>(cy - h * 0.5),
            static_cast<float>(w),
            static_cast<float>(h)};
}

std::vector<int> hungarianMaximize(const std::vector<std::vector<double>>& weight) {
    const int n = static_cast<int>(weight.size());
    if (n == 0) {
        return {};
    }
    const int m = static_cast<int>(weight[0].size());
    const double kInf = std::numeric_limits<double>::infinity();
    std::vector<double> u(n + 1, 0.0);
    std::vector<double> v(m + 1, 0.0);
    std::vector<int> p(m + 1, 0);
    std::vector<int> way(m + 1, 0);

    for (int i = 1; i <= n; ++i) {
        p[0] = i;
        int j0 = 0;
        std::vector<double> minv(m + 1, kInf);
        std::vector<char> used(m + 1, 0);
        do {
            used[j0] = 1;
            const int i0 = p[j0];
            int j1 = 0;
            double delta = kInf;
            for (int j = 1; j <= m; ++j) {
                if (used[j]) {
                    continue;
                }
                const double cur = -weight[i0 - 1][j - 1] - u[i0] - v[j];
                if (cur < minv[j]) {
                    minv[j] = cur;
                    way[j] = j0;
                }
                if (minv[j] < delta) {
                    delta = minv[j];
                    j1 = j;
                }
            }
            if (!std::isfinite(delta)) {
                break;
            }
            for (int j = 0; j <= m; ++j) {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (p[j0] != 0);

        do {
            const int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0);
    }

    std::vector<int> assignment(n, -1);
    for (int j = 1; j <= m; ++j) {
        if (p[j] > 0) {
            assignment[p[j] - 1] = j - 1;
        }
    }
    return assignment;
}

}

struct Track {
    int id = 0;
    int class_id = 0;
    float conf = 0.0f;
    KalmanFilter kf;
    double state_time = 0.0;
    double last_obs_time = 0.0;
    cv::Rect2f last_obs_box;
    cv::Rect2f prev_obs_box;
    bool has_prev_obs = false;
    cv::Point2f velocity_dir = {0.0f, 0.0f};
    cv::Point2f velocity = {0.0f, 0.0f};
    int missed_updates = 0;
    int hits = 1;
};

struct OcSortTracker::Impl {
    float iou_threshold;
    float inertia;
    double max_age;
    int min_hits;
    int next_id = 1;
    std::vector<Track> tracks;

    Impl(float iou, float inertia_value, double age, int hits)
        : iou_threshold(iou), inertia(inertia_value), max_age(age), min_hits(hits) {}

    static void clampVelocity(Track& track) {
        const double w = std::max(1.0, static_cast<double>(track.last_obs_box.width));
        const double h = std::max(1.0, static_cast<double>(track.last_obs_box.height));
        const double max_speed = std::max(120.0, 5.0 * std::max(w, h));
        const double speed = std::sqrt(track.kf.x[4] * track.kf.x[4] +
                                       track.kf.x[5] * track.kf.x[5]);
        if (speed > max_speed && speed > 1e-6) {
            const double scale = max_speed / speed;
            track.kf.x[4] *= scale;
            track.kf.x[5] *= scale;
        }
        const double area = std::max(1.0, w * h);
        const double max_vs = std::max(2000.0, 2.0 * area);
        track.kf.x[6] = std::max(-max_vs, std::min(max_vs, track.kf.x[6]));
    }

    void updateTrack(Track& track, const Detection& det, double timestamp) {
        const cv::Rect2f new_box = detectionBox(det);
        const double dt_obs = timestamp - track.last_obs_time;

        if (track.missed_updates > 0 && dt_obs > 1e-6) {
            const cv::Point2f old_c = boxCenter(track.last_obs_box);
            const cv::Point2f new_c = boxCenter(new_box);
            track.kf.x[4] = (new_c.x - old_c.x) / dt_obs;
            track.kf.x[5] = (new_c.y - old_c.y) / dt_obs;
            const double old_s = std::max(1.0f, track.last_obs_box.width * track.last_obs_box.height);
            const double new_s = std::max(1.0f, new_box.width * new_box.height);
            track.kf.x[6] = (new_s - old_s) / dt_obs;
        }

        track.kf.update(new_box);

        if (dt_obs > 1e-6) {
            const cv::Point2f old_c = boxCenter(track.last_obs_box);
            const cv::Point2f new_c = boxCenter(new_box);
            const double dx = new_c.x - old_c.x;
            const double dy = new_c.y - old_c.y;
            const double norm = std::sqrt(dx * dx + dy * dy);
            if (norm > 1e-6) {
                track.velocity_dir = {static_cast<float>(dx / norm),
                                      static_cast<float>(dy / norm)};
            }

            double mvx = dx / dt_obs;
            double mvy = dy / dt_obs;
            const double w = std::max(1.0f, new_box.width);
            const double h = std::max(1.0f, new_box.height);
            const double max_speed = std::max(120.0, 5.0 * std::max(w, h));
            const double measured_speed = std::sqrt(mvx * mvx + mvy * mvy);
            if (measured_speed > max_speed && measured_speed > 1e-6) {
                const double scale = max_speed / measured_speed;
                mvx *= scale;
                mvy *= scale;
            }
            const double tau = 0.2;
            const double alpha =
                track.missed_updates > 0 ? 1.0 : 1.0 - std::exp(-dt_obs / tau);
            track.velocity.x += static_cast<float>(alpha * (mvx - track.velocity.x));
            track.velocity.y += static_cast<float>(alpha * (mvy - track.velocity.y));
        }

        track.prev_obs_box = track.last_obs_box;
        track.has_prev_obs = true;
        track.last_obs_box = new_box;
        track.last_obs_time = timestamp;
        track.conf = det.conf;
        track.class_id = det.class_id;
        track.missed_updates = 0;
        track.hits += 1;
        track.kf.x[4] = track.velocity.x;
        track.kf.x[5] = track.velocity.y;
        clampVelocity(track);
        track.velocity.x = static_cast<float>(track.kf.x[4]);
        track.velocity.y = static_cast<float>(track.kf.x[5]);
    }

    void addTrack(const Detection& det, double timestamp) {
        Track track;
        track.id = next_id++;
        track.class_id = det.class_id;
        track.conf = det.conf;
        track.kf.init(detectionBox(det));
        track.state_time = timestamp;
        track.last_obs_time = timestamp;
        track.last_obs_box = detectionBox(det);
        track.prev_obs_box = track.last_obs_box;
        track.has_prev_obs = false;
        track.velocity_dir = {0.0f, 0.0f};
        track.velocity = {0.0f, 0.0f};
        track.missed_updates = 0;
        track.hits = 1;
        clampVelocity(track);
        tracks.push_back(std::move(track));
    }

    std::vector<TrackedObject> update(const std::vector<Detection>& detections, double timestamp) {
        for (auto it = tracks.begin(); it != tracks.end();) {
            if (timestamp - it->last_obs_time > max_age) {
                it = tracks.erase(it);
            } else {
                ++it;
            }
        }

        for (Track& track : tracks) {
            if (timestamp > track.state_time) {
                track.kf.predict(timestamp - track.state_time);
                track.state_time = timestamp;
            }
        }

        const int nd = static_cast<int>(detections.size());
        const int nt = static_cast<int>(tracks.size());
        std::vector<char> det_matched(nd, 0);
        std::vector<char> trk_matched(nt, 0);

        if (nd > 0 && nt > 0) {
            const int n = std::max(nd, nt);
            std::vector<std::vector<double>> weights(n, std::vector<double>(n, 0.0));
            std::vector<std::vector<char>> valid(nd, std::vector<char>(nt, 0));

            for (int i = 0; i < nd; ++i) {
                const cv::Rect2f dbox = detectionBox(detections[i]);
                const cv::Point2f dcenter = boxCenter(dbox);
                for (int j = 0; j < nt; ++j) {
                    const Track& track = tracks[j];
                    const cv::Rect2f pbox = boxFromState(track.kf, 0.0);
                    const float iou = std::max(intersectionOverUnion(dbox, pbox),
                                               intersectionOverUnion(dbox, track.last_obs_box));
                    if (iou < iou_threshold) {
                        continue;
                    }
                    double angle_cost = 0.0;
                    const cv::Point2f pcenter = boxCenter(track.last_obs_box);
                    const double dx = dcenter.x - pcenter.x;
                    const double dy = dcenter.y - pcenter.y;
                    const double norm = std::sqrt(dx * dx + dy * dy);
                    if (norm > 1e-6 && (track.velocity_dir.x != 0.0f || track.velocity_dir.y != 0.0f)) {
                        const double ux = dx / norm;
                        const double uy = dy / norm;
                        double cos_val = ux * track.velocity_dir.x + uy * track.velocity_dir.y;
                        cos_val = std::max(-1.0, std::min(1.0, cos_val));
                        const double angle = std::acos(cos_val);
                        angle_cost = (kPi * 0.5 - std::fabs(angle)) / kPi;
                    }
                    const double score = static_cast<double>(iou) +
                                         inertia * angle_cost * static_cast<double>(detections[i].conf);
                    weights[i][j] = score;
                    valid[i][j] = 1;
                }
            }

            const std::vector<int> assignment = hungarianMaximize(weights);
            for (int i = 0; i < nd && i < static_cast<int>(assignment.size()); ++i) {
                const int j = assignment[i];
                if (j < 0 || j >= nt) {
                    continue;
                }
                if (!valid[i][j]) {
                    continue;
                }
                updateTrack(tracks[j], detections[i], timestamp);
                det_matched[i] = 1;
                trk_matched[j] = 1;
            }
        }

        std::vector<int> unmatched_dets;
        std::vector<int> unmatched_trks;
        for (int i = 0; i < nd; ++i) {
            if (!det_matched[i]) {
                unmatched_dets.push_back(i);
            }
        }
        for (int j = 0; j < nt; ++j) {
            if (!trk_matched[j]) {
                unmatched_trks.push_back(j);
            }
        }

        if (!unmatched_dets.empty() && !unmatched_trks.empty()) {
            const int nr = static_cast<int>(unmatched_dets.size());
            const int nc = static_cast<int>(unmatched_trks.size());
            const int n = std::max(nr, nc);
            std::vector<std::vector<double>> weights(n, std::vector<double>(n, -1e9));
            std::vector<std::vector<float>> ious(nr, std::vector<float>(nc, 0.0f));

            for (int r = 0; r < nr; ++r) {
                const Detection& det = detections[unmatched_dets[r]];
                const cv::Rect2f dbox = detectionBox(det);
                for (int c = 0; c < nc; ++c) {
                    const Track& track = tracks[unmatched_trks[c]];
                    const float iou = intersectionOverUnion(dbox, track.last_obs_box);
                    ious[r][c] = iou;
                    weights[r][c] = iou >= iou_threshold ? static_cast<double>(iou) : -1e9;
                }
            }
            for (int r = nr; r < n; ++r) {
                for (int c = 0; c < n; ++c) {
                    weights[r][c] = 0.0;
                }
            }
            for (int r = 0; r < nr; ++r) {
                for (int c = nc; c < n; ++c) {
                    weights[r][c] = 0.0;
                }
            }

            const std::vector<int> assignment = hungarianMaximize(weights);
            std::vector<char> det_recovered(nr, 0);
            std::vector<char> trk_recovered(nc, 0);
            for (int r = 0; r < nr && r < static_cast<int>(assignment.size()); ++r) {
                const int c = assignment[r];
                if (c < 0 || c >= nc) {
                    continue;
                }
                if (ious[r][c] < iou_threshold) {
                    continue;
                }
                const int det_idx = unmatched_dets[r];
                const int trk_idx = unmatched_trks[c];
                updateTrack(tracks[trk_idx], detections[det_idx], timestamp);
                det_recovered[r] = 1;
                trk_recovered[c] = 1;
            }

            for (int r = 0; r < nr; ++r) {
                if (det_recovered[r]) {
                    det_matched[unmatched_dets[r]] = 1;
                }
            }
            for (int c = 0; c < nc; ++c) {
                if (trk_recovered[c]) {
                    trk_matched[unmatched_trks[c]] = 1;
                }
            }
        }

        for (int j = 0; j < nt; ++j) {
            if (!trk_matched[j]) {
                tracks[j].missed_updates += 1;
            }
        }

        for (int i = 0; i < nd; ++i) {
            if (!det_matched[i]) {
                addTrack(detections[i], timestamp);
            }
        }

        tracks.erase(std::remove_if(tracks.begin(),
                                    tracks.end(),
                                    [this](const Track& track) {
                                        return track.hits < min_hits && track.missed_updates > 0;
                                    }),
                     tracks.end());

        return predict(timestamp);
    }

    std::vector<TrackedObject> predict(double timestamp) const {
        std::vector<TrackedObject> result;
        result.reserve(tracks.size());
        for (const Track& track : tracks) {
            const double age = timestamp - track.last_obs_time;
            if (age < -0.1 || age > max_age) {
                continue;
            }
            if (track.hits < min_hits) {
                continue;
            }
            if (track.missed_updates > 1 || (track.missed_updates > 0 && age > 0.1)) {
                continue;
            }

            const double w = std::max(1.0f, track.last_obs_box.width);
            const double h = std::max(1.0f, track.last_obs_box.height);
            const double max_speed = std::max(120.0, 5.0 * std::max(w, h));
            double vx = std::max(-max_speed, std::min(max_speed, static_cast<double>(track.velocity.x)));
            double vy = std::max(-max_speed, std::min(max_speed, static_cast<double>(track.velocity.y)));
            const double speed = std::sqrt(vx * vx + vy * vy);
            if (speed > max_speed && speed > 1e-6) {
                vx *= max_speed / speed;
                vy *= max_speed / speed;
            }

            const double safe_age = std::max(0.0, age);
            double effective_dt = safe_age;
            double max_displacement = 1.5 * std::max(w, h);
            if (track.missed_updates > 0) {
                const double damping = 2.5;
                effective_dt = (1.0 - std::exp(-damping * safe_age)) / damping;
                max_displacement = std::max(w, h);
            } else {
                effective_dt = std::min(safe_age, 0.5);
            }

            double dx = vx * effective_dt;
            double dy = vy * effective_dt;
            const double displacement = std::sqrt(dx * dx + dy * dy);
            if (displacement > max_displacement && displacement > 1e-6) {
                const double scale = max_displacement / displacement;
                dx *= scale;
                dy *= scale;
            }

            const cv::Point2f last_center = boxCenter(track.last_obs_box);
            const float cx = static_cast<float>(last_center.x + dx);
            const float cy = static_cast<float>(last_center.y + dy);
            cv::Rect2f box(cx - static_cast<float>(w * 0.5),
                           cy - static_cast<float>(h * 0.5),
                           static_cast<float>(w),
                           static_cast<float>(h));
            if (!std::isfinite(box.x) || !std::isfinite(box.y)) {
                continue;
            }
            result.push_back({track.id,
                              track.class_id,
                              track.conf,
                              box,
                              track.missed_updates > 0});
        }
        return result;
    }
};

OcSortTracker::OcSortTracker(float iou_threshold,
                             float inertia,
                             double max_age,
                             int min_hits)
    : impl_(std::make_unique<Impl>(iou_threshold, inertia, max_age, min_hits)) {}

OcSortTracker::~OcSortTracker() = default;

void OcSortTracker::reset() {
    impl_->tracks.clear();
    impl_->next_id = 1;
}

std::vector<TrackedObject> OcSortTracker::update(const std::vector<Detection>& detections,
                                                 double timestamp) {
    return impl_->update(detections, timestamp);
}

std::vector<TrackedObject> OcSortTracker::predict(double timestamp) const {
    return impl_->predict(timestamp);
}
