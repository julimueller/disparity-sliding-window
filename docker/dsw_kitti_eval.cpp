/**
 * dsw_kitti_eval.cpp -- headless KITTI pedestrian evaluation of Disparity Sliding Window
 * (replication helper; replaces the imshow/waitKey loop of src/disparity_sliding_window_test.cpp).
 *
 * Uses exactly the SGBM and DSW parameters of the upstream test program, runs DSW for a list
 * of adaptive step sizes (Delta) and homogeneity thresholds (sigma), and reports for ALL
 * pedestrian annotations (occluded included, as Fig. 8 / Table III of the paper):
 *   recall at IoU 0.3 / 0.5 / 0.7, mean proposals per image (PPI), mean DSW runtime (ms, SGM excluded)
 *
 * usage: dsw_kitti_eval KITTI_ROOT IDS_FILE OUT_DIR [delta,...] [sigma,...]
 *   KITTI_ROOT/training/{image_2,image_3,calib,label_2}
 *   OUT_DIR/disp/<id>.exr is NOT written; per-image CSV + summary are.
 */
#include <disparity_sliding_window.h>
#include <opencv2/opencv.hpp>
#include <fstream>
#include <sstream>
#include <iostream>
#include <iomanip>
#include <chrono>
#include <limits>

struct GT { std::string type; float x1, y1, x2, y2; int occ; };

static std::vector<GT> loadLabels(const std::string &f) {
    std::vector<GT> v; std::ifstream in(f); std::string line;
    while (std::getline(in, line)) {
        std::istringstream ss(line); GT g; float trunc, alpha;
        if (ss >> g.type >> trunc >> g.occ >> alpha >> g.x1 >> g.y1 >> g.x2 >> g.y2) v.push_back(g);
    }
    return v;
}

static void readCalib(const std::string &f, cv::Mat &pl, cv::Mat &pr) {
    pl = cv::Mat(3, 4, CV_32FC1); pr = cv::Mat(3, 4, CV_32FC1);
    std::ifstream in(f); std::string line;
    while (std::getline(in, line)) {
        std::istringstream ss(line); std::string key; ss >> key;
        cv::Mat *m = key == "P2:" ? &pl : (key == "P3:" ? &pr : 0);
        if (!m) continue;
        for (int i = 0; i < 12; ++i) ss >> m->at<float>(i);
    }
}

// same IoU as upstream test (cv::Rect, integer boxes)
static float iou(const GT &g, const Rect &h) {
    cv::Rect l((int)g.x1, (int)g.y1, (int)(g.x2 - g.x1), (int)(g.y2 - g.y1));
    cv::Rect r((int)h.x_, (int)h.y_, (int)h.w_, (int)h.h_);
    float i = (l & r).area(); float u = l.area() + r.area() - i;
    return u > 0 ? i / u : 0.f;
}

static std::vector<float> parseList(const std::string &s) {
    std::vector<float> v; std::stringstream ss(s); std::string t;
    while (std::getline(ss, t, ',')) v.push_back(std::stof(t));
    return v;
}

int main(int argc, char **argv) {
    if (argc < 4) { std::cerr << "usage: dsw_kitti_eval KITTI_ROOT IDS_FILE OUT_DIR [deltas] [sigmas]\n"; return 2; }
    std::string root = std::string(argv[1]) + "/training/", out = argv[3];
    std::vector<float> deltas = parseList(argc > 4 ? argv[4] : "0.1,0.3,0.5");
    std::vector<float> sigmas = parseList(argc > 5 ? argv[5] : "1.0");
    std::vector<std::string> ids; { std::ifstream in(argv[2]); std::string s; while (in >> s) ids.push_back(s); }

    // SGM parameters: identical to src/disparity_sliding_window_test.cpp
    int min_disparity = 2, max_disparity = 114, window_size = 5;
    cv::StereoSGBM SGM(min_disparity, max_disparity - min_disparity, window_size,
                       8 * 3 * window_size * window_size, 32 * 3 * window_size * window_size,
                       1, 0, 10, 100, 32, false);
    const float thr[3] = {0.3f, 0.5f, 0.7f};

    // precompute disparities once (SGM time reported separately)
    std::vector<cv::Mat> disps, Ks; std::vector<float> txs; std::vector<std::vector<GT> > peds;
    double sgm_ms = 0;
    for (size_t k = 0; k < ids.size(); ++k) {
        cv::Mat L = cv::imread(root + "image_2/" + ids[k] + ".png", -1), R = cv::imread(root + "image_3/" + ids[k] + ".png", -1);
        if (L.empty() || R.empty()) { std::cerr << "missing image " << ids[k] << std::endl; return 1; }
        cv::Mat pl, pr, K, Rm, t, disp; readCalib(root + "calib/" + ids[k] + ".txt", pl, pr);
        cv::decomposeProjectionMatrix(pl, K, Rm, t);
        auto t0 = std::chrono::steady_clock::now();
        SGM(L, R, disp);
        sgm_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        disp.convertTo(disp, CV_32F, 1.0 / 16.0, 0.0);
        disp.setTo(std::numeric_limits<float>::quiet_NaN(), disp == 1.0);
        if (k == 0) {  // save one colour-mapped disparity for the log
            cv::Mat d8; cv::Mat d = disp.clone(); cv::patchNaNs(d, 0); d.convertTo(d8, CV_8U, 255.0 / max_disparity);
            cv::Mat c; cv::applyColorMap(d8, c, cv::COLORMAP_JET); cv::imwrite(out + "/disparity_" + ids[k] + ".png", c);
        }
        std::vector<GT> all = loadLabels(root + "label_2/" + ids[k] + ".txt"), p;
        for (auto &g : all) if (g.type == "Pedestrian") p.push_back(g);
        disps.push_back(disp); Ks.push_back(K); txs.push_back(pr.at<float>(0, 3)); peds.push_back(p);
    }
    size_t npeds = 0; for (auto &p : peds) npeds += p.size();
    std::cout << "[eval] frames=" << ids.size() << " pedestrians=" << npeds
              << " mean SGBM ms/frame=" << std::fixed << std::setprecision(1) << sgm_ms / ids.size() << std::endl;

    std::ofstream csv(out + "/dsw_summary.csv");
    csv << "method,delta,sigma,frames,pedestrians,recall_iou0.3,recall_iou0.5,recall_iou0.7,mean_ppi,mean_ms\n";
    std::cout << "method  delta sigma  R@0.3  R@0.5  R@0.7   PPI     ms/frame" << std::endl;
    for (float sigma : sigmas) for (float delta : deltas) {
        DisparitySlidingWindow DSW(0.6f, 1.73f, 2.88f, 10, 200, 10, 4, sigma, delta,
                                   DisparitySlidingWindow::HOMOGENEITY_VERIFICATION::PEDESTRIAN);
        size_t hit[3] = {0, 0, 0}; double ppi = 0, ms = 0;
        cv::Mat dist(1, 5, CV_32FC1, cv::Scalar(0.));
        for (size_t k = 0; k < ids.size(); ++k) {
            DSW.initLookUpTable(txs[k], Ks[k], dist, 0, 114, 1. / 16.);
            // generate() writes NaNs into its input (disparity_copy shares the buffer, upstream behaviour),
            // so every configuration gets a fresh copy of the SGBM disparity.
            cv::Mat d = disps[k].clone();
            cv::Mat dst; std::vector<Rect> hyps;
            auto t0 = std::chrono::steady_clock::now();
            DSW.generate(d, dst, hyps, txs[k]);
            ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            ppi += hyps.size();
            for (auto &g : peds[k]) {
                float best = 0; for (auto &h : hyps) best = std::max(best, iou(g, h));
                for (int i = 0; i < 3; ++i) if (best >= thr[i]) ++hit[i];
            }
        }
        double r[3]; for (int i = 0; i < 3; ++i) r[i] = double(hit[i]) / npeds;
        std::cout << "DSW     " << std::setprecision(2) << delta << "  " << sigma << "   " << std::setprecision(3)
                  << r[0] << "  " << r[1] << "  " << r[2] << "  " << std::setprecision(0) << ppi / ids.size()
                  << "  " << std::setprecision(2) << ms / ids.size() << std::endl;
        csv << "DSW," << delta << "," << sigma << "," << ids.size() << "," << npeds << "," << r[0] << "," << r[1]
            << "," << r[2] << "," << ppi / ids.size() << "," << ms / ids.size() << "\n";
    }
    return 0;
}
