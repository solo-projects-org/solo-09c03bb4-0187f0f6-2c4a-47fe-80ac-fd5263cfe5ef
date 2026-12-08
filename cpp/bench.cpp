// Native benchmark: fused direct NV12->NCHW crop vs the baseline that first
// converts each whole frame to a full-frame RGB temp image and then crops.
//
// Loads the fixed fixture described by tools/generate_fixture.py
// (fixtures/bench_manifest.tsv + raw planes), warms up both paths on the same
// machine/process, measures native wall time, compares every output value of
// the two paths, and reports peak temporary memory excluding the input NV12
// planes and the final output tensors.
//
// Usage:
//   nv12_bench [--manifest PATH] [--out PATH] [--warmup N] [--iters N]
#include "nv12_core.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <sys/utsname.h>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {

struct FixtureFrame {
    std::string id;
    int width = 0, height = 0;
    int y_stride = 0, uv_stride = 0;
    std::string y_path, uv_path;
    std::vector<std::uint8_t> y, uv;
};

struct FixtureCrop {
    std::string frame_id;
    std::string workpiece_id;
    int x = 0, y = 0, width = 0, height = 0;
};

struct Fixture {
    std::vector<FixtureFrame> frames;
    std::vector<FixtureCrop> crops;
};

std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

std::vector<std::uint8_t> read_file(const fs::path& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) {
        throw std::runtime_error("cannot open file: " + p.string());
    }
    std::streamsize n = f.tellg();
    f.seekg(0);
    std::vector<std::uint8_t> buf(static_cast<size_t>(n));
    if (n > 0 && !f.read(reinterpret_cast<char*>(buf.data()), n)) {
        throw std::runtime_error("cannot read file: " + p.string());
    }
    return buf;
}

Fixture load_fixture(const fs::path& manifest_path) {
    std::ifstream in(manifest_path);
    if (!in) {
        throw std::runtime_error("cannot open manifest: " + manifest_path.string());
    }
    const fs::path base = manifest_path.parent_path();
    Fixture fx;
    std::string line;
    while (std::getline(in, line)) {
        line = trim(line);
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        std::string tag;
        ss >> tag;
        if (tag == "FRAME") {
            FixtureFrame fr;
            std::string yrel, uvrel;
            ss >> fr.id >> fr.width >> fr.height >> fr.y_stride >>
                fr.uv_stride >> yrel >> uvrel;
            if (!ss) throw std::runtime_error("bad FRAME line: " + line);
            fr.y_path = (base / yrel).string();
            fr.uv_path = (base / uvrel).string();
            fr.y = read_file(fr.y_path);
            fr.uv = read_file(fr.uv_path);
            fx.frames.push_back(std::move(fr));
        } else if (tag == "CROP") {
            FixtureCrop c;
            ss >> c.frame_id >> c.workpiece_id >> c.x >> c.y >>
                c.width >> c.height;
            if (!ss) throw std::runtime_error("bad CROP line: " + line);
            fx.crops.push_back(c);
        } else {
            throw std::runtime_error("unknown manifest tag: " + tag);
        }
    }
    if (fx.frames.empty() || fx.crops.empty()) {
        throw std::runtime_error("manifest has no frames or crops");
    }
    return fx;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

double mean_of(const std::vector<double>& v) {
    return std::accumulate(v.begin(), v.end(), 0.0) /
           static_cast<double>(v.size());
}

double percentile(std::vector<double> v, double q) {
    std::sort(v.begin(), v.end());
    if (v.empty()) return 0.0;
    size_t idx = static_cast<size_t>(std::ceil(q * v.size())) - 1;
    idx = std::min(idx, v.size() - 1);
    return v[idx];
}

double time_call(const std::function<int()>& fn) {
    auto t0 = Clock::now();
    int rc = fn();
    auto t1 = Clock::now();
    if (rc != NV12_OK) {
        throw std::runtime_error("native call failed with code " +
                                std::to_string(rc));
    }
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    for (char ch : s) {
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out += ch;
        }
    }
    return out;
}

std::string cpu_model() {
    std::ifstream cpu("/proc/cpuinfo");
    std::string line;
    while (std::getline(cpu, line)) {
        if (line.rfind("model name", 0) == 0) {
            auto pos = line.find(':');
            if (pos != std::string::npos) return trim(line.substr(pos + 1));
        }
    }
    return "unknown";
}

std::string now_iso() {
    std::time_t t = std::time(nullptr);
    std::tm tmv{};
    gmtime_r(&t, &tmv);
    char buf[64];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tmv);
    return buf;
}

struct Args {
    std::string manifest = "fixtures/bench_manifest.tsv";
    std::string out = "reports/benchmark_report.json";
    int warmup = 20;
    int iters = 200;
};

Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need = [&](const char* name) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + name);
            return argv[++i];
        };
        if (arg == "--manifest") a.manifest = need("--manifest");
        else if (arg == "--out") a.out = need("--out");
        else if (arg == "--warmup") a.warmup = std::atoi(need("--warmup").c_str());
        else if (arg == "--iters") a.iters = std::atoi(need("--iters").c_str());
        else if (arg == "-h" || arg == "--help") {
            std::cout << "usage: nv12_bench [--manifest PATH] [--out PATH] "
                         "[--warmup N] [--iters N]\n";
            std::exit(0);
        } else {
            throw std::runtime_error("unknown argument: " + arg);
        }
    }
    if (a.warmup < 0 || a.iters <= 0) {
        throw std::runtime_error("warmup must be >= 0 and iters > 0");
    }
    return a;
}

}  // namespace

int main(int argc, char** argv) {
    Args args;
    try {
        args = parse_args(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "argument error: " << e.what() << "\n";
        return 2;
    }

    try {
        const Fixture fx = load_fixture(args.manifest);

        std::map<std::string, int> frame_index;
        std::vector<nv12_frame_t> frames;
        frames.reserve(fx.frames.size());
        for (size_t i = 0; i < fx.frames.size(); ++i) {
            const FixtureFrame& f = fx.frames[i];
            frame_index[f.id] = static_cast<int>(i);
            nv12_frame_t fr{};
            fr.y = f.y.data();
            fr.y_bytes = f.y.size();
            fr.uv = f.uv.data();
            fr.uv_bytes = f.uv.size();
            fr.width = f.width;
            fr.height = f.height;
            fr.y_stride = f.y_stride;
            fr.uv_stride = f.uv_stride;
            frames.push_back(fr);
        }

        std::vector<nv12_crop_t> crops;
        crops.reserve(fx.crops.size());
        int crop_w = fx.crops[0].width;
        int crop_h = fx.crops[0].height;
        for (const FixtureCrop& c : fx.crops) {
            auto it = frame_index.find(c.frame_id);
            if (it == frame_index.end()) {
                throw std::runtime_error("crop references unknown frame: " +
                                         c.frame_id);
            }
            if (c.width != crop_w || c.height != crop_h) {
                throw std::runtime_error("crop windows are not equal sized");
            }
            crops.push_back({it->second, c.x, c.y, c.width, c.height});
        }

        const size_t total_floats =
            crops.size() * 3ULL * static_cast<size_t>(crop_h) * crop_w;
        std::vector<float> out_fused(total_floats);
        std::vector<float> out_base(total_floats);
        char err[1024] = {0};

        auto run_fused = [&]() {
            return nv12_convert_fused(frames.data(),
                                       static_cast<int>(frames.size()),
                                       crops.data(),
                                       static_cast<int>(crops.size()),
                                       out_fused.data(), total_floats,
                                       err, sizeof(err));
        };
        nv12_mem_stats_t mem{};
        auto run_baseline = [&]() {
            return nv12_convert_baseline(frames.data(),
                                         static_cast<int>(frames.size()),
                                         crops.data(),
                                         static_cast<int>(crops.size()),
                                         out_base.data(), total_floats,
                                         &mem, err, sizeof(err));
        };

        // Warmup both paths (same machine, same process, same inputs).
        for (int w = 0; w < args.warmup; ++w) {
            if (run_fused() != NV12_OK)
                throw std::runtime_error(std::string("fused warmup failed: ") + err);
            if (run_baseline() != NV12_OK)
                throw std::runtime_error(std::string("baseline warmup failed: ") + err);
        }

        std::vector<double> fused_ms, base_ms;
        fused_ms.reserve(args.iters);
        base_ms.reserve(args.iters);
        for (int it = 0; it < args.iters; ++it) {
            fused_ms.push_back(time_call(run_fused));
            base_ms.push_back(time_call(run_baseline));
        }

        // Dedicated memory probe for the baseline (fresh stats). The fused
        // path performs no heap temp allocation by construction.
        nv12_mem_stats_t mem_probe{};
        if (nv12_convert_baseline(frames.data(),
                                   static_cast<int>(frames.size()),
                                   crops.data(),
                                   static_cast<int>(crops.size()),
                                   out_base.data(), total_floats,
                                   &mem_probe, err, sizeof(err)) != NV12_OK) {
            throw std::runtime_error(std::string("baseline mem probe failed: ") + err);
        }

        // Value-by-value parity between the two native paths.
        size_t mismatches = 0;
        double max_abs_diff = 0.0;
        for (size_t i = 0; i < total_floats; ++i) {
            const float a = out_fused[i];
            const float b = out_base[i];
            if (a != b) {
                ++mismatches;
                max_abs_diff = std::max(max_abs_diff,
                                        std::fabs(static_cast<double>(a) - b));
            }
        }

        const double f_med = median(fused_ms);
        const double b_med = median(base_ms);
        const double speedup = b_med / f_med;

        struct utsname uts{};
        uname(&uts);

        std::cout << "============================================================\n";
        std::cout << " NV12 batch crop native benchmark\n";
        std::cout << " fixture   : " << args.manifest << "\n";
        std::cout << " frames    : " << fx.frames.size()
                  << "  crops    : " << fx.crops.size()
                  << "  crop     : " << crop_w << "x" << crop_h << "\n";
        std::cout << " tensor    : [" << fx.crops.size() << ",3," << crop_h
                  << "," << crop_w << "] float32 (" << total_floats * 4
                  << " bytes)\n";
        std::cout << " warmup    : " << args.warmup << "  iters : "
                  << args.iters << " (alternating rounds)\n";
        std::cout << " host      : " << uts.sysname << " " << uts.release
                  << " " << uts.machine << " | " << cpu_model() << "\n";
        std::cout << " cores     : " << std::thread::hardware_concurrency()
                  << " logical\n";
        std::cout << "------------------------------------------------------------\n";
        std::cout << " path                         median(ms)  min(ms)   "
                     "mean(ms)  p95(ms)\n";
        std::printf(" fused direct (no full-frame RGB)  %10.4f %9.4f %9.4f "
                    "%9.4f\n",
                    f_med, *std::min_element(fused_ms.begin(), fused_ms.end()),
                    mean_of(fused_ms), percentile(fused_ms, 0.95));
        std::printf(" baseline full-frame->crop         %10.4f %9.4f %9.4f "
                    "%9.4f\n",
                    b_med, *std::min_element(base_ms.begin(), base_ms.end()),
                    mean_of(base_ms), percentile(base_ms, 0.95));
        std::cout << "------------------------------------------------------------\n";
        std::printf(" median speedup baseline/fused     : %.3fx\n", speedup);
        std::printf(" fused  temp peak memory           : %zu bytes (%.3f MiB)\n",
                    size_t{0}, 0.0);
        std::printf(" baseline temp peak memory         : %zu bytes (%.3f MiB)\n",
                    mem_probe.temp_peak_bytes,
                    mem_probe.temp_peak_bytes / (1024.0 * 1024.0));
        std::printf(" baseline temp buffers allocated   : %d (cumulative %zu bytes)\n",
                    mem_probe.temp_buffer_count,
                    mem_probe.temp_total_alloc_bytes);
        std::printf(" parity                            : %zu/%zu values compared, "
                    "exact mismatches=%zu, max|diff|=%.3g\n",
                    total_floats, total_floats, mismatches, max_abs_diff);
        std::cout << "============================================================\n";

        // Write machine-readable report.
        fs::path out_path(args.out);
        if (out_path.has_parent_path()) {
            fs::create_directories(out_path.parent_path());
        }
        std::ofstream rep(out_path, std::ios::trunc);
        if (!rep) throw std::runtime_error("cannot write report: " + args.out);
        rep << "{\n";
        rep << "  \"tool\": \"nv12_batch_bench\",\n";
        rep << "  \"generated_at_utc\": \"" << now_iso() << "\",\n";
        rep << "  \"host\": {\n";
        rep << "    \"sysname\": \"" << json_escape(uts.sysname) << "\",\n";
        rep << "    \"release\": \"" << json_escape(uts.release) << "\",\n";
        rep << "    \"machine\": \"" << json_escape(uts.machine) << "\",\n";
        rep << "    \"cpu_model\": \"" << json_escape(cpu_model()) << "\",\n";
        rep << "    \"logical_cores\": " << std::thread::hardware_concurrency() << "\n";
        rep << "  },\n";
        rep << "  \"fixture_manifest\": \"" << json_escape(args.manifest) << "\",\n";
        rep << "  \"batch\": {\n";
        rep << "    \"frame_count\": " << fx.frames.size() << ",\n";
        rep << "    \"crop_count\": " << fx.crops.size() << ",\n";
        rep << "    \"crop_width\": " << crop_w << ",\n";
        rep << "    \"crop_height\": " << crop_h << ",\n";
        rep << "    \"tensor_shape_nchw\": [" << fx.crops.size() << ", 3, "
            << crop_h << ", " << crop_w << "],\n";
        rep << "    \"tensor_float_count\": " << total_floats << ",\n";
        rep << "    \"tensor_bytes\": " << total_floats * sizeof(float) << "\n";
        rep << "  },\n";
        rep << "  \"methodology\": {\n";
        rep << "    \"warmup_iterations\": " << args.warmup << ",\n";
        rep << "    \"timed_iterations\": " << args.iters << ",\n";
        rep << "    \"sampling\": \"alternating fused/baseline rounds in one "
               "process after warmup\",\n";
        rep << "    \"timer\": \"std::chrono::steady_clock wall time of one "
               "full batch call\",\n";
        rep << "    \"memory_accounting\": \"tracked temporary heap buffers "
               "only; input NV12 planes and caller-owned output tensors are "
               "excluded\",\n";
        rep << "    \"color\": \"BT.601 limited-range float formula, clamp "
               "0..255, divide by 255; shared cpp/color.h\"\n";
        rep << "  },\n";
        rep << "  \"paths\": {\n";
        rep << "    \"fused_direct\": {\n";
        rep << "      \"description\": \"NV12 -> RGB float32 NCHW directly at "
               "selected crop coordinates; no full-frame RGB intermediate\",\n";
        rep << "      \"median_ms\": " << f_med << ",\n";
        rep << "      \"min_ms\": " << *std::min_element(fused_ms.begin(), fused_ms.end())
            << ",\n";
        rep << "      \"mean_ms\": " << mean_of(fused_ms) << ",\n";
        rep << "      \"p95_ms\": " << percentile(fused_ms, 0.95) << ",\n";
        rep << "      \"temp_peak_bytes\": 0,\n";
        rep << "      \"temp_peak_mib\": 0.0\n";
        rep << "    },\n";
        rep << "    \"baseline_fullframe_then_crop\": {\n";
        rep << "      \"description\": \"convert each referenced full frame to "
               "packed float32 RGB (clamped BT.601 values) temp image, then "
               "crop and normalize\",\n";
        rep << "      \"median_ms\": " << b_med << ",\n";
        rep << "      \"min_ms\": " << *std::min_element(base_ms.begin(), base_ms.end())
            << ",\n";
        rep << "      \"mean_ms\": " << mean_of(base_ms) << ",\n";
        rep << "      \"p95_ms\": " << percentile(base_ms, 0.95) << ",\n";
        rep << "      \"temp_layout\": \"packed RGB float32 per full frame\",\n";
        rep << "      \"temp_peak_bytes\": " << mem_probe.temp_peak_bytes << ",\n";
        rep << "      \"temp_peak_mib\": "
            << (mem_probe.temp_peak_bytes / (1024.0 * 1024.0)) << ",\n";
        rep << "      \"temp_buffer_count\": " << mem_probe.temp_buffer_count << ",\n";
        rep << "      \"temp_cumulative_bytes\": "
            << mem_probe.temp_total_alloc_bytes << "\n";
        rep << "    }\n";
        rep << "  },\n";
        rep << "  \"median_speedup_baseline_over_fused\": " << speedup << ",\n";
        rep << "  \"parity\": {\n";
        rep << "    \"compared_float_values\": " << total_floats << ",\n";
        rep << "    \"exact_bitwise_mismatches\": " << mismatches << ",\n";
        rep << "    \"max_abs_diff\": " << max_abs_diff << "\n";
        rep << "  },\n";
        rep << "  \"status\": \"" << (mismatches == 0 ? "PASS" : "FAIL") << "\"\n";
        rep << "}\n";
        rep.close();
        std::cout << "report written: " << out_path.string() << "\n";

        return mismatches == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "benchmark failed: " << e.what() << "\n";
        return 1;
    }
}
