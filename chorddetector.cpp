// chords.cpp - C++ port of the Colab chord / key / progression script.
//
// Build:  g++ -O2 -std=c++17 chords.cpp -o chords
//         (needs dr_wav.h and dr_mp3.h next to this file:
//          https://github.com/mackron/dr_libs)
// Run:    ./chords song.wav            (or song.mp3)
//         ./chords song.wav --split    (also splits tracks with demucs, see bottom)

#define DR_WAV_IMPLEMENTATION
#include "dr_wav.h"
#define DR_MP3_IMPLEMENTATION
#include "dr_mp3.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <numeric>
#include <string>
#include <vector>

using namespace std;
using Chroma = array<double, 12>;

static const int    TARGET_SR = 22050;  // same as librosa.load default
static const int    N_FFT     = 8192;   // long window = good low-note resolution
static const int    HOP       = 512;
static const double MAX_HZ    = 5000.0; // ignore everything above this
static const double MIN_HZ    = 65.0;   // ignore everything below this (about C2)

// ---------------------------------------------------------------- loading
static bool loadAudio(const string& path, vector<float>& mono, unsigned& sr) {
    string ext = filesystem::path(path).extension().string();
    for (auto& c : ext) c = (char)tolower(c);

    float* data = nullptr;
    unsigned ch = 0;
    unsigned long long frames = 0;
    bool isMp3 = (ext == ".mp3");

    if (isMp3) {
        drmp3_config cfg;
        data = drmp3_open_file_and_read_pcm_frames_f32(path.c_str(), &cfg, &frames, nullptr);
        ch = cfg.channels;
        sr = cfg.sampleRate;
    } else {
        data = drwav_open_file_and_read_pcm_frames_f32(path.c_str(), &ch, &sr, &frames, nullptr);
    }
    if (!data || ch == 0) return false;

    mono.resize(frames);
    for (size_t i = 0; i < frames; i++) {
        double s = 0;
        for (unsigned c = 0; c < ch; c++) s += data[i * ch + c];
        mono[i] = (float)(s / ch);
    }
    if (isMp3) drmp3_free(data, nullptr);
    else       drwav_free(data, nullptr);
    return true;
}

// simple box-filter resampler (good enough for chord finding)
static vector<float> resample(const vector<float>& x, double srIn, double srOut) {
    if (srIn == srOut) return x;
    double ratio = srIn / srOut;
    size_t n = (size_t)(x.size() / ratio);
    int cnt = max(1, (int)ceil(ratio));
    vector<float> y(n);
    for (size_t i = 0; i < n; i++) {
        size_t p0 = (size_t)(i * ratio);
        double s = 0;
        for (int k = 0; k < cnt; k++) s += x[min(p0 + k, x.size() - 1)];
        y[i] = (float)(s / cnt);
    }
    return y;
}

// -------------------------------------------------------------------- FFT
static void fft(vector<complex<double>>& a) {
    size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; i++) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) swap(a[i], a[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        double ang = -2 * M_PI / len;
        complex<double> wl(cos(ang), sin(ang));
        for (size_t i = 0; i < n; i += len) {
            complex<double> w(1);
            for (size_t j = 0; j < len / 2; j++) {
                auto u = a[i + j], v = a[i + j + len / 2] * w;
                a[i + j] = u + v;
                a[i + j + len / 2] = u - v;
                w *= wl;
            }
        }
    }
}

// magnitude spectrogram, spec[frame][bin], only bins up to MAX_HZ
static vector<vector<float>> stft(const vector<float>& y, int& nBins) {
    nBins = (int)(MAX_HZ * N_FFT / TARGET_SR);
    vector<float> padded(N_FFT / 2, 0.f);
    padded.insert(padded.end(), y.begin(), y.end());
    padded.insert(padded.end(), N_FFT / 2, 0.f);

    vector<double> win(N_FFT);
    for (int i = 0; i < N_FFT; i++) win[i] = 0.5 - 0.5 * cos(2 * M_PI * i / N_FFT);

    size_t frames = 1 + y.size() / HOP;
    vector<vector<float>> spec(frames, vector<float>(nBins));
    vector<complex<double>> buf(N_FFT);
    for (size_t t = 0; t < frames; t++) {
        for (int i = 0; i < N_FFT; i++) {
            size_t idx = t * HOP + i;
            buf[i] = idx < padded.size() ? padded[idx] * win[i] : 0.0;
        }
        fft(buf);
        for (int b = 0; b < nBins; b++) spec[t][b] = (float)abs(buf[b]);
    }
    return spec;
}

// ------------------------------------------------- harmonic / percussive
// median over a window (edges are clamped)
static float medianOf(vector<float>& tmp) {
    size_t m = tmp.size() / 2;
    nth_element(tmp.begin(), tmp.begin() + m, tmp.end());
    return tmp[m];
}

// Same idea as librosa.effects.harmonic: keep the parts that are steady over time.
static vector<vector<float>> harmonicPart(const vector<vector<float>>& S, int nBins) {
    const int K = 31, H = K / 2;
    int T = (int)S.size();
    vector<vector<float>> Hm(T, vector<float>(nBins)), Pm(T, vector<float>(nBins));
    vector<float> tmp;
    for (int b = 0; b < nBins; b++)
        for (int t = 0; t < T; t++) {
            tmp.clear();
            for (int k = max(0, t - H); k <= min(T - 1, t + H); k++) tmp.push_back(S[k][b]);
            Hm[t][b] = medianOf(tmp);
        }
    for (int t = 0; t < T; t++)
        for (int b = 0; b < nBins; b++) {
            tmp.clear();
            for (int k = max(0, b - H); k <= min(nBins - 1, b + H); k++) tmp.push_back(S[t][k]);
            Pm[t][b] = medianOf(tmp);
        }
    vector<vector<float>> out(T, vector<float>(nBins));
    for (int t = 0; t < T; t++)
        for (int b = 0; b < nBins; b++) {
            double h = Hm[t][b] * Hm[t][b], p = Pm[t][b] * Pm[t][b];
            out[t][b] = (float)(S[t][b] * h / (h + p + 1e-12));
        }
    return out;
}

// ------------------------------------------------------------------ chroma
static vector<Chroma> makeChroma(const vector<vector<float>>& S, int nBins) {
    vector<int> pc(nBins, -1);
    for (int b = 0; b < nBins; b++) {
        double f = (double)b * TARGET_SR / N_FFT;
        if (f < MIN_HZ) continue;
        long m = lround(69 + 12 * log2(f / 440.0));
        pc[b] = (int)(((m % 12) + 12) % 12);
    }
    vector<Chroma> c(S.size());
    for (size_t t = 0; t < S.size(); t++) {
        c[t].fill(0);
        for (int b = 0; b < nBins; b++)
            if (pc[b] >= 0) c[t][pc[b]] += S[t][b];
        double mx = *max_element(c[t].begin(), c[t].end());
        if (mx > 1e-9) for (auto& v : c[t]) v /= mx;   // loudest note = 1
    }
    return c;
}

// -------------------------------------------------------------- beat track
static vector<double> onsetStrength(const vector<vector<float>>& S) {
    int T = (int)S.size();
    int bins = (int)S[0].size();
    float peak = 1e-9f;
    for (auto& r : S) for (float v : r) peak = max(peak, v);
    vector<vector<float>> L(T, vector<float>(bins));
    for (int t = 0; t < T; t++)
        for (int b = 0; b < bins; b++) L[t][b] = logf(1.f + 1000.f * S[t][b] / peak);
    vector<double> o(T, 0.0);
    for (int t = 1; t < T; t++)
        for (int b = 0; b < bins; b++) o[t] += max(0.f, L[t][b] - L[t - 1][b]);
    return o;
}

static double estimatePeriod(const vector<double>& o) {
    int n = (int)o.size();
    double fps = (double)TARGET_SR / HOP;
    double mean = accumulate(o.begin(), o.end(), 0.0) / n;
    vector<double> x(n);
    for (int i = 0; i < n; i++) x[i] = o[i] - mean;
    int lagMin = (int)(60 * fps / 200), lagMax = (int)(60 * fps / 60);
    double best = -1e300, bestLag = 60 * fps / 120;
    for (int lag = lagMin; lag <= lagMax && lag < n; lag++) {
        double ac = 0;
        for (int i = lag; i < n; i++) ac += x[i] * x[i - lag];
        double bpm = 60 * fps / lag;
        double prior = exp(-0.5 * pow(log2(bpm / 120.0), 2));  // people like ~120 BPM
        if (ac * prior > best) { best = ac * prior; bestLag = lag; }
    }
    return bestLag;
}

// dynamic-programming beat tracker (Ellis 2007, same family as librosa's)
static vector<int> trackBeats(vector<double> o, double period) {
    int n = (int)o.size();
    double mean = accumulate(o.begin(), o.end(), 0.0) / n, var = 0;
    for (double v : o) var += (v - mean) * (v - mean);
    double sd = sqrt(var / n) + 1e-9;
    for (auto& v : o) v /= sd;

    // smooth with a gaussian
    int w = (int)round(period);
    vector<double> win(2 * w + 1), local(n, 0.0);
    for (int i = -w; i <= w; i++) win[i + w] = exp(-0.5 * pow(i * 32.0 / period, 2));
    for (int i = 0; i < n; i++)
        for (int k = -w; k <= w; k++)
            if (i + k >= 0 && i + k < n) local[i] += o[i + k] * win[k + w];

    vector<double> cum(n);
    vector<int> back(n, -1);
    const double tight = 100.0;
    for (int i = 0; i < n; i++) {
        int lo = i - (int)round(2 * period), hi = i - (int)round(period / 2);
        double best = -1e300;
        int bj = -1;
        for (int j = max(lo, 0); j <= hi; j++) {
            double s = cum[j] - tight * pow(log((double)(i - j)) - log(period), 2);
            if (s > best) { best = s; bj = j; }
        }
        if (bj >= 0) { cum[i] = local[i] + best; back[i] = bj; }
        else         { cum[i] = local[i];        back[i] = -1; }
    }

    // find the last good ending point
    vector<int> peaks;
    for (int i = 1; i + 1 < n; i++)
        if (cum[i] > cum[i - 1] && cum[i] >= cum[i + 1]) peaks.push_back(i);
    int tail = (int)(max_element(cum.begin(), cum.end()) - cum.begin());
    if (!peaks.empty()) {
        vector<double> pv;
        for (int p : peaks) pv.push_back(cum[p]);
        nth_element(pv.begin(), pv.begin() + pv.size() / 2, pv.end());
        double thr = 0.5 * pv[pv.size() / 2];
        for (int k = (int)peaks.size() - 1; k >= 0; k--)
            if (cum[peaks[k]] >= thr) { tail = peaks[k]; break; }
    }
    vector<int> beats;
    for (int i = tail; i >= 0; i = back[i]) beats.push_back(i);
    reverse(beats.begin(), beats.end());
    return beats;
}

// ----------------------------------------------------------------- helpers
static string clockStr(double s) {
    char b[32];
    snprintf(b, sizeof b, "%d:%02d", (int)s / 60, (int)s % 60);
    return b;
}

static const vector<string> NOTES = {"C","C#","D","D#","E","F","F#","G","G#","A","A#","B"};
static int tonic = 0;
static bool isMajor = true;

static string roman(const string& chord) {
    static const vector<string> maj = {"I","bII","II","bIII","III","IV","#IV","V","bVI","VI","bVII","VII"};
    static const vector<string> min = {"I","bII","II","III","#III","IV","#IV","V","VI","#VI","VII","#VII"};
    bool minor = chord.back() == 'm';
    string r = minor ? chord.substr(0, chord.size() - 1) : chord;
    int root = (int)(find(NOTES.begin(), NOTES.end(), r) - NOTES.begin());
    string num = (isMajor ? maj : min)[((root - tonic) % 12 + 12) % 12];
    if (minor) for (auto& c : num) c = (char)tolower(c);
    return num;
}

static string join(const vector<string>& v, const string& sep, bool useRoman = false) {
    string s;
    for (size_t i = 0; i < v.size(); i++) s += (i ? sep : "") + (useRoman ? roman(v[i]) : v[i]);
    return s;
}

// ------------------------------------------------------------------- main
int main(int argc, char** argv) {
    if (argc < 2) { printf("Usage: %s song.(wav|mp3) [--split]\n", argv[0]); return 1; }
    string song = argv[1];
    bool split = argc > 2 && string(argv[2]) == "--split";

    vector<float> raw, y;
    unsigned sr0 = 0;
    if (!loadAudio(song, raw, sr0)) { printf("Could not read %s (use .wav or .mp3)\n", song.c_str()); return 1; }
    y = resample(raw, sr0, TARGET_SR);

    printf("Finding chords, please wait...\n");
    int nBins;
    auto S = stft(y, nBins);
    auto H = harmonicPart(S, nBins);
    auto chroma = makeChroma(H, nBins);
    int T = (int)chroma.size();

    // ---- beats
    auto onset = onsetStrength(S);
    auto beats = trackBeats(onset, estimatePeriod(onset));
    vector<int> edges = {0};
    for (int b : beats) edges.push_back(b);
    edges.push_back(T);
    sort(edges.begin(), edges.end());
    edges.erase(unique(edges.begin(), edges.end()), edges.end());
    int nSeg = (int)edges.size() - 1;
    vector<double> times(edges.size());
    for (size_t i = 0; i < edges.size(); i++) times[i] = (double)edges[i] * HOP / TARGET_SR;

    // median chroma for each beat
    vector<Chroma> beatChroma(nSeg);
    for (int s = 0; s < nSeg; s++)
        for (int p = 0; p < 12; p++) {
            vector<float> v;
            for (int t = edges[s]; t < edges[s + 1]; t++) v.push_back((float)chroma[t][p]);
            sort(v.begin(), v.end());
            size_t m = v.size();
            beatChroma[s][p] = m % 2 ? v[m / 2] : 0.5 * (v[m / 2 - 1] + v[m / 2]);
        }

    // ---- the 24 chords
    vector<string> names;
    vector<Chroma> shapes;
    for (int i = 0; i < 12; i++)
        for (int m = 0; m < 2; m++) {
            Chroma sh{};
            int st[3] = {0, m ? 3 : 4, 7};
            for (int k : st) sh[(i + k) % 12] = 1;
            double len = sqrt(3.0);
            for (auto& v : sh) v /= len;
            names.push_back(NOTES[i] + (m ? "m" : ""));
            shapes.push_back(sh);
        }

    // score every chord on every beat
    vector<vector<double>> scores(24, vector<double>(nSeg));
    for (int s = 0; s < nSeg; s++) {
        double len = 0;
        for (double v : beatChroma[s]) len += v * v;
        len = sqrt(len) + 1e-9;
        for (int c = 0; c < 24; c++) {
            double d = 0;
            for (int p = 0; p < 12; p++) d += shapes[c][p] * beatChroma[s][p] / len;
            scores[c][s] = d;
        }
    }
    // smooth quick jumps (median of 3 neighbours)
    auto smooth = scores;
    for (int c = 0; c < 24; c++)
        for (int s = 0; s < nSeg; s++) {
            double a = scores[c][max(s - 1, 0)], b = scores[c][s], d = scores[c][min(s + 1, nSeg - 1)];
            smooth[c][s] = max(min(a, b), min(max(a, b), d));
        }
    vector<string> found(nSeg);
    for (int s = 0; s < nSeg; s++) {
        int best = 0;
        for (int c = 1; c < 24; c++) if (smooth[c][s] > smooth[best][s]) best = c;
        found[s] = names[best];
    }

    // ---- key (Krumhansl profiles)
    vector<double> avg(12, 0.0);
    for (auto& c : chroma) for (int p = 0; p < 12; p++) avg[p] += c[p] / T;
    const double majP[12] = {6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88};
    const double minP[12] = {6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17};
    auto corr = [&](const double* pat, int shift) {
        double ma = 0, mb = 0;
        for (int j = 0; j < 12; j++) { ma += avg[j]; mb += pat[((j - shift) % 12 + 12) % 12]; }
        ma /= 12; mb /= 12;
        double sab = 0, saa = 0, sbb = 0;
        for (int j = 0; j < 12; j++) {
            double a = avg[j] - ma, b = pat[((j - shift) % 12 + 12) % 12] - mb;
            sab += a * b; saa += a * a; sbb += b * b;
        }
        return sab / (sqrt(saa * sbb) + 1e-12);
    };
    double bestScore = -2;
    for (int i = 0; i < 12; i++) {
        double a = corr(majP, i), b = corr(minP, i);
        if (a > bestScore) { bestScore = a; tonic = i; isMajor = true; }
        if (b > bestScore) { bestScore = b; tonic = i; isMajor = false; }
    }
    printf("Key: %s %s\n", NOTES[tonic].c_str(), isMajor ? "major" : "minor");

    // ---- chord list with times
    int start = 0;
    for (int i = 1; i <= nSeg; i++) {
        if (i == nSeg || found[i] != found[start]) {
            printf("%s - %s   %-5s%s\n", clockStr(times[start]).c_str(), clockStr(times[i]).c_str(),
                   found[start].c_str(), roman(found[start]).c_str());
            start = i;
        }
    }

    // ---- chord progressions
    vector<string> sequence;
    vector<double> changeTimes;
    for (int i = 0; i < nSeg; i++)
        if (sequence.empty() || found[i] != sequence.back()) {
            sequence.push_back(found[i]);
            changeTimes.push_back(times[i]);
        }
    int N = (int)sequence.size();

    for (int size : {3, 4}) {
        map<vector<string>, vector<int>> places;
        vector<vector<string>> order;  // keep first-seen order
        for (int i = 0; i + size <= N; i++) {
            vector<string> pat(sequence.begin() + i, sequence.begin() + i + size);
            if (!places.count(pat)) order.push_back(pat);
            auto& spots = places[pat];
            if (spots.empty() || i - spots.back() >= size) spots.push_back(i);
        }
        printf("\nMost common %d-chord progressions\n", size);
        stable_sort(order.begin(), order.end(),
                    [&](auto& a, auto& b) { return places[a].size() > places[b].size(); });
        vector<vector<string>> shown;
        for (auto& pat : order) {
            auto& spots = places[pat];
            bool skip = spots.size() < 2;
            for (int k = 0; k < size && !skip; k++) {
                vector<string> turn(pat.begin() + k, pat.end());
                turn.insert(turn.end(), pat.begin(), pat.begin() + k);
                if (find(shown.begin(), shown.end(), turn) != shown.end()) skip = true;
            }
            if (skip) continue;
            shown.push_back(pat);
            printf("%s   |   %s\n", join(pat, " - ").c_str(), join(pat, " - ", true).c_str());
            string starts;
            for (size_t k = 0; k < min<size_t>(5, spots.size()); k++)
                starts += (k ? ", " : "") + clockStr(changeTimes[spots[k]]);
            printf("   played %zu times, for example at %s\n", spots.size(), starts.c_str());
            if (shown.size() == 3) break;
        }
    }

    // main progression = the 4-chord pattern that covers the most playing time
    if (N >= 4) {
        vector<double> ct = changeTimes;
        ct.push_back(times.back());
        struct R { double total; vector<string> pat; int count; };
        vector<R> results;
        for (int i = 0; i + 4 <= N; i++) {
            vector<string> pat(sequence.begin() + i, sequence.begin() + i + 4);
            bool seen = false;
            for (auto& r : results) if (r.pat == pat) { seen = true; break; }
            if (seen) continue;
            double total = 0;
            int count = 0, nextFree = 0;
            for (int j = 0; j + 4 <= N; j++)
                if (j >= nextFree && equal(pat.begin(), pat.end(), sequence.begin() + j)) {
                    total += ct[j + 4] - ct[j];
                    count++;
                    nextFree = j + 4;
                }
            results.push_back({total, pat, count});
        }
        stable_sort(results.begin(), results.end(), [](auto& a, auto& b) { return a.total > b.total; });
        auto& r = results[0];
        printf("\nMAIN PROGRESSION: %s\n", join(r.pat, " - ").c_str());
        printf("Roman numerals:   %s\n", join(r.pat, " - ", true).c_str());
        printf("Played %d times, covering about %.0f%% of the song\n", r.count, 100 * r.total / times.back());
    } else {
        printf("\nNot enough chord changes to find a main progression.\n");
    }

    // ---- split the tracks
    // Demucs is a PyTorch neural network, so there is no practical C++ rewrite.
    // This calls the real demucs program (pip install demucs) and zips the result.
    if (split) {
        string ext = filesystem::path(song).extension().string();
        string name = "song" + ext;
        filesystem::copy_file(song, name, filesystem::copy_options::overwrite_existing);
        printf("Splitting the song, please wait...\n");
        if (system(("python3 -m demucs --mp3 \"" + name + "\"").c_str()) != 0) {
            printf("demucs failed. Is it installed? (pip install demucs)\n");
            return 1;
        }
        string folder = "separated/htdemucs/song";
        for (string t : {"vocals", "drums", "bass", "other"})
            printf("%s -> %s/%s.mp3\n", t.c_str(), folder.c_str(), t.c_str());
        if (system(("zip -j separated_tracks.zip " + folder + "/*").c_str()) == 0)
            printf("Saved separated_tracks.zip\n");
    }
    return 0;
}