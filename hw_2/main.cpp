#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <chrono>
#include <cmath>
#include <algorithm>
#include <limits>
#include <stdexcept>

using namespace std;

using Clock = chrono::steady_clock;

void mul_ikj(const vector<double>& A, const vector<double>& B, vector<double>& C, int n)
{
    for (int i = 0; i < n; i++)
    {
        for (int k = 0; k < n; k++)
        {
            for (int j = 0; j < n; j++)
            {
                C[i * n + j] += A[i * n + k] * B[k * n + j];
            }
        }
    }
}

void mul_block(const vector<double>& A, const vector<double>& B, vector<double>& C, int n, int bs)
{
    const double* a = A.data();
    const double* b = B.data();
    double* c = C.data();
    bs = min(bs, n);

    for (int i = 0; i < n; i += bs)
    {
        for (int j = 0; j < n; j += bs)
        {
            for (int k = 0; k < n; k += bs)
            {
                for (int i1 = i; i1 < min(i + bs, n); i1++)
                {
                    for (int k1 = k; k1 < min(k + bs, n); k1++)
                    {
                        double r = a[i1 * n + k1];
                        for (int j1 = j; j1 < min(j + bs, n); j1++)
                        {
                            c[i1 * n + j1] += r * b[k1 * n + j1];
                        }
                    }
                }
            }
        }
    }
}

double max_rel_diff(const vector<double>& X, const vector<double>& Y)
{
    double res = 0;
    for (size_t i = 0; i < X.size(); i++)
    {
        if (!isfinite(X[i]) || !isfinite(Y[i]))
        {
            return numeric_limits<double>::infinity();
        }
        double scale = max(1.0, max(fabs(X[i]), fabs(Y[i])));
        res = max(res, fabs(X[i] - Y[i]) / scale);
    }
    return res;
}

volatile double sink = 0;

double measure(const vector<double>& A, const vector<double>& B, vector<double>& C, int n, int bs)
{
    int warmups = 2;
    for (int w = 0; w < warmups; w++)
    {
        fill(C.begin(), C.end(), 0.0);
        if (bs == 0) mul_ikj(A, B, C, n);
        else mul_block(A, B, C, n, bs);
        sink = C[C.size() / 2];
    }

    double total = 0;
    size_t iters = 0;
    while (total < 1.0 || iters < 3)
    {
        fill(C.begin(), C.end(), 0.0);
        auto t1 = Clock::now();
        if (bs == 0) mul_ikj(A, B, C, n);
        else mul_block(A, B, C, n, bs);
        auto t2 = Clock::now();
        total += chrono::duration<double>(t2 - t1).count();
        iters++;
        sink = sink + C[(iters * 7919) % C.size()];
    }
    return total / iters * 1000;
}

int positive_int(const string& text)
{
    size_t pos = 0;
    int value = stoi(text, &pos);
    if (pos != text.size() || value <= 0)
    {
        throw invalid_argument("Expected a positive integer: " + text);
    }
    return value;
}

int main(int argc, char* argv[])
{

    try
    {
        vector<int> sizes;
        vector<int> blocks;
        for (int i = 1; i < argc; i++)
        {
            if (string(argv[i]) == "--block")
            {
                if (i + 1 == argc) throw invalid_argument("Missing block size");
                blocks.push_back(positive_int(argv[++i]));
            }
            else
            {
                sizes.push_back(positive_int(argv[i]));
            }
        }
        if (sizes.empty()) sizes = {160, 480, 832, 1760};
        if (blocks.empty()) blocks = {32, 64, 128};

        for (int n : sizes)
        {
            if (n > numeric_limits<int>::max() / n)
            {
                throw invalid_argument("N is too large for int indexing");
            }
            vector<double> A(n * n), B(n * n), C(n * n), ref(n * n);
            for (int i = 0; i < n; i++)
            {
                for (int j = 0; j < n; j++)
                {
                    A[i * n + j] = 1.0 + (i + 2 * j) % 10 * 0.1;
                    B[i * n + j] = 1.0 + (3 * i + j) % 10 * 0.1;
                }
            }

            mul_ikj(A, B, ref, n);
            double t_seq = measure(A, B, C, n, 0);

            cout << endl << "N = " << n << "  (" << fixed << setprecision(1)
                 << 3.0 * n * n * sizeof(double) / (1 << 20)
                 << " MiB),  seq ikj = " << setprecision(3) << t_seq << " ms" << endl;
            cout << setw(6) << "BS"
                 << setw(16) << "3 blocks, KiB"
                 << setw(14) << "Time, ms"
                 << setw(12) << "Speedup" << endl;

            for (int bs : blocks)
            {
                double t = measure(A, B, C, n, bs);
                if (max_rel_diff(C, ref) > 1e-12)
                {
                    cout << "error: N=" << n << " BS=" << bs << endl;
                    return 1;
                }
                cout << setw(6) << bs
                     << setw(16) << setprecision(1)
                     << 3.0 * bs * bs * sizeof(double) / 1024.0
                     << setw(14) << setprecision(3) << t
                     << setw(12) << t_seq / t << endl;
            }
        }
    }
    catch (const exception& error)
    {
        cerr << "error: " << error.what() << endl;
        return 1;
    }
    return 0;
}
