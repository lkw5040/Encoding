#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <map>
#include <queue>
#include <cmath>
#include <numeric>
#include <filesystem>

using namespace cv;
using namespace std;
namespace fs = std::filesystem;

// Quantization tables (standard-like)
static const int QY[8][8] = {
    {16,11,10,16,24,40,51,61},
    {12,12,14,19,26,58,60,55},
    {14,13,16,24,40,57,69,56},
    {14,17,22,29,51,87,80,62},
    {18,22,37,56,68,109,103,77},
    {24,35,55,64,81,104,113,92},
    {49,64,78,87,103,121,120,101},
    {72,92,95,98,112,100,103,99}
};

static const int QC[8][8] = {
    {17,18,24,47,99,99,99,99},
    {18,21,26,66,99,99,99,99},
    {24,26,56,99,99,99,99,99},
    {47,66,99,99,99,99,99,99},
    {99,99,99,99,99,99,99,99},
    {99,99,99,99,99,99,99,99},
    {99,99,99,99,99,99,99,99},
    {99,99,99,99,99,99,99,99}
};

// Compute PSNR
double compute_psnr(const Mat &I1, const Mat &I2)
{
    Mat s1;
    absdiff(I1, I2, s1);
    s1.convertTo(s1, CV_32F);
    s1 = s1.mul(s1);
    Scalar s = sum(s1);
    double sse = s.val[0] + s.val[1] + s.val[2];
    if (sse <= 1e-10) return 1e9; // identical
    double mse = sse / double(I1.channels() * I1.total());
    double psnr = 10.0 * log10((255 * 255) / mse);
    return psnr;
}

// Simple SSIM implementation for single-channel images
double compute_ssim_single(const Mat &I1, const Mat &I2)
{
    Mat a, b;
    cvtColor(I1, a, COLOR_BGR2GRAY);
    cvtColor(I2, b, COLOR_BGR2GRAY);
    a.convertTo(a, CV_32F);
    b.convertTo(b, CV_32F);
    const double C1 = (6.5025), C2 = (58.5225);
    Mat mu1, mu2;
    GaussianBlur(a, mu1, Size(11,11), 1.5);
    GaussianBlur(b, mu2, Size(11,11), 1.5);
    Mat mu1_sq = mu1.mul(mu1);
    Mat mu2_sq = mu2.mul(mu2);
    Mat mu1_mu2 = mu1.mul(mu2);
    Mat sigma1_sq, sigma2_sq, sigma12;
    GaussianBlur(a.mul(a), sigma1_sq, Size(11,11), 1.5);
    sigma1_sq -= mu1_sq;
    GaussianBlur(b.mul(b), sigma2_sq, Size(11,11), 1.5);
    sigma2_sq -= mu2_sq;
    GaussianBlur(a.mul(b), sigma12, Size(11,11), 1.5);
    sigma12 -= mu1_mu2;
    Mat t1 = 2*mu1_mu2 + C1;
    Mat t2 = 2*sigma12 + C2;
    Mat t3 = t1.mul(t2);
    Mat t4 = mu1_sq + mu2_sq + C1;
    Mat t5 = sigma1_sq + sigma2_sq + C2;
    Mat t6 = t4.mul(t5);
    Mat ssim_map;
    divide(t3, t6, ssim_map);
    Scalar mssim = mean(ssim_map);
    return mssim.val[0];
}

// Entropy in bits per sample from integer-valued observations
double compute_entropy_from_counts(const map<int, long long> &freq, long long total)
{
    double H = 0.0;
    for (auto &p : freq) {
        if (p.second == 0) continue;
        double prob = double(p.second) / double(total);
        if (prob > 0)
            H -= prob * log2(prob);
    }
    return H;
}

// Simple Huffman to compute average code length (no bitstream)
struct HuffNode {
    long long freq;
    int symbol;
    HuffNode *l, *r;
    HuffNode(long long f, int s=-1): freq(f), symbol(s), l(nullptr), r(nullptr) {}
};
struct Cmp { bool operator()(HuffNode* a, HuffNode* b) const { return a->freq > b->freq; } };

void collect_code_lengths(HuffNode* node, int depth, map<int,int> &lengths) {
    if (!node) return;
    if (!node->l && !node->r) {
        lengths[node->symbol] = depth;
        return;
    }
    collect_code_lengths(node->l, depth+1, lengths);
    collect_code_lengths(node->r, depth+1, lengths);
}

double compute_huffman_length(const map<int,long long> &freq, long long total)
{
    if (freq.empty()) return 0.0;
    priority_queue<HuffNode*, vector<HuffNode*>, Cmp> pq;
    for (auto &p : freq) pq.push(new HuffNode(p.second, p.first));
    while (pq.size() > 1) {
        HuffNode* a = pq.top(); pq.pop();
        HuffNode* b = pq.top(); pq.pop();
        HuffNode* parent = new HuffNode(a->freq + b->freq);
        parent->l = a; parent->r = b;
        pq.push(parent);
    }
    HuffNode* root = pq.top();
    map<int,int> lengths;
    collect_code_lengths(root, 0, lengths);
    double avg = 0.0;
    for (auto &p : freq) {
        int len = lengths[p.first];
        avg += double(p.second) * double(len);
    }
    // avg is total bits
    // cleanup omitted (program ends shortly)
    return avg; // bits
}

int main(int argc, char** argv)
{
    string path = (argc>1) ? argv[1] : "lena_color_256.jpg";
    Mat img = imread(path, IMREAD_COLOR);
    if (img.empty()) {
        cerr << "Could not open image: " << path << "\n";
        return -1;
    }

    // Convert BGR -> YCrCb (OpenCV uses YCrCb name for JPEG-like)
    Mat img_ycrcb;
    cvtColor(img, img_ycrcb, COLOR_BGR2YCrCb);

    // split channels: Y, Cr, Cb
    vector<Mat> ch;
    split(img_ycrcb, ch);

    // Subsample Cr and Cb to 4:2:0 (half width and half height) using nearest
    Mat Y = ch[0];
    Mat Cr = ch[1];
    Mat Cb = ch[2];
    Mat Cr_sub, Cb_sub;
    resize(Cr, Cr_sub, Size(), 0.5, 0.5, INTER_NEAREST);
    resize(Cb, Cb_sub, Size(), 0.5, 0.5, INTER_NEAREST);

    // Prepare containers for quantized DCT coefficients
    int hY = Y.rows, wY = Y.cols;
    int hC = Cr_sub.rows, wC = Cr_sub.cols;

    Mat Y_q = Mat::zeros(hY, wY, CV_32F);
    Mat Cr_q = Mat::zeros(hC, wC, CV_32F);
    Mat Cb_q = Mat::zeros(hC, wC, CV_32F);

    // Function to perform block DCT and quantization
    auto process_channel = [&](const Mat &src, Mat &dst_q, const int Q[8][8], map<int,long long> &freq_out) {
        int H = src.rows, W = src.cols;
        Mat src_f;
        src.convertTo(src_f, CV_32F);
        // subtract 128 (JPEG) to center values around zero
        src_f -= 128.0f;
        for (int by=0; by<H; by+=8) {
            for (int bx=0; bx<W; bx+=8) {
                int bh = min(8, H - by);
                int bw = min(8, W - bx);
                Mat block = Mat::zeros(8,8, CV_32F);
                src_f(Rect(bx, by, bw, bh)).copyTo(block(Rect(0,0,bw,bh)));
                Mat dct_block;
                dct(block, dct_block);
                // quantize and build frequency, store quantized coef
                for (int y=0;y<bh;y++) for (int x=0;x<bw;x++) {
                    int q = Q[y][x];
                    float val = dct_block.at<float>(y,x);
                    int qcoef = int(round(val / float(q)));
                    dst_q.at<float>(by+y, bx+x) = float(qcoef); // store quantized coefficient
                    freq_out[qcoef]++;
                }
            }
        }
    };

    map<int,long long> freqY, freqCr, freqCb;
    process_channel(Y, Y_q, QY, freqY);
    process_channel(Cr_sub, Cr_q, QC, freqCr);
    process_channel(Cb_sub, Cb_q, QC, freqCb);

    // Compute entropy per channel (bits per sample)
    long long nY = (long long)Y.rows * Y.cols;
    long long nC = (long long)Cr_sub.rows * Cr_sub.cols; // per chroma channel
    double HY = compute_entropy_from_counts(freqY, nY);
    double HCr = compute_entropy_from_counts(freqCr, nC);
    double HCb = compute_entropy_from_counts(freqCb, nC);

    // Ideal compressed size (bits) for 4:2:0 layout
    double total_bits = HY * double(nY) + HCr * double(nC) + HCb * double(nC);
    double ideal_bytes = total_bits / 8.0;

    // Huffman estimated size (bits)
    double huff_bits_Y = compute_huffman_length(freqY, nY);
    double huff_bits_Cr = compute_huffman_length(freqCr, nC);
    double huff_bits_Cb = compute_huffman_length(freqCb, nC);
    double huff_total_bytes = (huff_bits_Y + huff_bits_Cr + huff_bits_Cb) / 8.0;

    // Decode: dequantize and IDCT
    auto decode_channel = [&](const Mat &q_src, Mat &dst, const int Q[8][8]) {
        int H = q_src.rows, W = q_src.cols;
        Mat dst_f = Mat::zeros(H, W, CV_32F);
        for (int by=0; by<H; by+=8) {
            for (int bx=0; bx<W; bx+=8) {
                int bh = min(8, H - by);
                int bw = min(8, W - bx);
                Mat block = Mat::zeros(8,8,CV_32F);
                for (int y=0;y<bh;y++) for (int x=0;x<bw;x++) {
                    float qcoef = q_src.at<float>(by+y, bx+x);
                    block.at<float>(y,x) = qcoef * float(Q[y][x]); // dequantize
                }
                Mat idct_block;
                idct(block, idct_block);
                idct_block(Rect(0,0,bw,bh)).copyTo(dst_f(Rect(bx,by,bw,bh)));
            }
        }
        dst_f += 128.0f;
        dst_f.convertTo(dst, CV_8U);
    };

    Mat Y_rec, Cr_rec_sub, Cb_rec_sub;
    decode_channel(Y_q, Y_rec, QY);
    decode_channel(Cr_q, Cr_rec_sub, QC);
    decode_channel(Cb_q, Cb_rec_sub, QC);

    // Upsample chroma back to full resolution
    Mat Cr_rec, Cb_rec;
    resize(Cr_rec_sub, Cr_rec, Y.size(), 0, 0, INTER_NEAREST);
    resize(Cb_rec_sub, Cb_rec, Y.size(), 0, 0, INTER_NEAREST);

    // Merge and convert back to BGR
    vector<Mat> rec_ch = {Y_rec, Cr_rec, Cb_rec};
    Mat rec_ycrcb;
    merge(rec_ch, rec_ycrcb);
    Mat rec_bgr;
    cvtColor(rec_ycrcb, rec_bgr, COLOR_YCrCb2BGR);

    // Compute PSNR and SSIM
    double psnr = compute_psnr(img, rec_bgr);
    double ssim0 = compute_ssim_single(img, rec_bgr); // rough per-image

    // Difference image
    Mat diff;
    absdiff(img, rec_bgr, diff);

    // Print summary results
    long long raw_bytes = (long long)img.rows * img.cols * img.channels();
    cout << "Entropy of channel Y: " << HY << "\n";
    cout << "Entropy of channel Cr: " << HCr << "\n";
    cout << "Entropy of channel Cb: " << HCb << "\n";
    cout << "Original (raw) bytes: " << raw_bytes << " byte\n";
    cout << "Ideal compressed: " << ideal_bytes << " byte, ratio: " << (ideal_bytes / double(raw_bytes)) << "\n";
    cout << "Huffman estimated bytes: " << huff_total_bytes << " byte, ratio: " << (huff_total_bytes / double(raw_bytes)) << "\n";
    cout << "PSNR: " << psnr << " dB\n";
    cout << "SSIM (approx): " << ssim0 << "\n";

    // Save and show images
    imwrite("reconstructed.png", rec_bgr);
    imwrite("difference.png", diff);
    namedWindow("Original", WINDOW_AUTOSIZE); imshow("Original", img);
    namedWindow("Reconstructed", WINDOW_AUTOSIZE); imshow("Reconstructed", rec_bgr);
    namedWindow("Difference", WINDOW_AUTOSIZE); imshow("Difference", diff);
    cout << "Saved 'reconstructed.png' and 'difference.png'. Press any key in image window to exit.\n";
    waitKey(0);
    return 0;
}
