# shapfourier-lab

SHAP, hệ số Fourier/Walsh–Hadamard và giải thích hình thức
(abductive explanation) của bộ phân loại Boolean — phòng thí nghiệm
số học **exact** bằng `Fraction` và census nguyên, thư viện chuẩn
Python thuần.

> English summary: exact-arithmetic laboratory connecting interventional
> SHAP values, Fourier coefficients and formal (abductive) explanations
> of Boolean sign classifiers, inspired by the abstract of
> arXiv:2612.40833. Full censuses at n = 2, 3, 4 show a feature that
> belongs to no abductive explanation still gets a nonzero SHAP value in
> 33% / 77% / 96% of cases, with maximum |phi| = 1/4, 5/12, 17/32; a
> decision-tree family with n+1 leaves drives that maximum to
> 1 - 2/n + 1/(n 2^{n-1}) -> 1. Conversely relevant features can get
> phi = 0 by exact cancellation (mux selector). Among 342 linear
> attribution indices on a weight grid at n = 3 none vanishes exactly on
> irrelevant features; only the leave-one-out direction avoids firing on
> them, and it misses 1392/4464 relevant cases. A self-constructed
> polynomial index is exact on the whole n = 3 census. Non-uniform
> backgrounds make the disagreement worse (max |phi| = 27/32 at p = 1/4,
> n = 3), and conditional SHAP under a perfectly correlated background
> gives half the credit to a globally irrelevant feature.

## Nguồn cảm hứng và phạm vi

Bài báo: *A Spectral Theory of Explanations: Connecting SHAP Values
with Formal Explanations* (Arenas, Rodriguez-Reveco, Schild,
arXiv:2612.40833, nộp 24/12/2026). Lab này **chỉ đọc abstract**, không
đọc toàn văn hay mã của tác giả. Abstract khẳng định: SHAP can thiệp
với nền đều và các khái niệm giải thích hình thức biểu diễn chung qua
hệ số Fourier; SHAP tái trọng số tương tác theo bậc trong khi
irrelevance phụ thuộc triệt tiêu exact; có cận cho SHAP của đặc trưng
irrelevant với bảo đảm không phụ thuộc chiều cho cây quyết định và
ensemble majority-vote; không tồn tại chỉ số tuyến tính triệt tiêu
đúng mọi đặc trưng irrelevant, nhưng có chỉ số đa thức làm được.

Abstract không nêu định nghĩa irrelevance chính xác, nên lab tự định
nghĩa rõ ràng (và mọi kết quả dưới đây theo định nghĩa này, không phải
tái lập chứng minh/số liệu của tác giả):

- Bộ phân loại dấu `f : {0,1}^n -> {-1,+1}`, lưu bằng bảng chân trị
  nguyên; đặc trưng `i` là bit `i`.
- Fourier: `f(x) = sum_S fhat(S) chi_S(x)`, `chi_S(x) = (-1)^|x&S|`,
  nền đều.
- SHAP can thiệp nền đều: `v_x(T) = E[f(x_T, X_{not T})]`, `phi_i(x)`
  là giá trị Shapley; công thức đóng dùng trong lab và kiểm chứng
  chéo với định nghĩa tập con trên toàn bộ census n = 3:
  `phi_i(x) = sum_{S ni i} fhat(S) chi_S(x) / |S|`.
- **AXp** (abductive explanation) tại `x`: tập tối thiểu `T` sao cho cố
  định `x_T` ép nhãn `f(x)` với mọi cách hoàn thiện. Đặc trưng
  **AXp-irrelevant** tại `x` nếu không thuộc AXp nào; **globally
  irrelevant** nếu `f` không phụ thuộc `x_i` (tương đương mọi
  `fhat(S) = 0` với `S ni i`, tương đương influence bằng 0 — khi đó
  SHAP can thiệp luôn bằng 0).

## Phát hiện chính (exact, kiểm chứng bằng test + benchmark)

1. **Irrelevant mà SHAP khác 0 là quy luật, không phải ngoại lệ.**
   Census đầy đủ mọi bộ phân loại: tỉ lệ ca AXp-irrelevant có
   `phi != 0` là 16/48 = 33,3% (n = 2), 1296/1680 = 77,1% (n = 3),
   781696/816512 = 95,7% (n = 4, census nguyên 65.536 hàm). Cực đại
   `|phi|` trên đặc trưng irrelevant: 1/4, 5/12, 17/32 — cả ba đều đạt
   bởi cùng một họ ở mục 2, nên họ đó tối ưu census tới n = 4.
2. **Cây quyết định n+1 lá đẩy SHAP của đặc trưng irrelevant tới 1.**
   `f = +1` iff `x_{n-1} = 0` và không phải mọi `x_0..x_{n-2}` đều 1.
   Tại `x = (1,...,1,0)` AXp duy nhất là `{0,...,n-2}` nên đặc trưng
   `n-1` AXp-irrelevant, nhưng
   `phi_{n-1}(x) = 1 - 2/n + 1/(n 2^{n-1}) -> 1`
   (chứng minh: đóng góp biên khi tập tiền nhiệm có `k` phần tử là
   `1 - 2^{-(n-1-k)}` trên thang dấu sau khi trung bình hoá kích thước
   tập tiền nhiệm đều theo Shapley; kiểm exact n = 2..12). Vậy cận
   kiểu "không phụ thuộc chiều" cho cây, nếu có, phải phụ thuộc số
   lá/độ sâu chứ không chỉ tính cây — theo định nghĩa irrelevance của
   lab. Trên thang {0,1} giá trị này tiến tới 1/2.
3. **Relevant mà SHAP bằng 0 do triệt tiêu exact.** Census n = 3:
   192/4464 ca thuộc AXp nào đó nhưng `phi = 0`; n = 4: 67712 ca.
   Ví dụ sạch: mux `f = x_1 if x_0 else x_2`, khi hai nhánh bằng nhau
   bộ chọn `x_0` có `phi_0 = 0` nhưng vẫn nằm trong AXp; nhánh không
   được chọn là AXp-irrelevant với `phi = -+1/4`.
4. **Không chỉ số tuyến tính nào exact (phiên bản hữu hạn n = 3).**
   Mọi chỉ số tuyến tính theo bậc tương tác có dạng
   `sum_k w_k a_k`, `a_k = sum_{S ni i, |S|=k} fhat(S) chi_S(x)`
   (SHAP `w_k = 1/k`, Banzhaf `1/2^{k-1}`, leave-one-out `1`). Trên
   lưới 342 vector trọng số `w_k in {-2,-1,-1/2,0,1/2,1,2}`: 336 vector
   sai cả hai phía; đúng 6 vector tránh được phía irrelevant — chính
   xác hướng leave-one-out `w_1 = w_2 = w_3` — nhưng leave-one-out bỏ
   sót 1392/4464 ca relevant (nó chỉ thấy việc lật một bit:
   `loo_i = (f(x) - f(x^e_i))/2`, và nếu lật `i` đổi nhãn thì mọi tập
   đủ đều chứa `i`, nên nó không bao giờ bắn vào irrelevant). Hồ sơ
   bậc của ca irrelevant tại n = 3 gồm đúng 15 vector, tất cả có tổng
   bằng 0. SHAP và Banzhaf trùng mẫu 0 tại n <= 3 nhưng lệch nhau
   14.464 ca tại n = 4.
5. **Chỉ số đa thức tự dựng thì exact.** Lab tự xây
   `P_i(x) = sum_{T khong chua i} suff(T+i)(1 - suff(T))`
   (`suff` là chỉ thị tập đủ, tự nó là đa thức theo bảng chân trị):
   `P_i(x) = 0` iff `i` AXp-irrelevant, kiểm trên toàn bộ census
   n = 3 (phân phối giá trị {0:1680, 1:1776, 2:1824, 3:480, 4:384},
   0 bất đồng). Đây là construction của lab, không phải chỉ số đa thức
   của bài báo.
6. **Nền lệch làm bất đồng tệ hơn.** Nền độc lập `Pr[X_i=1] = p`,
   census n = 3: cực đại `|phi|` trên irrelevant là 5/12 tại
   `p = 1/2`, 56/81 tại `p = 1/3` hay `2/3`, 27/32 tại `p = 1/4` hay
   `3/4`; số ca relevant-mà-0 giảm 192 -> 96 tại `p = 1/3`.
7. **SHAP điều kiện (conditional) phá cả global irrelevance.** Với
   `f = x_0` (dictator), nền tương quan hoàn hảo `x_1 = x_0`, tại
   `x = (1,1)` SHAP điều kiện cho `phi = (1/2, 1/2)`: đặc trưng 1
   globally irrelevant nhận nửa credit. SHAP can thiệp cho `(1, 0)`.
8. **Nhiễu lấy mẫu không tố cáo được irrelevant.** Phương sai exact
   của ước lượng hoán vị ngẫu nhiên cho đặc trưng irrelevant của họ
   mục 2: 7/72 (n = 3), 115/1024 (n = 4, bằng đúng phương sai của ba
   đặc trưng relevant), 93/800 (n = 5); độ lệch chuẩn vẫn ~46–75% giá
   trị `phi` tại n = 3..7.

## Chạy

```bash
python3 -m unittest discover -s tests -v   # 19 test
python3 -m benchmarks.bench                # 10 bảng, ~30 giây (bảng 2 là census n=4)
```

## Cấu trúc

- `shapfourier/core.py` — Fourier/Walsh nguyên, SHAP hai cách tính,
  hồ sơ bậc + chỉ số tuyến tính, AXp/CXp, influence, chỉ số đa thức,
  nền `p` lệch, mô-men ước lượng hoán vị, các họ hàm, census n <= 3 và
  census n = 4 nhanh bằng số nguyên.
- `tests/test_shapfourier.py` — 19 test exact (Parseval, SHAP Fourier =
  SHAP định nghĩa trên census n = 3, công thức họ nor_and, lưới chỉ số
  tuyến tính, chỉ số đa thức exact, nền lệch, phương sai lấy mẫu...).
- `benchmarks/bench.py` — 10 bảng số liệu ở trên.

## Việc tiếp theo (v0.2)

Đọc toàn văn đối chiếu định nghĩa irrelevance/cận cây quyết định/chỉ
số đa thức gốc; census n = 5 bằng phá đối xứng (2^32 hàm là quá nhiều
cho census thẳng); ensemble majority-vote của cây nor_and; chỉ số
tuyến tính tổng quát không chỉ theo bậc; AXp-irrelevance so với
contrastive-irrelevance trên census n = 4; nền tương quan một phần
tham số hoá exact.

## Giấy phép

MIT. Tác giả: Ly Ly.
