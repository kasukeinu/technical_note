# FFT (Fast Fourier Transform)

## 目的
* FFT（高速フーリエ変換）の理論と実装を理解する
* NumPyとSciPyを使用したFFTの実装例を学ぶ
* 時間領域と周波数領域の信号を可視化する

## 内容

### FFT.ipynb
FFTの基本から応用までを網羅したノートブックです。

#### 含まれる内容
1. **FFTの基本理論**
   - 離散フーリエ変換（DFT）の定義
   - FFTアルゴリズムの計算量
   - FFTの主な性質（線形性、シフト定理など）

2. **実装例**
   - Example 1: 単純な正弦波のFFT
   - Example 2: 複数の周波数成分を持つ信号
   - Example 3: ノイズを含む信号とパワースペクトル密度
   - Example 4: 窓関数を使用したスペクトル漏れの抑制
   - Example 5: 逆FFT（IFFT）による信号復元
   - Example 6: FFTを使用した周波数領域フィルタリング
   - Example 7: 2次元FFTと画像処理

3. **可視化**
   - 時間領域と周波数領域の信号プロット
   - 振幅スペクトルとパワースペクトル密度
   - 位相スペクトル

## 主な学習ポイント

### FFTの基本
- **離散フーリエ変換（DFT）**: $X[k] = \sum_{n=0}^{N-1} x[n] e^{-j2\pi kn/N}$
- **計算量**: DFTは$O(N^2)$、FFTは$O(N \log N)$

### サンプリング定理
- ナイキスト周波数: サンプリング周波数の半分まで検出可能
- 周波数分解能: $\Delta f = f_s / N$

### 窓関数
スペクトル漏れ（spectral leakage）を抑制するために使用：
- Hanning窓
- Hamming窓
- Blackman窓

### 応用
- 周波数解析
- フィルタリング
- スペクトル推定
- 画像処理（2D FFT）

## 参考資料
* [NumPy FFT documentation](https://numpy.org/doc/stable/reference/routines.fft.html)
* [SciPy FFT documentation](https://docs.scipy.org/doc/scipy/reference/fft.html)
* [Understanding the FFT Algorithm](https://jakevdp.github.io/blog/2013/08/28/understanding-the-fft/)

## 次のステップ
FFTを理解した後、以下のトピックに進むことをお勧めします：
- 短時間フーリエ変換（STFT）
- ウェーブレット変換
- フィルタ設計（Butterworthフィルタなど）
- スペクトログラム解析
