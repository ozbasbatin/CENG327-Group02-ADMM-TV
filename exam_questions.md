# CENG327 – Group 02 – Exam Questions (ADMM for Image Restoration)

Five multiple-choice questions about the project topic, each with the correct
answer and a short explanation.

## Q1 – The ADMM u-update
**Question:** In ADMM for TV denoising with the splitting $z = Du$, the $u$-update solves $(I + \rho D^T D)\,u = f + \rho D^T(z - w)$. Which statement about this step is correct?
- A) Because $D^T D$ is a dense matrix, an iterative inner solver such as conjugate gradients must be run at every ADMM iteration.
- B) It is an element-wise soft-thresholding step with threshold $\lambda/\rho$.
- C) With periodic boundary conditions, $D^T D$ is diagonalized by the 2-D discrete Fourier transform, so the system is solved exactly by an element-wise division in the Fourier domain.
- D) The step does not depend on $\rho$; only the $z$-update uses $\rho$.

**Answer:** C
**Explanation:** With periodic boundaries the difference operator is a circular convolution, so the DFT diagonalizes $D^T D$ with eigenvalues $(2-2\cos\frac{2\pi k}{n_1}) + (2-2\cos\frac{2\pi l}{n_2})$. The $u$-update is then $u = \mathcal{F}^{-1}[\mathcal{F}(\text{rhs}) / (1 + \rho\mu)]$, an exact solve in $O(N \log N)$ time. Soft-thresholding (B) is the $z$-update, and $\rho$ appears directly in the system (D is false).

## Q2 – Noise model and PSNR
**Question:** A clean image with intensities in $[0, 1]$ is corrupted by additive i.i.d. Gaussian noise with standard deviation $\sigma = 0.10$ and is not clipped. Approximately what is the PSNR of the noisy image, using a data range of 1?
- A) 20 dB
- B) 10 dB
- C) 40 dB
- D) 0.1 dB

**Answer:** A
**Explanation:** The mean squared error of additive zero-mean Gaussian noise is about $\sigma^2 = 0.01$, so $\text{PSNR} = 10 \log_{10}(1^2 / 0.01) = 20$ dB. This matches the measured value of 20.03 dB for our noisy phantom at $\sigma = 0.10$; halving $\sigma$ adds about 6 dB (26.05 dB at $\sigma = 0.05$).

## Q3 – Gaussian filtering vs. TV: edge preservation
**Question:** In our experiments ADMM-TV keeps object boundaries sharp, while a PSNR-tuned Gaussian filter blurs them. What is the main reason?
- A) The Gaussian filter is applied to a larger image domain than ADMM-TV.
- B) TV denoising is a linear filter with a sharper kernel than the Gaussian filter.
- C) The Gaussian filter cannot reduce noise inside flat regions.
- D) The $\ell_1$ penalty on the image gradient sets small (noise-like) differences exactly to zero but only shrinks large differences (edges), whereas the Gaussian filter is a linear average that also averages across edges.

**Answer:** D
**Explanation:** The $z$-update of ADMM is soft-thresholding: differences below $\lambda/\rho$ become zero, larger ones are reduced but kept, so jumps survive. TV denoising is non-linear (B is false), and the Gaussian filter does reduce noise in flat regions (C is false), but only by averaging over a neighborhood that includes the edges, which is why its best $\sigma_g$ grows with the noise level and blurs the boundaries.

## Q4 – Effect of the regularisation weight lambda
**Question:** In the Total Variation (TV) image denoising problem $\min_u \frac{1}{2}\|u - f\|_2^2 + \lambda\|Du\|_1$, how does increasing the regularisation weight $\lambda \ge 0$ from very small to very large values affect the restored image $u$?
- A) Larger $\lambda$ weakens the gradient penalty, causing $u$ to converge toward the noisy input $f$.
- B) Very small $\lambda$ leaves most of the noise intact ($u \approx f$), whereas excessively large $\lambda$ over-smooths edges and reduces contrast until $u$ approaches a constant image equal to the mean of $f$.
- C) Increasing $\lambda$ always increases PSNR monotonically because it removes noise without introducing distortion.
- D) The weight $\lambda$ only changes the ADMM convergence speed and does not alter the optimal restored image $u^*$.

**Answer:** B
**Explanation:** The weight $\lambda$ governs the trade-off between data fidelity ($\frac{1}{2}\|u-f\|_2^2$) and piecewise-constant smoothness ($\|Du\|_1$): $\lambda \to 0$ recovers the noisy input $f$, while $\lambda \to \infty$ forces $Du = 0$ so $u$ collapses to the mean of $f$ (unlike $\rho$, which affects convergence speed without changing the minimizer).

## Q5 – Total-variation regularisation (ROF model)
**Question:** In the Rudin–Osher–Fatemi model $\min_u \frac{1}{2}\|u - f\|_2^2 + \lambda\,\mathrm{TV}(u)$ with $\mathrm{TV}(u) = \|Du\|_1$, which images have zero total variation, and what kind of solution does the model therefore favor?
- A) Only the noisy image $f$; the model favors keeping the noise.
- B) Images with smooth linear intensity ramps; the model favors smooth gradients.
- C) Constant images; because TV is the $\ell_1$ norm of the gradient, the model favors piecewise-constant images with sparse gradients and sharp edges.
- D) Images whose pixel values sum to zero; the model favors zero-mean images.

**Answer:** C
**Explanation:** $\|Du\|_1 = 0$ exactly when all differences are zero, i.e. for constant images. The $\ell_1$ norm promotes sparsity, so the minimizer has few non-zero gradients: flat regions separated by sharp jumps. A linear ramp has non-zero gradient everywhere (B is false), and on such ramps TV produces the well-known staircase effect.
