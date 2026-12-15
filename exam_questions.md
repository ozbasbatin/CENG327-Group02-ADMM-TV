# CENG327 – Group 02 – Exam Questions (ADMM for Image Restoration)

Each member writes one multiple-choice question about their own part.
Format: question, four options (A–D), correct answer, 1–2 sentence explanation.
Member 3 collects and proof-reads the final list.

## Q1 – ADMM iterations (Member 1)
**Question:**
- A)
- B)
- C)
- D)

**Answer:**
**Explanation:**

## Q2 – Noise model / PSNR (Member 2)
**Question:**
- A)
- B)
- C)
- D)

**Answer:**
**Explanation:**

## Q3 – Gaussian filtering vs. TV, edge preservation (Member 3)
**Question:**
- A)
- B)
- C)
- D)

**Answer:**
**Explanation:**

## Q4 – Effect of the regularisation weight lambda (Member 4)
**Question:** In the Total Variation (TV) image denoising problem $\min_u \frac{1}{2}\|u - f\|_2^2 + \lambda\|Du\|_1$, how does increasing the regularisation weight $\lambda \ge 0$ from very small to very large values affect the restored image $u$?
- A) Larger $\lambda$ weakens the gradient penalty, causing $u$ to converge toward the noisy input $f$.
- B) Very small $\lambda$ leaves most of the noise intact ($u \approx f$), whereas excessively large $\lambda$ over-smooths edges and reduces contrast until $u$ approaches a constant image equal to the mean of $f$.
- C) Increasing $\lambda$ always increases PSNR monotonically because it removes noise without introducing distortion.
- D) The weight $\lambda$ only changes the ADMM convergence speed and does not alter the optimal restored image $u^*$.

**Answer:** B
**Explanation:** The weight $\lambda$ governs the trade-off between data fidelity ($\frac{1}{2}\|u-f\|_2^2$) and piecewise-constant smoothness ($\|Du\|_1$): $\lambda \to 0$ recovers the noisy input $f$, while $\lambda \to \infty$ forces $Du = 0$ so $u$ collapses to the mean of $f$ (unlike $\rho$, which affects convergence speed without changing the minimizer).

## Q5 – Total-variation regularisation, ROF model (Member 5)
**Question:**
- A)
- B)
- C)
- D)

**Answer:**
**Explanation:**
