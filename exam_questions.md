# CENG327 – Group 02 – Exam Questions (ADMM for Image Restoration)

Five multiple-choice questions about the project, simplified to match the course topics,
each with the correct answer and a short explanation.

## Q1 – NumPy arrays
**Question:** In our project, a 128 x 128 grayscale image is stored as a NumPy array. What is the shape of this array, and how many pixels does it have?
- A) (128,), 128 pixels
- B) (128, 128, 3), 49,152 pixels
- C) (128, 128), 16,384 pixels
- D) (16384, 128), 2,097,152 pixels

**Answer:** C
**Explanation:** A grayscale image is a 2D array with one value per pixel, so its shape is (128, 128) and it has 128 x 128 = 16,384 pixels. A color image would need a third axis for the color channels.

## Q2 – Statistics in Python
**Question:** We create the noisy image with: f = clean + sigma * np.random.default_rng(0).standard_normal(clean.shape). What kind of noise is added to the clean image?
- A) Gaussian noise with mean 0 and standard deviation sigma
- B) Salt-and-pepper noise (random black and white pixels)
- C) Uniform noise between 0 and sigma
- D) Noise that is added only to the edges of the image

**Answer:** A
**Explanation:** standard_normal draws numbers from the normal distribution N(0, 1). Multiplying them by sigma gives Gaussian noise with mean 0 and standard deviation sigma, added to every pixel. The fixed seed (0) makes the noise the same in every run.

## Q3 – Optimization, finding minima of functions
**Question:** ADMM-TV finds the image u that minimizes 1/2 * ||u - f||^2 + lambda * TV(u), where f is the noisy image and TV(u) measures how much the image changes between neighboring pixels. What is the result when lambda = 0?
- A) A constant image equal to the mean of f
- B) An image of all zeros
- C) The algorithm stops with an error
- D) The noisy image f itself

**Answer:** D
**Explanation:** With lambda = 0 only the term 1/2 * ||u - f||^2 is left, and its minimum is u = f, so no noise is removed. A very large lambda does the opposite and makes the image almost constant.

## Q4 – Signal processing
**Question:** In our results, the Gaussian filter (scipy.ndimage.gaussian_filter) reduced the noise but made the edges of the objects blurry. Why?
- A) The Gaussian filter adds extra noise to the edges
- B) It is a low-pass filter: it replaces each pixel by a weighted average of its neighbors, also across edges
- C) The Gaussian filter only works on color images
- D) It removes the low frequencies of the image and keeps the high frequencies

**Answer:** B
**Explanation:** A Gaussian filter is a smoothing (low-pass) filter. Averaging neighboring pixels removes noise, but at an edge it also mixes dark and bright pixels, so the sharp jump becomes a smooth ramp. TV denoising keeps edges because it does not average across large jumps.

## Q5 – Fourier Transform and FFT
**Question:** In one step of ADMM we solve a linear system for the whole image using np.fft.fft2 and np.fft.ifft2. Why is the FFT useful here?
- A) It makes the image larger
- B) It removes the noise from the image directly
- C) In the frequency domain the system becomes a simple element-wise division, so it is solved exactly and fast (O(N log N))
- D) It is only needed to plot the image

**Answer:** C
**Explanation:** The system contains differences between neighboring pixels, which is a convolution. The FFT turns a convolution into an element-wise multiplication, so solving the system becomes one division per frequency. Using the FFT and its inverse costs O(N log N) instead of solving a large linear system.
