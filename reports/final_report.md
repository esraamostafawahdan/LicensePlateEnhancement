# Grayscale License Plate Image Enhancement

## Abstract
Five classical grayscale methods were evaluated on 500 held-out LPBlur pairs after tuning on 100 independent pairs. Local Wiener filtering achieved the highest mean SSIM (0.65120), but improvement over the blurred baseline was modest. Recognition accuracy was not measured.

## Introduction and problem statement
Automatic license plate recognition depends on visible character structure. Motion blur, poor illumination and noise can obscure strokes. This experiment compares classical methods against paired sharp references rather than judging sharpness alone.

## Objectives
Preserve dimensions and character edges; compare global and local contrast, illumination correction, sharpening and adaptive denoising; quantify reconstruction quality.

## Dataset and preparation
The supplied ZIP contains 10,408 matching image IDs in blur and sharp folders, with no unmatched IDs. The 500 evaluated pairs are 350 x 150 pixels, differing from the assignment description (10,288 pairs, 224 x 112). Match by filename stem; preserve native dimensions. No lighting or text annotation files were present.

## Degradation and grayscale conversion
Convert both images using Y = 0.299R + 0.587G + 0.114B (OpenCV). Histograms describe intensity distribution, not blur alone. The darkest input quartile is used as a brightness proxy; it is not a verified low-light or rain label.

## Methodology and experimental setup
Seed 42 shuffles sorted matched IDs. 100 pairs tune parameters by mean SSIM; 500 disjoint pairs evaluate fixed settings. No neural network training. All output pixels are uint8. Compare each method with its own sharp reference.

## Histogram equalization
Global CDF mapping: y = round(255*(CDF(x)-CDFmin)/(1-CDFmin)). It expands contrast but may distort brightness and amplify noise.

## CLAHE
Compute clipped local histograms, redistribute excess counts and interpolate neighboring tile mappings. Selected settings: {'clip': 1, 'tile': 8}. Local contrast can improve visibility but introduce noise.

## Gamma correction
y = 255*(x/255)^gamma. Gamma below 1 brightens dark regions; above 1 darkens. Selected: {'gamma': 0.8}. It does not reverse motion blur.

## Unsharp masking
y = clip(x + amount*(x-Gaussian(x,sigma))). Selected: {'sigma': 0.8, 'amount': 0.5}. Enhances high-frequency details but may amplify noise or halos.

## Wiener filtering
Local adaptive estimate: y = mean + max(var-noise,0)/max(var,epsilon)*(x-mean). Selected: {'size': 7, 'noise': 50}. This is local denoising, not inverse motion-blur deconvolution.

## Performance metrics
MSE = mean((x-y)^2); PSNR = 10 log10(255^2/MSE); SSIM = ((2 mu_x mu_y+C1)(2 cov_xy+C2))/((mu_x^2+mu_y^2+C1)(var_x+var_y+C2)). Lower MSE and higher PSNR/SSIM are preferable. Means are computed per image, then averaged.

## Discussion
Wiener leads all three mean metrics, but the gain is small (SSIM +0.00461). Unsharp masking is close to baseline. Gamma and CLAHE may improve perceived contrast while reducing reference fidelity; global equalization causes the largest error. In the darkest quartile Wiener SSIM is 0.80335 vs baseline 0.79497. Brightness is not an independently verified lighting label. Metrics do not establish character recognition accuracy.

## Advantages, limitations and future work
Methods are inexpensive and reproducible. Unknown blur kernels limit restoration; no verified OCR labels or weather groups exist in the archive. Future work: human readability scoring, annotated OCR, edge-specific metrics and PSF-based Wiener deconvolution. Windows runtime not tested.

## Conclusion
Local Wiener is the best tested method under this protocol, not a universal winner. The small improvement demonstrates the difficulty of realistic motion blur. No claim of improved OCR accuracy is made.

## References
Gong et al., A Dataset and Model for Realistic License Plate Deblurring, IJCAI 2024; https://github.com/haoyGONG/LPDGAN. Wang et al., Image Quality Assessment: From Error Visibility to Structural Similarity, IEEE TIP, 2004. OpenCV documentation: https://docs.opencv.org/. Course assignment, Image Processing Course Project, 2026.

## Results
                method         MSE      PSNR     SSIM
               blurred  582.289356 22.434386 0.646586
                 clahe  678.631124 20.848496 0.618810
      gamma_correction  792.385113 19.678912 0.629495
histogram_equalization 5388.798538 11.914415 0.422228
       unsharp_masking  582.821952 22.427567 0.645234
      wiener_filtering  580.833074 22.475998 0.651199