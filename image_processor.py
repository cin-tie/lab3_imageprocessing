import numpy as np
from typing import Tuple, List

class ImageProcessor:
    
    @staticmethod
    def rgb_to_grayscale(image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 2:
            return image.copy()
        
        r, g, b = image[:,:,0], image[:,:,1], image[:,:,2]
        grayscale = 0.299 * r + 0.587 * g + 0.114 * b
        return grayscale.astype(np.uint8)
    
    @staticmethod
    def otsu_threshold(image: np.ndarray) -> Tuple[float, np.ndarray]:
        if len(image.shape) == 3:
            image = ImageProcessor.rgb_to_grayscale(image)
        
        histogram = ImageProcessor._calculate_histogram(image)
        total_pixels = image.shape[0] * image.shape[1]

        probability = histogram / total_pixels
        
        max_variance = 0
        optimal_threshold = 0
        
        for threshold in range(256):
            w0 = np.sum(probability[:threshold])
            w1 = np.sum(probability[threshold:])
            
            if w0 == 0 or w1 == 0:
                continue
            
            mean0 = np.sum(np.arange(threshold) * probability[:threshold]) / w0
            mean1 = np.sum(np.arange(threshold, 256) * probability[threshold:]) / w1
            
            variance = w0 * w1 * (mean0 - mean1) ** 2
            
            if variance > max_variance:
                max_variance = variance
                optimal_threshold = threshold
        
        binary_image = (image > optimal_threshold).astype(np.uint8) * 255
        
        return optimal_threshold, binary_image
    
    @staticmethod
    def iterative_threshold(image: np.ndarray, max_iterations: int = 100, tolerance: float = 1.0) -> np.ndarray:
        if len(image.shape) == 3:
            image = ImageProcessor.rgb_to_grayscale(image)
        
        threshold = np.mean(image)
        
        for _ in range(max_iterations):
            foreground = image[image > threshold]
            background = image[image <= threshold]
            
            if len(foreground) == 0 or len(background) == 0:
                break
            
            mean_foreground = np.mean(foreground)
            mean_background = np.mean(background)
            
            new_threshold = (mean_foreground + mean_background) / 2
            
            if abs(new_threshold - threshold) < tolerance:
                break
                
            threshold = new_threshold
        
        binary_image = (image > threshold).astype(np.uint8) * 255
        return binary_image
    
    @staticmethod
    def adaptive_threshold(image: np.ndarray, block_size: int = 15, C: int = 5, 
                          method: str = 'mean') -> np.ndarray:
        if len(image.shape) == 3:
            image = ImageProcessor.rgb_to_grayscale(image)
        
        height, width = image.shape
        binary_image = np.zeros((height, width), dtype=np.uint8)
        
        if block_size % 2 == 0:
            block_size += 1
        
        half_block = block_size // 2
        
        for i in range(height):
            for j in range(width):
                i_min = max(0, i - half_block)
                i_max = min(height, i + half_block + 1)
                j_min = max(0, j - half_block)
                j_max = min(width, j + half_block + 1)
                
                local_region = image[i_min:i_max, j_min:j_max]
                
                if method == 'gaussian':
                    local_threshold = ImageProcessor._gaussian_weighted_mean(local_region)
                else:
                    local_threshold = np.mean(local_region)
                
                if image[i, j] > local_threshold - C:
                    binary_image[i, j] = 255
                else:
                    binary_image[i, j] = 0
        
        return binary_image
    
    @staticmethod
    def _gaussian_weighted_mean(region: np.ndarray) -> float:
        height, width = region.shape
        
        kernel = ImageProcessor._create_gaussian_kernel(height, width, sigma=1.0)
        
        weighted_sum = np.sum(region * kernel)
        total_weight = np.sum(kernel)
        
        return weighted_sum / total_weight
    
    @staticmethod
    def _create_gaussian_kernel(height: int, width: int, sigma: float = 1.0) -> np.ndarray:
        kernel = np.zeros((height, width))
        center_y, center_x = height // 2, width // 2
        
        for i in range(height):
            for j in range(width):
                x = j - center_x
                y = i - center_y
                kernel[i, j] = np.exp(-(x**2 + y**2) / (2 * sigma**2))
        
        return kernel
    
    @staticmethod
    def _calculate_histogram(image: np.ndarray) -> np.ndarray:
        histogram = np.zeros(256, dtype=int)
        for intensity in range(256):
            histogram[intensity] = np.sum(image == intensity)
        return histogram
    
    @staticmethod
    def normalize_image(image: np.ndarray) -> np.ndarray:
        if image.dtype != np.uint8:
            min_val = np.min(image)
            max_val = np.max(image)
            if max_val > min_val:
                normalized = (image - min_val) * 255.0 / (max_val - min_val)
                return normalized.astype(np.uint8)
        return image