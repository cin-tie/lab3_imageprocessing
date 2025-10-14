import numpy as np

class Filters:
    
    @staticmethod
    def average_filter(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
        if len(image.shape) == 3:
            result = np.zeros_like(image)
            for channel in range(3):
                result[:,:,channel] = Filters._apply_mono_filter(image[:,:,channel], kernel_size)
            return result
        else:
            return Filters._apply_mono_filter(image, kernel_size)
    
    @staticmethod
    def _apply_mono_filter(image: np.ndarray, kernel_size: int) -> np.ndarray:
        height, width = image.shape
        result = np.zeros((height, width), dtype=np.uint8)
        half_kernel = kernel_size // 2
        
        kernel = np.ones((kernel_size, kernel_size)) / (kernel_size * kernel_size)
        
        for i in range(height):
            for j in range(width):
                i_min = max(0, i - half_kernel)
                i_max = min(height, i + half_kernel + 1)
                j_min = max(0, j - half_kernel)
                j_max = min(width, j + half_kernel + 1)
                
                region = image[i_min:i_max, j_min:j_max]
                kernel_region = kernel[
                    half_kernel - (i - i_min):half_kernel + (i_max - i),
                    half_kernel - (j - j_min):half_kernel + (j_max - j)
                ]
                
                result[i, j] = np.sum(region * kernel_region)
        
        return result
    
    @staticmethod
    def gaussian_filter(image: np.ndarray, kernel_size: int = 3, sigma: float = 1.0) -> np.ndarray:
        if len(image.shape) == 3:
            result = np.zeros_like(image)
            for channel in range(3):
                result[:,:,channel] = Filters._apply_gaussian_mono(image[:,:,channel], kernel_size, sigma)
            return result
        else:
            return Filters._apply_gaussian_mono(image, kernel_size, sigma)
    
    @staticmethod
    def _apply_gaussian_mono(image: np.ndarray, kernel_size: int, sigma: float) -> np.ndarray:
        height, width = image.shape
        result = np.zeros((height, width), dtype=np.uint8)
        half_kernel = kernel_size // 2
        
        kernel = Filters._create_gaussian_kernel(kernel_size, sigma)
        
        for i in range(height):
            for j in range(width):
                i_min = max(0, i - half_kernel)
                i_max = min(height, i + half_kernel + 1)
                j_min = max(0, j - half_kernel)
                j_max = min(width, j + half_kernel + 1)
                
                region = image[i_min:i_max, j_min:j_max]
                kernel_region = kernel[
                    half_kernel - (i - i_min):half_kernel + (i_max - i),
                    half_kernel - (j - j_min):half_kernel + (j_max - j)
                ]
                
                kernel_region = kernel_region / np.sum(kernel_region)
                
                result[i, j] = np.sum(region * kernel_region)
        
        return result
    
    @staticmethod
    def _create_gaussian_kernel(size: int, sigma: float) -> np.ndarray:
        kernel = np.zeros((size, size))
        center = size // 2
        
        for i in range(size):
            for j in range(size):
                x = i - center
                y = j - center
                kernel[i, j] = np.exp(-(x**2 + y**2) / (2 * sigma**2))
        
        return kernel / np.sum(kernel)
    
    @staticmethod
    def median_filter(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
        if len(image.shape) == 3:
            result = np.zeros_like(image)
            for channel in range(3):
                result[:,:,channel] = Filters._apply_median_mono(image[:,:,channel], kernel_size)
            return result
        else:
            return Filters._apply_median_mono(image, kernel_size)
    
    @staticmethod
    def _apply_median_mono(image: np.ndarray, kernel_size: int) -> np.ndarray:
        height, width = image.shape
        result = np.zeros((height, width), dtype=np.uint8)
        half_kernel = kernel_size // 2
        
        for i in range(height):
            for j in range(width):
                i_min = max(0, i - half_kernel)
                i_max = min(height, i + half_kernel + 1)
                j_min = max(0, j - half_kernel)
                j_max = min(width, j + half_kernel + 1)
                
                region = image[i_min:i_max, j_min:j_max]
                result[i, j] = np.median(region)
        
        return result