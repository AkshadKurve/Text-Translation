import numpy as np
import cv2

def segment_lines_and_words(image: np.ndarray):
    """
    Segment the image into lines and words using contour extraction.
    Returns a list of lines, where each line is a list of word images.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
        
    _, binary = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY_INV)
    
    # Dilation to bridge unconnected line segments
    kernel = np.ones((7, 118), np.uint8)
    dilated = cv2.dilate(binary, kernel, iterations=1)
    
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Sort contours by y-coordinate (line by line)
    bounding_boxes = [cv2.boundingRect(c) for c in contours]
    bounding_boxes.sort(key=lambda b: b[1])
    
    lines = []
    for x, y, w, h in bounding_boxes:
        if w > 20 and h > 20: # filter out noise
            line_img = image[y:y+h, x:x+w]
            # In a full implementation, we'd further segment line_img into words
            # using a smaller kernel for dilation and sorting by x-coordinate.
            # For now, we assume the input is mostly atomic words or short phrases.
            lines.append([line_img])
    
    return lines

def detect_shirorekha(image: np.ndarray) -> int:
    """
    Detect the Shirorekha (header line) using Gaussian blur, Otsu's thresholding,
    and horizontal projection histogram analysis.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
        
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    
    horizontal_projection = np.sum(binary, axis=1)
    
    # The Shirorekha is the longest horizontal line, typically in the upper half
    upper_half = horizontal_projection[:len(horizontal_projection)//2]
    if len(upper_half) == 0:
        return 0
    
    # Find the peak in the projection
    shirorekha_y = np.argmax(upper_half)
    return int(shirorekha_y)

def remove_shirorekha(image: np.ndarray, shirorekha_y: int, thickness: int = 3) -> np.ndarray:
    """Removes the Shirorekha from the image by insetting a horizontal white line."""
    result = image.copy()
    h, w = result.shape[:2]
    y_start = max(0, shirorekha_y - thickness)
    y_end = min(h, shirorekha_y + thickness)
    
    if len(result.shape) == 3:
        result[y_start:y_end, :] = 255
    else:
        result[y_start:y_end, :] = 255
    return result

def segment_zones(image: np.ndarray):
    """
    Segment Devanagari characters into upper, middle, and lower zones.
    Applies morphological closing for character grouping.
    Returns a dictionary of zone images.
    """
    # Morphological closing (as described in the paper)
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    _, binary = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), np.uint8)
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    
    shirorekha_y = detect_shirorekha(image)
    h, w = image.shape[:2]
    
    # Advanced heuristic for zones after Shirorekha isolation
    # Upper zone: above Shirorekha
    upper_zone = image[0:max(0, shirorekha_y - 2), :]
    
    # Lower zone: usually bottom 25% containing modifiers (matras, halant)
    lower_zone_start = int(h * 0.75)
    
    middle_zone = image[min(h, shirorekha_y + 2):lower_zone_start, :]
    lower_zone = image[lower_zone_start:h, :]
    
    return {
        "upper": upper_zone,
        "middle": middle_zone,
        "lower": lower_zone,
        "shirorekha_y": shirorekha_y
    }

def bisect_compound_character(image: np.ndarray):
    """
    Median bisection of a compound character along its width.
    Returns (left_half, right_half).
    """
    h, w = image.shape[:2]
    mid = w // 2
    left_half = image[:, :mid]
    right_half = image[:, mid:]
    return left_half, right_half
