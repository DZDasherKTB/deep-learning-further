import cv2
import numpy as np

def get_selective_search_rois(image_path, mode='fast', max_rois=2000):
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # 🛠️ Fixed incorrect color conversion
    ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    ss.setBaseImage(img)

    if mode == 'fast':
        ss.switchToSelectiveSearchFast()
    else:
        ss.switchToSelectiveSearchQuality()
        
    rects = ss.process()
    rois = np.array([
        [x, y, x + w, y + h] for (x, y, w, h) in rects
    ], dtype=np.float32)

    return rois[:max_rois], img_rgb
