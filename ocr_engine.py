import easyocr
import cv2
import numpy as np

class OCREngine:
    def __init__(self, use_gpu=False):
        self.reader_ru = easyocr.Reader(['ru'], gpu=use_gpu)
        self.reader_en = easyocr.Reader(['en'], gpu=use_gpu)

    def _read_detail(self, image, reader):
        try:
            res = reader.readtext(image, detail=1)
        except Exception as e:
            print("[ERROR] easyocr.readtext:", e)
            return []
        out = []
        for item in res:
            if len(item) == 3:
                _, txt, prob = item
                txt = str(txt).strip()
                if txt:
                    out.append((txt, float(prob)))
        return out

    def ocr_on_variants(self, crop):
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        if max(h, w) < 100:
            gray = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)

        gray = cv2.bilateralFilter(gray, 11, 17, 17)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = np.ones((3, 3), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        thresh_inv = cv2.bitwise_not(thresh)

        variants = [
            ('orig_color', crop),
            ('gray', gray),
            ('thresh', thresh),
            ('thresh_inv', thresh_inv)
        ]

        candidates = []
        for name, img in variants:
            ru = self._read_detail(img, self.reader_ru)
            en = self._read_detail(img, self.reader_en)
            for txt, p in ru:
                candidates.append((txt, p, name, 'ru'))
            for txt, p in en:
                candidates.append((txt, p, name, 'en'))

        if not candidates:
            try:
                res0 = self.reader_en.readtext(crop, detail=0) + self.reader_ru.readtext(crop, detail=0)
                raw = ''.join(res0).upper()
                return raw, 0.0, 'fallback'
            except Exception:
                return '', 0.0, 'none'
        from collections import defaultdict
        agg = defaultdict(list)
        for txt, p, src, lang in candidates:
            t = txt.strip().upper()
            agg[t].append(p)
        best_text = ''
        best_score = -1.0
        for t, probs in agg.items():
            score = sum(probs) / len(probs)
            if score > best_score:
                best_score = score
                best_text = t

        return best_text, best_score, 'multi'
