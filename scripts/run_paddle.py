import glob, os, time
from paddleocr import PaddleOCR
ocr = PaddleOCR(use_doc_orientation_classify=False, use_doc_unwarping=False,
                use_textline_orientation=True, lang="en")
for p in sorted(glob.glob("test_images/*.jpeg")):
    name = os.path.splitext(os.path.basename(p))[0]
    t0 = time.time()
    res = ocr.predict(p)
    lines = []
    for r in res:
        lines += [t for t in r.get("rec_texts", [])]
    dt = time.time() - t0
    with open(f"test_io/compare/paddle/{name}.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[{name}] {dt:.1f}s", flush=True)
    print("\n".join(lines), flush=True)
    print("-----", flush=True)
