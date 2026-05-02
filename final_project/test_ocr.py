"""Quick OCR test on sample images."""
import easyocr
import os

IMAGES_DIR = "/Users/samarpitsmacbook/Downloads/sample_test_project_2/images"

reader = easyocr.Reader(["en"], gpu=False)

for img_name in ["image_1.png", "image_2.png"]:
    img_path = os.path.join(IMAGES_DIR, img_name)
    print(f"\n{'='*60}")
    print(f"IMAGE: {img_name}")
    print(f"{'='*60}")

    results = reader.readtext(img_path, detail=1, paragraph=False)

    # Sort by vertical position, then horizontal
    entries = []
    for bbox, text, conf in results:
        y_center = (bbox[0][1] + bbox[2][1]) / 2
        x_left = bbox[0][0]
        entries.append((y_center, x_left, text, conf))

    entries.sort(key=lambda e: (e[0], e[1]))

    # Group into lines
    lines = []
    current_line = [entries[0]]
    line_threshold = 15

    for entry in entries[1:]:
        if abs(entry[0] - current_line[-1][0]) < line_threshold:
            current_line.append(entry)
        else:
            current_line.sort(key=lambda e: e[1])
            line_text = " ".join(e[2] for e in current_line)
            avg_conf = sum(e[3] for e in current_line) / len(current_line)
            lines.append((line_text, avg_conf))
            current_line = [entry]

    current_line.sort(key=lambda e: e[1])
    line_text = " ".join(e[2] for e in current_line)
    avg_conf = sum(e[3] for e in current_line) / len(current_line)
    lines.append((line_text, avg_conf))

    print("\nExtracted text (with confidence):")
    print("-" * 60)
    for text, conf in lines:
        print(f"[{conf:.2f}] {text}")
    print("-" * 60)
    print(f"\nFull reconstructed text:")
    print("\n".join(t for t, _ in lines))
